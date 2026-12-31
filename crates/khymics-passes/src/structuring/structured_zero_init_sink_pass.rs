//! Port of `Khymics.Decompiler/Structuring/StructuredZeroInitSinkPass.cs` (164 lines):
//! 把清零占位（<c>v = Default()</c>，<c>.locals init</c> 与帧变量恢复在方法头写的）挪到同一块里第一次提到 v 的语句前面：
//! 中间的语句都不提 v，零值写没有副作用，挪过去值不变；声明也就落在用它的地方，不在方法头一字排开
//! （PathfindingArrowHandler 的 <c>Vector3 vector3 = default</c> 在第一句 <c>if (…) return;</c> 之前）。
//! 第一次提到 v 的是一次不读 v 的整颗赋值时，这句清零是死写，直接删。标签 / goto（别处可能跳进来）按提到了算，清零不越过它。
//! 第一次提到 v 的是循环、v 在这句清零与该循环之外再没被提到、且循环里每圈现写现用（<see cref="StructuredIterationFreshness"/>）时，
//! 清零挪进循环体开头接着沉：每圈先清零与只在循环前清一次读到的值相同（TrackSection 循环里逐字段写的 <c>Vector3</c>）。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatementKind,
};

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_iteration_freshness::StructuredIterationFreshness;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredZeroInitSinkPass : IStructuredResugaringPass`。
pub struct StructuredZeroInitSinkPass;

impl IStructuredResugaringPass for StructuredZeroInitSinkPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let counts = StructuredExpressionWalk::count_locals(&body);
        Box::new(Self::block(&body, &counts))
    }
}

impl StructuredZeroInitSinkPass {
    /// <param name="counts">整个方法体里每个局部被提到的次数（改写前算的；挪动不改次数，删掉的清零只会让它偏大，判据随之更保守）。</param>
    fn block(block: &StructuredStatement, counts: &IndexMap<i32, i32>) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut statements: Vec<StructuredStatement> = statements
            .iter()
            .map(|statement| Self::statement(statement, counts))
            .collect();

        let mut index = statements.len() as i64 - 1;
        while index >= 0 {
            let at = index as usize;
            let zero_info = match &statements[at] {
                StructuredStatement::Semantic { statement, .. }
                    if matches!(
                        &statement.kind,
                        SemanticStatementKind::Assign { target, value }
                            if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                                && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
                    ) =>
                {
                    let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                        unreachable!("checked above")
                    };
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!("checked above")
                    };
                    (*id, statements[at].clone())
                }
                _ => {
                    index = at as i64 - 1;
                    continue;
                }
            };
            let (local_id, zero) = zero_info;

            let mut next = at + 1;
            while next < statements.len() && !Self::mentions(&statements[next], local_id) {
                next += 1;
            }
            if next >= statements.len() {
                index = at as i64 - 1;
                continue;
            }

            // 第一次提到 v 的是一次不读 v 的整颗赋值：清零是死写。
            let overwritten_without_read = match &statements[next] {
                StructuredStatement::Semantic { statement, .. }
                    if matches!(
                        &statement.kind,
                        SemanticStatementKind::Assign { target, .. }
                            if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    ) =>
                {
                    let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
                        unreachable!("checked above")
                    };
                    !reads_local(value, local_id)
                }
                _ => false,
            };
            if overwritten_without_read {
                statements.remove(at);
                index = at as i64 - 1;
                continue;
            }

            // 下一个提到 v 的是 if：条件不提 v、只有一臂提到、if 之后再也不提，就挪进那一臂接着沉。
            let if_sunk = Self::try_sink_into_if(&statements, next, at, &zero, local_id, counts);
            if let Some(sunk_statement) = if_sunk {
                statements[next] = sunk_statement;
                statements.remove(at);
                index = at as i64 - 1;
                continue;
            }

            // 下一个提到 v 的是循环，循环之外（除这句清零）再没提到 v，且每圈现写现用：挪进循环体开头接着沉。
            if matches!(
                statements[next],
                StructuredStatement::While { .. }
                    | StructuredStatement::DoWhile { .. }
                    | StructuredStatement::For { .. }
                    | StructuredStatement::ForEach { .. }
            ) && counts.get(&local_id).copied().unwrap_or(0)
                == occurrences(&statements[next], local_id) + 1
                && StructuredIterationFreshness::fresh_each_iteration(&statements[next], local_id)
            {
                let entered = Self::enter(&statements[next], zero.clone(), counts);
                statements[next] = entered;
                statements.remove(at);
                index = at as i64 - 1;
                continue;
            }

            if next == at + 1 {
                index = at as i64 - 1;
                continue;
            }

            statements.remove(at);
            statements.insert(next - 1, zero);
            index = at as i64 - 1;
        }

        StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        }
    }

    /// if 臂下沉试探：成功返回改写后的 if 语句。
    fn try_sink_into_if(
        statements: &[StructuredStatement],
        next: usize,
        _index: usize,
        zero: &StructuredStatement,
        local_id: i32,
        counts: &IndexMap<i32, i32>,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = &statements[next]
        else {
            return None;
        };
        if reads_local(condition, local_id) {
            return None;
        }
        if statements[next + 1..]
            .iter()
            .any(|statement| Self::mentions(statement, local_id))
        {
            return None;
        }
        let (branch_block, is_then) = Self::branch(then, otherwise, local_id)?;
        let StructuredStatement::Block {
            statements: branch_statements,
            evidence: branch_evidence,
        } = &branch_block
        else {
            return None;
        };
        let mut items: Vec<StructuredStatement> = vec![zero.clone()];
        items.extend(branch_statements.iter().cloned());
        let with_zero = StructuredStatement::Block {
            statements: Arc::from(items),
            evidence: branch_evidence.clone(),
        };
        let sunk = Self::block(&with_zero, counts);
        Some(StructuredStatement::If {
            condition: condition.clone(),
            then: if is_then {
                Box::new(sunk.clone())
            } else {
                then.clone()
            },
            otherwise: if is_then {
                otherwise.clone()
            } else {
                Some(Box::new(sunk))
            },
            evidence: evidence.clone(),
        })
    }

    /// C# `Statement`（先递归各子块，Try 只进 Body/Handler，与 C# 一致）。
    fn statement(
        statement: &StructuredStatement,
        counts: &IndexMap<i32, i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement, counts),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::block(then, counts)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::block(otherwise, counts))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::block(body, counts)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::block(body, counts)),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::block(body, counts)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(Self::block(body, counts)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(Self::block(body, counts)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|case| match case {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::block(body, counts)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::block(default, counts)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(Self::block(body, counts)),
                handler: Box::new(Self::block(handler, counts)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// <summary>把清零放到循环体开头，再在体里接着沉。</summary>
    fn enter(
        loop_statement: &StructuredStatement,
        zero: StructuredStatement,
        counts: &IndexMap<i32, i32>,
    ) -> StructuredStatement {
        fn prepend(
            body: &StructuredStatement,
            zero: &StructuredStatement,
            counts: &IndexMap<i32, i32>,
        ) -> StructuredStatement {
            let StructuredStatement::Block {
                statements,
                evidence,
            } = body
            else {
                return body.clone();
            };
            let mut items: Vec<StructuredStatement> = vec![zero.clone()];
            items.extend(statements.iter().cloned());
            StructuredZeroInitSinkPass::block(
                &StructuredStatement::Block {
                    statements: Arc::from(items),
                    evidence: evidence.clone(),
                },
                counts,
            )
        }

        match loop_statement {
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(prepend(body, &zero, counts)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(prepend(body, &zero, counts)),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(prepend(body, &zero, counts)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(prepend(body, &zero, counts)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            _ => loop_statement.clone(),
        }
    }

    /// C# `Mentions`。
    fn mentions(statement: &StructuredStatement, id: i32) -> bool {
        StructuredExpressionWalk::all(statement).iter().any(|expression| {
            matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
        }) || contains_jump(statement)
    }

    /// <summary>if 里只有一臂提到 v 时返回那一臂（Then 为真表示 then 臂）。</summary>
    fn branch(
        then: &StructuredStatement,
        otherwise: &Option<Box<StructuredStatement>>,
        id: i32,
    ) -> Option<(StructuredStatement, bool)> {
        let then_mentions = Self::mentions(then, id);
        let otherwise_mentions = otherwise
            .as_ref()
            .is_some_and(|otherwise| Self::mentions(otherwise, id));
        match (then_mentions, otherwise_mentions) {
            (true, false) => Some(((*then).clone(), true)),
            (false, true) => Some(((**otherwise.as_ref().unwrap()).clone(), false)),
            _ => None,
        }
    }
}

/// C# `Occurrences`。
fn occurrences(statement: &StructuredStatement, id: i32) -> i32 {
    StructuredExpressionWalk::all(statement)
        .iter()
        .filter(|expression| {
            matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
        })
        .count() as i32
}

/// <summary>嵌套里的标签 / goto：别处可能跳进来或跳出去，按提到了算（停在它前面）。</summary>
fn contains_jump(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Label { .. } | StructuredStatement::Goto { .. } => true,
        StructuredStatement::Block { statements, .. } => statements.iter().any(contains_jump),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            contains_jump(then)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| contains_jump(otherwise))
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => contains_jump(body),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|case| match case {
                StructuredStatement::SwitchCase { body, .. } => contains_jump(body),
                _ => false,
            }) || contains_jump(default)
        }
        StructuredStatement::Try { body, handler, .. } => {
            contains_jump(body) || contains_jump(handler)
        }
        _ => false,
    }
}

/// C# `ReadsLocal`。
fn reads_local(expression: &Arc<SemanticExpression>, id: i32) -> bool {
    SemanticExpressionWalk::all(Some(expression)).iter().any(|node| {
        matches!(&node.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
    })
}
