//! Port of `Khymics.Decompiler/Structuring/StructuredArrayInitializerPass.cs` (431 lines):
//! 把 `a = new T[n]; a[0] = e0; … a[n-1] = e(n-1);` 收成 `a = new T[] { e0, …, e(n-1) }`。
//!
//! C# 的数组初始化器（`new[] { … }`、`params` 实参、`string.Concat(a, b, c, d, …)` 的展开）
//! 在 IL 里就是逐元素 `stelem`，il2cpp 与 Unity 版本无关地保留这个顺序。判据：紧跟在分配之后、
//! 每个下标恰好写一次、按 0..n-1 递增、元素表达式不读这个数组本身、中间不夹别的语句。
//! 编译器常把 `field = a` 排在最后一个元素写之前（IL 的 `dup` 序列），允许一条对该数组的
//! 纯拷贝夹在中间，挪到初始化器之后。clang 的指令调度会把后面才用的计算排进分配与元素写之间
//! （AppHarbrAndroid）：给局部赋一个不会抛、没有副作用的值，值不读数组、已收的元素不读这个局部，
//! 挪到初始化器前面不改值；赋的是不会抛的字段读、已收的元素只读不写时也一样（`Hoistable`）。
//! 条件无副作用、两臂都空的 if（拿掉运行时检查之后剩下的 `if (enabled) { }`，
//! `StructuredEmptyIfPass` 稍后整句删）不算夹着的语句。
//!
//! NOTE(port): `StructuredEmptyIfPass` 尚未移植为独立文件，其 `IsDead` / `IsEmpty` / `IsPure`
//! 在此处按原文逐字复刻为私有辅助（`is_dead` / `is_empty_block` / `is_pure_condition`，
//! `IsPure` 经 `EvaluationEffects::any_observable`）；该文件落地后应改回引其 `IsDead`。

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::structured_ast::StructuredStatement;
use super::structured_empty_if_pass::StructuredEmptyIfPass;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredArrayInitializerPass : IStructuredResugaringPass`。
pub struct StructuredArrayInitializerPass;

const MAXIMUM_ELEMENTS: i64 = 256;

impl IStructuredResugaringPass for StructuredArrayInitializerPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body))
    }
}

impl StructuredArrayInitializerPass {
    /// C# `RewriteBlock`。
    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let statements: Vec<StructuredStatement> = statements
            .iter()
            .map(|item| Self::rewrite_nested(item))
            .collect();
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index = 0usize;
        while index < statements.len() {
            if let Some((folded, consumed)) = Self::try_fold(&statements, index) {
                output.extend(folded);
                index = consumed;
            } else {
                output.push(statements[index].clone());
            }
            index += 1;
        }

        StructuredStatementFactory::block(output)
    }

    /// C# `TryFold`：返回（折好的语句块，`consumed` 游标；与 C# `for` 的 `index = consumed`
    /// 后自增配合，调用方同样自增一次）。
    fn try_fold(
        statements: &[StructuredStatement],
        start: usize,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let StructuredStatement::Semantic {
            statement: allocate_stmt,
            ..
        } = &statements[start]
        else {
            return None;
        };
        let SemanticStatementKind::Assign { target, value } = &allocate_stmt.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id: array_id, .. } = &target.kind else {
            return None;
        };
        let array_id = *array_id;
        let array_target = target.clone();
        let allocation = value.clone();
        // `HasInitializer: false, Rank: 1 or 2`
        if allocation.has_initializer() {
            return None;
        }
        let rank = allocation.new_array_rank();
        if rank != 1 && rank != 2 {
            return None;
        }
        let SemanticExpressionKind::NewArray {
            element_type,
            length,
            extra_lengths,
            raw_byte_elements,
            ..
        } = &allocation.kind
        else {
            return None;
        };
        let rows = SemanticConstants::try_int64(length.as_ref())?;
        if rows <= 0 {
            return None;
        }

        // 二维数组按行主序逐格写：a[i, j] 的线性位置是 i * columns + j。
        let mut columns: i64 = 1;
        if rank == 2 {
            let second_length = extra_lengths.first()?;
            columns = SemanticConstants::try_int64(second_length)?;
            if columns <= 0 {
                return None;
            }
        }

        let length_total = rows.checked_mul(columns)?;
        if length_total > MAXIMUM_ELEMENTS {
            return None;
        }

        let total = length_total as usize;
        let mut elements: Vec<Option<SemanticExpression>> = vec![None; total];
        let mut filled = 0usize;
        let mut deferred_copy: Option<StructuredStatement> = None;
        let mut hoisted: Vec<StructuredStatement> = Vec::new();
        let mut cursor = start + 1;
        while filled < total && cursor < statements.len() {
            let statement = statements[cursor].clone();
            // newarr 之后的 cbnz + 抛空助手没被认成隐式检查时，会落成
            // 一句没人读的 call.unknown(array)。它不产生元素，跳过才能把
            // 后面的 a[0]..a[n-1] 收成初始化器。收不齐就整段不动。
            if Self::is_discarded_array_probe(&statement, array_id) || Self::is_dead(&statement) {
                cursor += 1;
                continue;
            }

            if let Some((target_id, index_expression, second_expression, value)) =
                array_element_assign(&statement)
                && target_id == array_id
                && Self::try_linear_slot(
                    index_expression.as_ref(),
                    second_expression.as_deref(),
                    rank,
                    columns,
                ) == Some(filled as i64)
                && !Self::mentions(value.as_ref(), array_id)
            {
                elements[filled] = Some((*value).clone());
                filled += 1;
                cursor += 1;
                continue;
            }

            // `t = expr; a[i] = t`：元素先落进临时局部。expr 不读数组，t 后面也不再用。两句之间可以夹着死 if
            // （存进 object[] 之前的协变检查拿掉之后剩下的 `if (t != null) { }`）。
            let store = Self::next_live(statements, cursor + 1);
            if store < statements.len()
                && let Some((temp_id, produced)) = local_assign(&statement)
                && let Some((stored_id, temp_index, temp_second, used_arc)) =
                    array_element_assign(&statements[store])
                && stored_id == array_id
                && let SemanticExpressionKind::Local { id: used_id, .. } = &used_arc.kind
                && *used_id == temp_id
                && temp_id != array_id
                && Self::try_linear_slot(temp_index.as_ref(), temp_second.as_deref(), rank, columns)
                    == Some(filled as i64)
                && !Self::mentions(produced.as_ref(), array_id)
                && !Self::mentions(produced.as_ref(), temp_id)
                && !Self::used_from(statements, store + 1, temp_id)
            {
                elements[filled] = Some((*produced).clone());
                filled += 1;
                cursor = store + 1;
                continue;
            }

            // `field = a` / `b = a` 夹在元素写之间：挪到初始化器后面。只允许一次、且是裸拷贝。
            if deferred_copy.is_none()
                && filled > 0
                && let Some((copy_target, copied_id)) = bare_copy_assign(&statement)
                && copied_id == array_id
                && !(matches!(&copy_target.kind, SemanticExpressionKind::Local { id, .. } if *id == array_id))
            {
                deferred_copy = Some(statement);
                cursor += 1;
                continue;
            }

            if deferred_copy.is_none()
                && let Some((moved_id, computed)) = local_assign(&statement)
                && moved_id != array_id
                && (Self::is_inert(computed.as_ref())
                    || Self::hoistable(
                        computed.as_ref(),
                        &elements[..filled]
                            .iter()
                            .filter_map(|item| item.as_ref())
                            .collect::<Vec<_>>(),
                    ))
                && !Self::mentions(computed.as_ref(), array_id)
                && !elements[..filled]
                    .iter()
                    .filter_map(|item| item.as_ref())
                    .any(|element| Self::mentions(element, moved_id))
            {
                hoisted.push(statement);
                cursor += 1;
                continue;
            }

            break;
        }

        if filled != total {
            return None;
        }

        let element_values: Vec<SemanticExpression> = elements
            .into_iter()
            .map(|item| item.expect("filled 槽必有值"))
            .collect();
        let initialized = SemanticExpression {
            kind: SemanticExpressionKind::NewArray {
                element_type: element_type.clone(),
                length: length.clone(),
                extra_lengths: extra_lengths.clone(),
                elements: Arc::from(element_values),
                raw_byte_elements: raw_byte_elements.clone(),
            },
            ty: allocation.ty.clone(),
            evidence: allocation.evidence.clone(),
        };
        // 五个以上的 `a + b + …` 会变成 `string.Concat(new string[n])` 再逐个赋值。
        // 数组只喂给这一次 Concat 时，把初始化器直接放进 Concat，发射端写成 `+`。
        let mut folded = hoisted;
        if let Some(absorbed) = Self::try_absorb_concat(statements, cursor, array_id, &initialized)
        {
            folded.push(absorbed);
            if let Some(deferred) = deferred_copy {
                folded.push(deferred);
            }
            return Some((folded, cursor));
        }

        let allocate_evidence = allocate_stmt.evidence.clone();
        folded.push(StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: array_target,
                    value: Arc::new(initialized),
                },
                evidence: allocate_evidence.clone(),
            },
            evidence: allocate_evidence,
        });
        if let Some(deferred) = deferred_copy {
            folded.push(deferred);
        }

        Some((folded, cursor - 1))
    }

    /// C# `Hoistable`。
    fn hoistable(value: &SemanticExpression, crossed: &[&SemanticExpression]) -> bool {
        SemanticSubstitution::cannot_throw(value)
            // 引用的强制转换会抛（InvalidCast）：只认数值之间的转换。
            && Self::walk_all(value).iter().all(|node| {
                !matches!(&node.kind,
                    SemanticExpressionKind::Unary { operator, .. }
                        if operator.as_ref() == "cast" || operator.as_ref() == "as")
                    || matches!(node.ty, TypeConstraint::Integer { .. } | TypeConstraint::Float { .. })
            })
            && crossed.iter().all(|element| {
                Self::walk_all(element).iter().all(|node| {
                    matches!(
                        node.kind,
                        SemanticExpressionKind::Constant { .. }
                            | SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                            | SemanticExpressionKind::Binary { .. }
                            | SemanticExpressionKind::Unary { .. }
                    )
                })
            })
    }

    /// C# `IsInert`：不会抛、没有副作用的值。
    fn is_inert(value: &SemanticExpression) -> bool {
        Self::walk_all(value).iter().all(|node| match &node.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Binary { operator, .. } => {
                !operator.starts_with('/') && !operator.starts_with('%')
            }
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "cast" => {
                matches!(
                    node.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                )
            }
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "as" => false,
            SemanticExpressionKind::Unary { .. } => true,
            _ => false,
        })
    }

    /// C# `IsDiscardedArrayProbe`。
    fn is_discarded_array_probe(statement: &StructuredStatement, array_id: i32) -> bool {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Expression { value },
                    ..
                },
            ..
        } = statement
        else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return false;
        };
        if !(name.as_ref() == "call.unknown" || name.as_ref() == "call.indirect") {
            return false;
        }
        arguments.len() == 1
            && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == array_id)
    }

    /// C# `TryAbsorbConcat`。
    fn try_absorb_concat(
        statements: &[StructuredStatement],
        cursor: usize,
        array_id: i32,
        initialized: &SemanticExpression,
    ) -> Option<StructuredStatement> {
        if cursor >= statements.len() {
            return None;
        }
        let StructuredStatement::Semantic {
            statement: semantic_stmt,
            evidence: semantic_evidence,
        } = &statements[cursor]
        else {
            return None;
        };
        if Self::used_from(statements, cursor + 1, array_id) {
            return None;
        }

        let replaced = Cell::new(false);
        let initialized = Arc::new(initialized.clone());
        let next = SemanticExpressionRewrite::statement(
            semantic_stmt,
            &|expression: Arc<SemanticExpression>| {
                let SemanticExpressionKind::Call {
                    display_name: name,
                    arguments,
                    ..
                } = &expression.kind
                else {
                    return expression;
                };
                if arguments.len() != 1
                    || !matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == array_id)
                    || !Self::is_string_concat(name.as_ref())
                {
                    return expression;
                }
                replaced.set(true);
                let mut rewritten = (*expression).clone();
                if let SemanticExpressionKind::Call { arguments, .. } = &mut rewritten.kind {
                    *arguments = Arc::from(vec![(*initialized).clone()]);
                }
                Arc::new(rewritten)
            },
            false,
        );
        if !replaced.get()
            || Self::mentions_statement(
                &StructuredStatement::Semantic {
                    statement: next.clone(),
                    evidence: semantic_evidence.clone(),
                },
                array_id,
            )
        {
            return None;
        }

        Some(StructuredStatement::Semantic {
            statement: next,
            evidence: semantic_evidence.clone(),
        })
    }

    fn is_string_concat(name: &str) -> bool {
        name == "Concat" || name == "string.Concat" || name.ends_with(".Concat")
    }

    /// C# `TryLinearSlot`。
    fn try_linear_slot(
        index: &SemanticExpression,
        second: Option<&SemanticExpression>,
        rank: i32,
        columns: i64,
    ) -> Option<i64> {
        let row = SemanticConstants::try_int64(index)?;
        if rank == 1 {
            if second.is_some() {
                return None;
            }
            return Some(row);
        }
        let second = second?;
        let column = SemanticConstants::try_int64(second)?;
        if column < 0 || column >= columns {
            return None;
        }
        row.checked_mul(columns)?.checked_add(column)
    }

    fn mentions(expression: &SemanticExpression, local_id: i32) -> bool {
        Self::walk_all(expression)
            .iter()
            .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
    }

    /// 从 `start` 起第一句不是死 if 的语句的位置（C# `NextLive`）。
    fn next_live(statements: &[StructuredStatement], mut start: usize) -> usize {
        while start < statements.len() && Self::is_dead(&statements[start]) {
            start += 1;
        }
        start
    }

    /// C# `UsedFrom`：后面还提到这个局部（死 if 不算，见 C# 注释）。
    fn used_from(statements: &[StructuredStatement], start: usize, local_id: i32) -> bool {
        (start..statements.len()).any(|index| {
            !Self::is_dead(&statements[index])
                && Self::mentions_statement(&statements[index], local_id)
        })
    }

    /// C# `MentionsStatement`。
    fn mentions_statement(statement: &StructuredStatement, local_id: i32) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => CoreWalk::all_statement(statement)
                .iter()
                .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)),
            // 嵌套块里看不全，就当成还活着，不把临时局部折进初始化器。
            _ => true,
        }
    }

    fn walk_all(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
        let arc = Arc::new(expression.clone());
        CoreWalk::all(Some(&arc))
    }

    // ---- NOTE(port): StructuredEmptyIfPass.IsDead 的逐字复刻（见文件头） ----

    /// NOTE(port): 已回接共享 StructuredEmptyIfPass::is_dead（P3-12）。
    fn is_dead(statement: &StructuredStatement) -> bool {
        StructuredEmptyIfPass::is_dead(statement)
    }

    /// C# `RewriteNested`。
    fn rewrite_nested(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|other| Box::new(Self::rewrite_block(other))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body)),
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
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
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
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(body)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default)),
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
                body: Box::new(Self::rewrite_block(body)),
                handler: Box::new(Self::rewrite_block(handler)),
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
}

/// 一句 `a[i] = v`（数组是局部时）：返回（数组局部编号，下标，第二下标，值）。
fn array_element_assign(
    statement: &StructuredStatement,
) -> Option<(
    i32,
    Arc<SemanticExpression>,
    Option<Arc<SemanticExpression>>,
    Arc<SemanticExpression>,
)> {
    let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        ..
    } = statement
    else {
        return None;
    };
    let SemanticExpressionKind::ArrayElement {
        array,
        index,
        second,
        ..
    } = &target.kind
    else {
        return None;
    };
    let SemanticExpressionKind::Local { id, .. } = &array.kind else {
        return None;
    };
    Some((*id, index.clone(), second.clone(), value.clone()))
}

/// 一句 `x = v`（目标是局部时）：返回（局部编号，值）。
fn local_assign(statement: &StructuredStatement) -> Option<(i32, Arc<SemanticExpression>)> {
    let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        ..
    } = statement
    else {
        return None;
    };
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return None;
    };
    Some((*id, value.clone()))
}

/// 一句裸拷贝 `t = copied`（值是局部、目标不是数组元素时）：返回（目标，拷贝来源编号）。
fn bare_copy_assign(statement: &StructuredStatement) -> Option<(Arc<SemanticExpression>, i32)> {
    let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        ..
    } = statement
    else {
        return None;
    };
    if matches!(target.kind, SemanticExpressionKind::ArrayElement { .. }) {
        return None;
    }
    let SemanticExpressionKind::Local { id, .. } = &value.kind else {
        return None;
    };
    Some((target.clone(), *id))
}
