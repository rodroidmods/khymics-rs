//! Port of `Khymics.Decompiler/Structuring/StructuredUsingPass.cs` (288 lines):
//! `res = expr; try { B } finally { [if (res != null)] res.Dispose(); }` → `using (T res = expr) { B }`。
//! C# 编译器把 using 降成正是这个形状（引用类型带 null 检查，值类型 / 已知非空不带），il2cpp 原样保留。
//! 资源局部在 try 之后不能再被读到（using 出了作用域），体里也不能再给它赋值。
//! 放在 foreach 之后：两者互不嵌套时各收各的，嵌套时 foreach 已经先把内层收好。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_liveness::StructuredLiveness;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredUsingPass : IStructuredResugaringPass`。
pub struct StructuredUsingPass;

impl IStructuredResugaringPass for StructuredUsingPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let liveness = StructuredLiveness::new(&body);
        Box::new(Self::rewrite_block(&body, &liveness))
    }
}

impl StructuredUsingPass {
    fn rewrite_block(
        block: &StructuredStatement,
        liveness: &StructuredLiveness,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements: original_statements,
            ..
        } = block
        else {
            return block.clone();
        };
        let statements: Vec<StructuredStatement> = original_statements
            .iter()
            .map(|item| Self::rewrite_nested(item, liveness))
            .collect();
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index: usize = 0;
        while index < statements.len() {
            if let Some((at, using_statement)) =
                Self::try_fold(&statements, original_statements, index, liveness)
            {
                // 夹在中间的只是别的局部的声明（作用域提升留下的 `x = default`）：挪到 using 前面。
                for between in (index + 1)..at {
                    output.push(statements[between].clone());
                }

                output.push(using_statement);
                index = at + 1;
                continue;
            }

            output.push(statements[index].clone());
            index += 1;
        }

        StructuredStatementFactory::block(output)
    }

    /// 一次折叠试探：`index` 处的资源赋值 + `at` 处的 finally-shaped try 全满足 C# 的折叠条件时，
    /// 返回 (`at`, 用 `using` 语句替换后的语句)；否则无。
    fn try_fold(
        statements: &[StructuredStatement],
        original_statements: &[StructuredStatement],
        index: usize,
        liveness: &StructuredLiveness,
    ) -> Option<(usize, StructuredStatement)> {
        let StructuredStatement::Semantic {
            statement: acquire_stmt,
            evidence: acquire_evidence,
        } = &statements[index]
        else {
            return None;
        };
        let SemanticStatementKind::Assign {
            target: resource,
            value: initializer,
        } = &acquire_stmt.kind
        else {
            return None;
        };
        let SemanticExpressionKind::Local {
            id: resource_id, ..
        } = &resource.kind
        else {
            return None;
        };
        let resource_id = *resource_id;

        let at = Self::next_guarded(statements, index + 1, resource_id, initializer);
        if at == 0 {
            return None;
        }
        let StructuredStatement::Try {
            body: guarded_body,
            handler: guarded_handler,
            evidence: guarded_evidence,
            is_finally: true,
            ..
        } = &statements[at]
        else {
            return None;
        };
        if !Self::is_dispose_of(guarded_handler, resource, initializer)
            || StructuredLocalWrites::writes(guarded_body, resource_id)
            || Self::read_after(statements, at + 1, resource_id)
        {
            return None;
        }
        // C# 按原块（`block.Statements`，即未重写的原树节点——liveness 按节点身份索引）取最小下标处。
        let site_index = at.min(original_statements.len() - 1);
        if liveness.live_after(&original_statements[site_index], resource_id) {
            return None;
        }

        Some((
            at,
            StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: guarded_body.clone(),
                evidence: acquire_evidence.union(guarded_evidence),
                is_lock: false,
            },
        ))
    }

    /// 资源赋值之后的那个 try：中间只许有不碰资源且不覆写初始化式读到的局部的声明（`x = default` / 常量），返回 try 的下标，没有返回 0。
    fn next_guarded(
        statements: &[StructuredStatement],
        start: usize,
        resource_id: i32,
        initializer: &Arc<SemanticExpression>,
    ) -> usize {
        let initializer_locals: HashSet<i32> = CoreWalk::all(Some(initializer))
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        for index in start..statements.len() {
            match &statements[index] {
                StructuredStatement::Try { .. } => return index,
                StructuredStatement::Semantic { statement, .. }
                    if Self::is_between_declaration(
                        statement,
                        resource_id,
                        &initializer_locals,
                    ) =>
                {
                    continue;
                }
                other if StructuredContinuation::is_invisible(other) => {
                    continue;
                }
                _ => return 0,
            }
        }

        0
    }

    fn is_between_declaration(
        statement: &SemanticStatement,
        resource_id: i32,
        initializer_locals: &HashSet<i32>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            return false;
        };
        *target_id != resource_id
            && !initializer_locals.contains(target_id)
            && (matches!(value.kind, SemanticExpressionKind::Constant { .. })
                || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "Default" | "Uninitialized")))
    }

    fn rewrite_nested(
        statement: &StructuredStatement,
        liveness: &StructuredLiveness,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, liveness),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then, liveness)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise, liveness))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body, liveness)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, liveness)),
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
                body: Box::new(Self::rewrite_block(body, liveness)),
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
                body: Box::new(Self::rewrite_block(body, liveness)),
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
                body: Box::new(Self::rewrite_block(body, liveness)),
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
                                body: Box::new(Self::rewrite_block(body, liveness)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default, liveness)),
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
                body: Box::new(Self::rewrite_block(body, liveness)),
                handler: Box::new(Self::rewrite_block(handler, liveness)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause| super::structured_ast::CatchClause {
                                body: Box::new(Self::rewrite_block(&clause.body, liveness)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(Self::rewrite_block(fin, liveness))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// finally 里只有 `res.Dispose()`（值类型或非字面 null 初始化式），或 `if (res != null) res.Dispose()`。
    fn is_dispose_of(
        handler: &StructuredStatement,
        resource: &Arc<SemanticExpression>,
        initializer: &Arc<SemanticExpression>,
    ) -> bool {
        let StructuredStatement::Block {
            statements: handler_statements,
            ..
        } = handler
        else {
            return false;
        };
        let visible: Vec<&StructuredStatement> = handler_statements
            .iter()
            .filter(|item| !StructuredContinuation::is_invisible(item))
            .collect();
        if visible.len() != 1 {
            return false;
        }

        let SemanticExpressionKind::Local {
            id: resource_id, ..
        } = &resource.kind
        else {
            return false;
        };
        let resource_id = *resource_id;

        match visible[0] {
            StructuredStatement::Semantic { statement, .. } => {
                // 若初始化式是显式 null/0/default（或可返回 null 的 as 转换），无判空 `res.Dispose()` 会必抛 NRE，
                // 而 `using` 语义会先判空吞掉 NRE；其余场景（值类型、new、非空工厂调用被 clang 消掉空检）允许折叠。
                // C# 原式 `A && B || C || D`：`&&` 紧于 `||`，此处括号写全以免误读。
                let is_managed_value = matches!(resource.ty, TypeConstraint::ManagedValue { .. });
                let is_null_constant = matches!(&initializer.kind,
                    SemanticExpressionKind::Constant { value, .. }
                        if matches!(value, ConstValue::Null | ConstValue::I32(0) | ConstValue::I64(0) | ConstValue::U64(0)));
                let is_default_intrinsic = matches!(&initializer.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "Default" | "Uninitialized"));
                let is_as_cast = matches!(&initializer.kind,
                    SemanticExpressionKind::Unary { operator, .. }
                        if operator.as_ref() == "as");
                if (!is_managed_value && is_null_constant) || is_default_intrinsic || is_as_cast {
                    return false;
                }

                Self::is_dispose_call(statement, resource_id)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                ..
            } if Self::is_null_guard(condition, resource_id) => {
                let StructuredStatement::Block {
                    statements: then_statements,
                    ..
                } = &**then
                else {
                    return false;
                };
                let inner: Vec<&StructuredStatement> = then_statements
                    .iter()
                    .filter(|item| !StructuredContinuation::is_invisible(item))
                    .collect();
                inner.len() == 1
                    && matches!(
                        inner[0],
                        StructuredStatement::Semantic { statement: guarded, .. }
                            if Self::is_dispose_call(guarded, resource_id)
                    )
            }
            _ => false,
        }
    }

    fn is_dispose_call(statement: &SemanticStatement, resource_id: i32) -> bool {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            arguments,
            display_name: name,
            ..
        } = &value.kind
        else {
            return false;
        };
        if arguments.len() != 0 {
            return false;
        }
        let SemanticExpressionKind::Local {
            id: receiver_id, ..
        } = &receiver.kind
        else {
            return false;
        };
        *receiver_id == resource_id && (name.as_ref() == "Dispose" || name.ends_with(".Dispose"))
    }

    fn is_null_guard(condition: &Arc<SemanticExpression>, resource_id: i32) -> bool {
        Self::is_null_guard_side(condition, resource_id, true)
            || Self::is_null_guard_side(condition, resource_id, false)
    }

    /// `local_on_left` 为真时认 `local != null-const`，否则认镜像的 `null-const != local`；
    /// 两臂的合取/析取与 C# 原式一致（左臂先算、真即短路）。
    fn is_null_guard_side(
        condition: &Arc<SemanticExpression>,
        resource_id: i32,
        local_on_left: bool,
    ) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return false;
        };
        if operator.as_ref() != "!=" {
            return false;
        }
        let (local_side, const_side): (&Arc<SemanticExpression>, &Arc<SemanticExpression>) =
            if local_on_left {
                (left, right)
            } else {
                (right, left)
            };
        let SemanticExpressionKind::Local { id, .. } = &local_side.kind else {
            return false;
        };
        *id == resource_id
            && matches!(&const_side.kind,
                SemanticExpressionKind::Constant { value, .. }
                    if matches!(value, ConstValue::I64(0) | ConstValue::U64(0) | ConstValue::I32(0) | ConstValue::Null))
    }

    #[allow(dead_code)]
    fn assigns_local(statement: &StructuredStatement, local_id: i32) -> bool {
        Self::semantics(statement).iter().any(|item| {
            matches!(&item.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
        })
    }

    /// try 之后、资源被重新赋值之前还有人读它就不是 using（出了作用域读不到）。
    fn read_after(statements: &[StructuredStatement], start: usize, local_id: i32) -> bool {
        for index in start..statements.len() {
            for semantic in Self::semantics(&statements[index]) {
                if let SemanticStatementKind::Assign { target, value } = &semantic.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && *target_id == local_id
                {
                    return CoreWalk::all(Some(value))
                        .iter()
                        .any(|local| matches!(&local.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id));
                }

                if CoreWalk::all_statement(&semantic)
                    .iter()
                    .any(|local| matches!(&local.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
                {
                    return true;
                }
            }
        }

        false
    }

    fn semantics(statement: &StructuredStatement) -> Vec<SemanticStatement> {
        fn expression_statement(
            value: &Arc<SemanticExpression>,
            evidence: &EvidenceSet,
        ) -> SemanticStatement {
            SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: value.clone(),
                },
                evidence: evidence.clone(),
            }
        }

        match statement {
            StructuredStatement::Semantic { statement, .. } => vec![statement.clone()],
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .flat_map(|child| Self::semantics(child))
                .collect(),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let mut output = vec![expression_statement(condition, evidence)];
                output.extend(Self::semantics(then));
                if let Some(otherwise) = otherwise {
                    output.extend(Self::semantics(otherwise));
                }
                output
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            }
            | StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let mut output = vec![expression_statement(condition, evidence)];
                output.extend(Self::semantics(body));
                output
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                ..
            } => {
                let mut output = vec![
                    initializer.clone(),
                    expression_statement(condition, evidence),
                    iterator.clone(),
                ];
                output.extend(Self::semantics(body));
                output
            }
            StructuredStatement::ForEach {
                collection,
                body,
                evidence,
                ..
            } => {
                let mut output = vec![expression_statement(collection, evidence)];
                output.extend(Self::semantics(body));
                output
            }
            StructuredStatement::Using {
                initializer,
                body,
                evidence,
                ..
            } => {
                let mut output = vec![expression_statement(initializer, evidence)];
                output.extend(Self::semantics(body));
                output
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let mut output = vec![expression_statement(selector, evidence)];
                for case in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        continue;
                    };
                    output.extend(Self::semantics(body));
                }
                output.extend(Self::semantics(default));
                output
            }
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
                .iter()
                .flat_map(|child| Self::semantics(child))
                .collect(),
            _ => Vec::new(),
        }
    }
}
