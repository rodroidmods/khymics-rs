//! Port of `Khymics.Decompiler/Structuring/StructuredUnusedAssignPass.cs` (1387 lines):
//! 删掉从未被读过的纯赋值，并剥掉 `typeof(T)` / `metadata.type:T`
//! / `metadata.method:Type::Name` 上多余的局部实参。
//!
//! il2cpp（2020–6000）把 TypeInfo 先装进寄存器再交给
//! `Enum.GetValues`：`t = typeof(E); GetValues(metadata.type:E(t))`。
//! 委托构造同样：`adrp+add` 先把 MethodInfo 槽装进 callee-saved，
//! 再 `new Action(this, metadata.method:Type::OnFoo)`。名字里已经有
//! 方法，发射层也不看页地址 / 偏置。未读的那份槽就是死的。
//! 同样，越界检查摊平后常留下未读的 `n = arr.Length`。
//!
//! 只删可证无副作用的右值。用户的 `Type t = typeof(E); Use(t)` 仍会读 t，不动。
//! 调用、分配一律保留。迭代到不动点。
//! 未读的 ABI leftover（未绑定 live-in / caller-saved）也删——文案是本仓库
//! lowering 的标记，跟 Unity / metadata 版本无关。用户自己的 Unknown 不动。
//!
//! NOTE(port): C# 开头 `context.FieldLookup as IStaticFieldLookup` 在 Rust 对应为
//! `StructuredResugaringContext.statics` 槽（本趟无自有 statics 槽，故直接回落到
//! 该槽，即建立模式 `self.statics.clone().or_else(|| context.statics.clone())` 的
//! 无自有槽形态）。仅两处吃 `statics` 的判据（`IsUnreadTlsHostAllocation` /
//! `IsTlsHelperResidue` 的 ThreadStatic 一侧）在该槽为 `None` 时不触发，与 C#
//! `statics == null` 时逐字一致。
//! NOTE(port): C# 各处 `ReferenceEquals` 未变判据（`DropDeadStoresInBlock` 的 `changed`）
//! 在 Rust 值语义下以结构相等判；`Sweep` 中语句体位置（C# 类型恒为 Block、永不为 null）
//! 在 Rust 若遇直接的 Semantic 体则保守保留原句。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    ByRefDirection, SemanticAbi, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::leftover_allocation_folding::UNINITIALIZED_NAME;
use crate::semantics::runtime_structure_folding::INTERNAL_CALL_PREFIX;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::IStaticFieldLookup;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_cxx_personality::{CAUGHT_EXCEPTION_NAME, CAUGHT_WRAPPER_NAME};
use super::structured_expression_walk::StructuredExpressionWalk as StructuredTreeWalk;
use super::structured_jump_scopes::StructuredRewrite;
use super::structured_labels::StructuredLabels;
use super::structured_liveness::StructuredLiveness;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredUnusedAssignPass : IStructuredResugaringPass`。
pub struct StructuredUnusedAssignPass;

impl Default for StructuredUnusedAssignPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredUnusedAssignPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredUnusedAssignPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        // NOTE(port): 本趟无自有 statics 槽，回落到 `context.statics`（见文件头）。
        let statics_face = context.statics.clone();
        let statics: Option<&(dyn IStaticFieldLookup + Send + Sync)> = statics_face.as_deref();
        let host = context.semantic.method.declaring_type.clone();
        let captured = StructuredLiveness::collect_captured(&body);
        let mut current = Self::drop_trailing_default_block(&Self::drop_overwritten_block(
            &Self::strip_type_handle_args_block(&body),
            statics,
            &captured,
            &HashSet::new(),
        ));
        for _round in 0..16 {
            let mut reads: HashSet<i32> = HashSet::new();
            Self::collect_reads(&current, &mut reads);
            let swept = Self::sweep_block(&current, &reads, statics, &host);
            let next = Self::drop_dead_stores(&swept, statics);
            if Self::same_shape(&current, &next) {
                return Box::new(next);
            }

            current = next;
        }

        Box::new(current)
    }
}

impl StructuredUnusedAssignPass {
    /// 活跃性驱动的死存储消除：当纯赋值 `v = expr` 之后沿全部可达控制流路径（含 if/switch/try/loop/goto）
    /// 都不可能先读到 `v` 时，该赋值是死的（典型来源：EH 展开块 `_Unwind_Resume` 被剥离后，
    /// 仅服务于异常清理槽的栈复用赋值残留，而 `v` 在别处另有独立生命周期、先写后读，全局读计数不为 0）。
    /// 不删 `Default()` / `Uninitialized()`（确定赋值初始化由专用 pass 管理）。
    fn drop_dead_stores(
        root: &StructuredStatement,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    ) -> StructuredStatement {
        let liveness = StructuredLiveness::new(root);
        Self::drop_dead_stores_in_block(root, &liveness, statics)
    }

    fn drop_dead_stores_in_block(
        block: &StructuredStatement,
        liveness: &StructuredLiveness,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut changed = false;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } = statement
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !Self::is_default_or_uninitialized(value)
                && Self::is_droppable(value, statics)
                && !liveness.live_after(statement, *id)
            {
                changed = true;
                continue;
            }

            let rewritten = StructuredRewrite::map_blocks(statement, &|inner| {
                Self::drop_dead_stores_in_block(inner, liveness, statics)
            });
            changed |= rewritten != *statement;
            output.push(rewritten);
        }

        if changed {
            StructuredStatementFactory::block(output)
        } else {
            block.clone()
        }
    }

    fn is_default_or_uninitialized(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "Default" || name.as_ref() == "Uninitialized"
        )
    }

    fn same_shape(left: &StructuredStatement, right: &StructuredStatement) -> bool {
        Self::count_statements(left) == Self::count_statements(right)
    }

    fn count_statements(statement: &StructuredStatement) -> usize {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().map(Self::count_statements).sum()
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                1 + Self::count_statements(then)
                    + otherwise
                        .as_ref()
                        .map_or(0, |otherwise| Self::count_statements(otherwise))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => 1 + Self::count_statements(body),
            StructuredStatement::Switch { cases, default, .. } => {
                1 + cases
                    .iter()
                    .map(|item| {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            return 0;
                        };
                        Self::count_statements(body)
                    })
                    .sum::<usize>()
                    + Self::count_statements(default)
            }
            StructuredStatement::Try { .. } => {
                1 + StructuredBlocks::children(statement)
                    .iter()
                    .map(Self::count_statements)
                    .sum::<usize>()
            }
            _ => 1,
        }
    }

    fn strip_type_handle_args_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return Self::strip_type_handle_args(block);
        };
        StructuredStatementFactory::block(statements.iter().map(Self::strip_type_handle_args))
    }

    fn strip_type_handle_args(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::strip_type_handle_args_semantic(statement),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::strip_type_handle_args_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: Arc::new(Self::strip_type_handle_args_expr(condition)),
                then: Box::new(Self::strip_type_handle_args(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::strip_type_handle_args(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: Arc::new(Self::strip_type_handle_args_expr(condition)),
                body: Box::new(Self::strip_type_handle_args(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::strip_type_handle_args(body)),
                condition: Arc::new(Self::strip_type_handle_args_expr(condition)),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                evidence,
            } => StructuredStatement::For {
                initializer: Self::strip_type_handle_args_semantic(initializer),
                condition: Arc::new(Self::strip_type_handle_args_expr(condition)),
                iterator: Self::strip_type_handle_args_semantic(iterator),
                body: Box::new(Self::strip_type_handle_args(body)),
                evidence: evidence.clone(),
                extra_initializers: Arc::from(
                    extra_initializers
                        .iter()
                        .map(Self::strip_type_handle_args_semantic)
                        .collect::<Vec<_>>(),
                ),
                extra_iterators: Arc::from(
                    extra_iterators
                        .iter()
                        .map(Self::strip_type_handle_args_semantic)
                        .collect::<Vec<_>>(),
                ),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item
                    .as_ref()
                    .map(|item| Arc::new(Self::strip_type_handle_args_expr(item))),
                collection: Arc::new(Self::strip_type_handle_args_expr(collection)),
                body: Box::new(Self::strip_type_handle_args(body)),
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
                resource: Arc::new(Self::strip_type_handle_args_expr(resource)),
                initializer: Arc::new(Self::strip_type_handle_args_expr(initializer)),
                body: Box::new(Self::strip_type_handle_args(body)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: Arc::new(Self::strip_type_handle_args_expr(selector)),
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
                                matches: Arc::from(
                                    matches
                                        .iter()
                                        .map(Self::strip_type_handle_args_expr)
                                        .collect::<Vec<_>>(),
                                ),
                                body: Box::new(Self::strip_type_handle_args(body)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::strip_type_handle_args(default)),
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
                body: Box::new(Self::strip_type_handle_args(body)),
                handler: Box::new(Self::strip_type_handle_args(handler)),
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
                                body: Box::new(Self::strip_type_handle_args(&clause.body)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.as_ref().map(|filter| {
                                    Arc::new(Self::strip_type_handle_args_expr(filter))
                                }),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(Self::strip_type_handle_args(fin))),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }

    fn strip_type_handle_args_semantic(statement: &SemanticStatement) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(Self::strip_type_handle_args_expr(target)),
                    value: Arc::new(Self::strip_type_handle_args_expr(value)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Arc::new(Self::strip_type_handle_args_expr(value)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value
                        .as_ref()
                        .map(|value| Arc::new(Self::strip_type_handle_args_expr(value))),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Arc::new(Self::strip_type_handle_args_expr(value)),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(
                        arguments
                            .iter()
                            .map(Self::strip_type_handle_args_expr)
                            .collect::<Vec<_>>(),
                    ),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Arc::new(Self::strip_type_handle_args_expr(condition)),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn strip_type_handle_args_expr(expression: &SemanticExpression) -> SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::is_metadata_usage(name) => {
                let mut stripped = expression.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut stripped.kind
                {
                    *args = Arc::from(
                        arguments
                            .iter()
                            .filter(|item| {
                                !matches!(item.kind, SemanticExpressionKind::Local { .. })
                            })
                            .map(Self::strip_type_handle_args_expr)
                            .collect::<Vec<_>>(),
                    );
                }
                stripped
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let mut stripped = expression.clone();
                if let SemanticExpressionKind::Binary {
                    left: new_left,
                    right: new_right,
                    ..
                } = &mut stripped.kind
                {
                    *new_left = Arc::new(Self::strip_type_handle_args_expr(left));
                    *new_right = Arc::new(Self::strip_type_handle_args_expr(right));
                }
                stripped
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut stripped = expression.clone();
                if let SemanticExpressionKind::Unary {
                    operand: new_operand,
                    ..
                } = &mut stripped.kind
                {
                    *new_operand = Arc::new(Self::strip_type_handle_args_expr(operand));
                }
                stripped
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let new_receiver = receiver
                    .as_ref()
                    .map(|receiver| Arc::new(Self::strip_type_handle_args_expr(receiver)));
                let new_arguments: Arc<[SemanticExpression]> = Arc::from(
                    arguments
                        .iter()
                        .map(Self::strip_type_handle_args_expr)
                        .collect::<Vec<_>>(),
                );
                let mut stripped = expression.clone();
                if let SemanticExpressionKind::Call {
                    receiver: out_receiver,
                    arguments: out_arguments,
                    ..
                } = &mut stripped.kind
                {
                    *out_receiver = new_receiver;
                    *out_arguments = new_arguments;
                }
                stripped
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let new_arguments: Arc<[SemanticExpression]> = Arc::from(
                    arguments
                        .iter()
                        .map(Self::strip_type_handle_args_expr)
                        .collect::<Vec<_>>(),
                );
                let mut stripped = expression.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut stripped.kind
                {
                    *args = new_arguments;
                }
                stripped
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let new_receiver = receiver
                    .as_ref()
                    .map(|receiver| Arc::new(Self::strip_type_handle_args_expr(receiver)));
                let mut stripped = expression.clone();
                if let SemanticExpressionKind::Field {
                    receiver: out_receiver,
                    ..
                } = &mut stripped.kind
                {
                    *out_receiver = new_receiver;
                }
                stripped
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let new_array = Arc::new(Self::strip_type_handle_args_expr(array));
                let new_index = Arc::new(Self::strip_type_handle_args_expr(index));
                let new_second = second
                    .as_ref()
                    .map(|second| Arc::new(Self::strip_type_handle_args_expr(second)));
                let mut stripped = expression.clone();
                if let SemanticExpressionKind::ArrayElement {
                    array: out_array,
                    index: out_index,
                    second: out_second,
                    ..
                } = &mut stripped.kind
                {
                    *out_array = new_array;
                    *out_index = new_index;
                    *out_second = new_second;
                }
                stripped
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let new_arguments: Arc<[SemanticExpression]> = Arc::from(
                    arguments
                        .iter()
                        .map(Self::strip_type_handle_args_expr)
                        .collect::<Vec<_>>(),
                );
                let mut stripped = expression.clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: args, ..
                } = &mut stripped.kind
                {
                    *args = new_arguments;
                }
                stripped
            }
            SemanticExpressionKind::NewArray { .. } => {
                let mapped = SemanticExpression::map_operands(
                    &Arc::new(expression.clone()),
                    &|operand: Arc<SemanticExpression>| {
                        Arc::new(Self::strip_type_handle_args_expr(&operand))
                    },
                );
                (*mapped).clone()
            }
            _ => expression.clone(),
        }
    }

    fn is_type_handle(name: &str) -> bool {
        name.starts_with("metadata.type:") || name.starts_with("typeof:")
    }

    fn is_method_usage(name: &str) -> bool {
        name.starts_with("metadata.method:")
    }

    fn is_metadata_usage(name: &str) -> bool {
        Self::is_type_handle(name) || Self::is_method_usage(name)
    }

    fn collect_reads(statement: &StructuredStatement, reads: &mut HashSet<i32>) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    Self::collect_reads_expr(value, reads);
                    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                        Self::collect_reads_expr(target, reads);
                    }
                } else {
                    for expression in SemanticExpressionWalk::all_statement(statement) {
                        Self::collect_local(&expression, reads);
                    }
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_reads(child, reads);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::collect_reads_expr(condition, reads);
                Self::collect_reads(then, reads);
                if let Some(otherwise) = otherwise {
                    Self::collect_reads(otherwise, reads);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                Self::collect_reads_expr(condition, reads);
                Self::collect_reads(body, reads);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::collect_reads_expr(condition, reads);
                Self::collect_reads(body, reads);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                Self::collect_assign_reads(initializer, reads);
                for extra_init in extra_initializers.iter() {
                    Self::collect_assign_reads(extra_init, reads);
                }
                Self::collect_reads_expr(condition, reads);
                Self::collect_assign_reads(iterator, reads);
                for extra_iter in extra_iterators.iter() {
                    Self::collect_assign_reads(extra_iter, reads);
                }
                Self::collect_reads(body, reads);
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                Self::collect_reads_expr(collection, reads);
                Self::collect_reads(body, reads);
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                Self::collect_reads_expr(initializer, reads);
                Self::collect_reads(body, reads);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::collect_reads_expr(selector, reads);
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = item else {
                        continue;
                    };
                    for matched in matches.iter() {
                        Self::collect_reads_expr(matched, reads);
                    }
                    Self::collect_reads(body, reads);
                }
                Self::collect_reads(default, reads);
            }
            StructuredStatement::Try { .. } => {
                let StructuredStatement::Try { body, .. } = statement else {
                    unreachable!("matched Try above")
                };
                Self::collect_reads(body, reads);
                for clause in statement.try_all_catches().iter() {
                    if let Some(filter) = &clause.filter {
                        Self::collect_reads_expr(filter, reads);
                    }
                    Self::collect_reads(&clause.body, reads);
                }
                if let Some(finally_block) = statement.try_effective_finally() {
                    Self::collect_reads(&finally_block, reads);
                }
            }
            _ => {}
        }
    }

    fn collect_assign_reads(assign: &SemanticStatement, reads: &mut HashSet<i32>) {
        let SemanticStatementKind::Assign { target, value } = &assign.kind else {
            return;
        };
        Self::collect_reads_expr(value, reads);
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            Self::collect_reads_expr(target, reads);
        }
    }

    fn collect_reads_expr(expression: &SemanticExpression, reads: &mut HashSet<i32>) {
        for node in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))) {
            Self::collect_local(&node, reads);
        }
    }

    fn collect_local(expression: &SemanticExpression, reads: &mut HashSet<i32>) {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            reads.insert(*id);
        } else if let SemanticExpressionKind::Lambda {
            structured_body: Some(structured),
            ..
        } = &expression.kind
        {
            Self::collect_reads(structured, reads);
        }
    }

    /// 同一块里 `x = Default(); x = y` 的前一次是作用域提升，不是源码。
    /// il2cpp（2020–6000）按值抄结构体时还常留下
    /// `t = default(T); t.f = leftover; t = whole`：字段写发生在整颗覆盖之前，
    /// 接收者不是对 `t` 的值读。只删可证无副作用、且在下一次同级赋值之前
    /// 没有真读的右值。`x = Default(); if (…) x = y` 的 Default 是汇合初值，不动。
    /// 同级的 `F(out x)` 也是覆盖：out 实参在被调方返回前必被写、被调方不能先读它（ECMA-334 §15.6.2.5），
    /// il2cpp 在入口给 out 实参的栈槽清的零（`x = 0; …; TryGet(…, out x)`，Car.UpdateUpgrades）源码里没有。
    fn drop_overwritten_block(
        block: &StructuredStatement,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        captured: &HashSet<i32>,
        protected_by_handler: &HashSet<i32>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements: block_statements,
            ..
        } = block
        else {
            return block.clone();
        };
        let mut statements: Vec<StructuredStatement> = block_statements
            .iter()
            .map(|item| Self::drop_overwritten(item, statics, captured, protected_by_handler))
            .collect();
        let mut skip: HashSet<usize> = HashSet::new();
        for index in 0..statements.len() {
            if matches!(statements[index], StructuredStatement::If { .. }) {
                let branch = statements[index].clone();
                let rewritten = Self::drop_overwritten_in_arms(
                    &branch,
                    &statements,
                    index + 1,
                    statics,
                    captured,
                    protected_by_handler,
                );
                statements[index] = rewritten;
                continue;
            }

            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } = &statements[index]
            else {
                continue;
            };
            let by_out = matches!(value.kind, SemanticExpressionKind::Constant { .. })
                && matches!(&target.kind, SemanticExpressionKind::Local { id: slot, .. } if Self::overwritten_by_out(&statements, index + 1, *slot));
            if !Self::is_droppable(value, statics) && !by_out {
                continue;
            }
            let Some(local_id) = Self::overwritten_local(target) else {
                continue;
            };
            if captured.contains(&local_id) && Self::is_default_or_uninitialized(value) {
                continue;
            }
            if !Self::has_later_assign(&statements, index + 1, local_id) {
                continue;
            }
            if Self::read_before_reassign(
                &statements,
                index + 1,
                local_id,
                statics,
                captured,
                protected_by_handler,
            ) {
                continue;
            }

            skip.insert(index);
        }

        StructuredStatementFactory::block(
            statements
                .into_iter()
                .enumerate()
                .filter(|(index, _)| !skip.contains(index))
                .map(|(_, statement)| statement),
        )
    }

    /// 汇合之后紧接着整个盖掉的局部，臂尾那次写也是死的：`if (c) { x = alloc; a = 1; } else { x = alloc; a = 2; } x = new T(a);`
    /// （尾巴合并把 `new T(a)` 的构造留在汇合点，各臂只剩分配）。臂里写之后只许有不读它、不跳转的简单语句。
    fn drop_overwritten_in_arms(
        branch: &StructuredStatement,
        statements: &[StructuredStatement],
        next: usize,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        captured: &HashSet<i32>,
        protected_by_handler: &HashSet<i32>,
    ) -> StructuredStatement {
        fn arm(
            arm: &StructuredStatement,
            statements: &[StructuredStatement],
            next: usize,
            statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
            captured: &HashSet<i32>,
            protected_by_handler: &HashSet<i32>,
        ) -> StructuredStatement {
            let StructuredStatement::Block {
                statements: arm_statements,
                evidence,
            } = arm
            else {
                return arm.clone();
            };
            for index in (0..arm_statements.len()).rev() {
                let StructuredStatement::Semantic {
                    statement: sem_statement,
                    ..
                } = &arm_statements[index]
                else {
                    return arm.clone();
                };
                if matches!(
                    sem_statement.kind,
                    SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::Return { .. }
                        | SemanticStatementKind::Throw { .. }
                ) {
                    return arm.clone();
                }

                let SemanticStatementKind::Assign { target, value } = &sem_statement.kind else {
                    continue;
                };
                if !StructuredUnusedAssignPass::is_droppable(value, statics) {
                    continue;
                }
                let Some(local_id) = StructuredUnusedAssignPass::overwritten_local(target) else {
                    continue;
                };
                if captured.contains(&local_id)
                    && StructuredUnusedAssignPass::is_default_or_uninitialized(value)
                {
                    continue;
                }
                if StructuredUnusedAssignPass::has_later_assign(statements, next, local_id)
                    && !StructuredUnusedAssignPass::read_before_reassign(
                        statements,
                        next,
                        local_id,
                        statics,
                        captured,
                        protected_by_handler,
                    )
                    && !StructuredUnusedAssignPass::read_before_reassign(
                        &arm_statements[index + 1..],
                        0,
                        local_id,
                        statics,
                        captured,
                        protected_by_handler,
                    )
                {
                    // NOTE(port): C# 此处传 `[..arm.Statements]` 全臂加 `index + 1` 起点；
                    // 下行传从 `index + 1` 起的切片加起点 0，扫描范围相同而免另造数组。
                    return StructuredStatement::Block {
                        statements: Arc::from(
                            arm_statements
                                .iter()
                                .enumerate()
                                .filter(|(at, _)| *at != index)
                                .map(|(_, statement)| statement.clone())
                                .collect::<Vec<_>>(),
                        ),
                        evidence: evidence.clone(),
                    };
                }
            }

            arm.clone()
        }

        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = branch
        else {
            return branch.clone();
        };
        let new_then = arm(
            then,
            statements,
            next,
            statics,
            captured,
            protected_by_handler,
        );
        let new_otherwise = otherwise.as_ref().map(|other| {
            arm(
                other,
                statements,
                next,
                statics,
                captured,
                protected_by_handler,
            )
        });
        let otherwise_same = match (&new_otherwise, otherwise) {
            (None, None) => true,
            (Some(mapped), Some(original)) => mapped == &**original,
            _ => false,
        };
        if new_then == **then && otherwise_same {
            branch.clone()
        } else {
            StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(new_then),
                otherwise: new_otherwise.map(Box::new),
                evidence: evidence.clone(),
            }
        }
    }

    fn drop_overwritten(
        statement: &StructuredStatement,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        captured: &HashSet<i32>,
        protected_by_handler: &HashSet<i32>,
    ) -> StructuredStatement {
        if let StructuredStatement::Try {
            body,
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
        } = statement
        {
            // try 体（以及有 finally 保护的 catch 体）内：若对应处理器读了局部 v，则中间任何可能抛异常的语句都会让 v 提前被处理器读到！
            let mut body_protected: HashSet<i32> = protected_by_handler.clone();
            for clause in statement.try_all_catches().iter() {
                if let Some(filter) = &clause.filter {
                    Self::collect_reads_expr(filter, &mut body_protected);
                }
                Self::collect_reads(&clause.body, &mut body_protected);
            }

            let mut catch_protected: Option<HashSet<i32>> = None;
            if let Some(finally_block) = statement.try_effective_finally() {
                Self::collect_reads(&finally_block, &mut body_protected);
                let mut protected_set: HashSet<i32> = protected_by_handler.clone();
                Self::collect_reads(&finally_block, &mut protected_set);
                catch_protected = Some(protected_set);
            }

            let catch_handler_protected: &HashSet<i32> = match &catch_protected {
                Some(set) => set,
                None => protected_by_handler,
            };
            let handler_protected: &HashSet<i32> = if *is_finally {
                protected_by_handler
            } else {
                catch_handler_protected
            };
            return StructuredStatement::Try {
                body: Box::new(Self::drop_overwritten(
                    body,
                    statics,
                    captured,
                    &body_protected,
                )),
                handler: Box::new(Self::drop_overwritten(
                    handler,
                    statics,
                    captured,
                    handler_protected,
                )),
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
                                body: Box::new(Self::drop_overwritten(
                                    &clause.body,
                                    statics,
                                    captured,
                                    catch_handler_protected,
                                )),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally.as_ref().map(|fin| {
                    Box::new(Self::drop_overwritten(
                        fin,
                        statics,
                        captured,
                        protected_by_handler,
                    ))
                }),
                is_fault: *is_fault,
            };
        }

        StructuredRewrite::map_blocks(statement, &|inner| {
            Self::drop_overwritten_block(inner, statics, captured, protected_by_handler)
        })
    }

    /// 作用域提升的 `Default()` 代进字段之后，会紧挨着盖掉刚写上的值：
    /// `_uvs = new Vector2[n]; _uvs = default;`。2020–6000 的数组字段都是
    /// 先 `newarr` 再 `stfld`，源码没有这第二次写。用户的 `null`
    /// 是常量，不是这个 intrinsic。中间夹了别的语句就不动——那次 Default 可能属于另一条边。
    /// 为避免误删用户有意紧接着清零结构体字段的 `s = x; s = default;`，
    /// 仅对 `Uninitialized`、局部、或紧跟在 `NewArray`/`NewObject` 之后的 `Default` 生效。
    fn drop_trailing_default_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements: block_statements,
            ..
        } = block
        else {
            return block.clone();
        };
        let statements: Vec<StructuredStatement> = block_statements
            .iter()
            .map(Self::drop_trailing_default)
            .collect();
        let mut skip: HashSet<usize> = HashSet::new();
        for index in 1..statements.len() {
            let Some((target, is_uninitialized)) = Self::is_default_assign(&statements[index])
            else {
                continue;
            };

            let mut previous: i32 = index as i32 - 1;
            while previous >= 0 {
                let Some((earlier_default, _)) =
                    Self::is_default_assign(&statements[previous as usize])
                else {
                    break;
                };
                if !Self::same_assign_target(&earlier_default, &target) {
                    break;
                }
                previous -= 1;
            }

            if previous >= 0
                && let StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target: earlier,
                                    value,
                                },
                            ..
                        },
                    ..
                } = &statements[previous as usize]
                && Self::same_assign_target(earlier, &target)
                && !Self::is_default_value(value)
                && (is_uninitialized
                    || matches!(target.kind, SemanticExpressionKind::Local { .. })
                    || matches!(
                        value.kind,
                        SemanticExpressionKind::NewArray { .. }
                            | SemanticExpressionKind::NewObject { .. }
                    ))
            {
                skip.insert(index);
            }
        }

        StructuredStatementFactory::block(
            statements
                .into_iter()
                .enumerate()
                .filter(|(index, _)| !skip.contains(index))
                .map(|(_, statement)| statement),
        )
    }

    fn drop_trailing_default(statement: &StructuredStatement) -> StructuredStatement {
        StructuredRewrite::map_blocks(statement, &|inner| Self::drop_trailing_default_block(inner))
    }

    fn is_default_assign(statement: &StructuredStatement) -> Option<(SemanticExpression, bool)> {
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
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind else {
            return None;
        };
        if name.as_ref() == "Default" || name.as_ref() == "Uninitialized" {
            Some(((**target).clone(), name.as_ref() == "Uninitialized"))
        } else {
            None
        }
    }

    fn is_default_value(value: &SemanticExpression) -> bool {
        matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "Default" || name.as_ref() == "Uninitialized"
        )
    }

    fn same_assign_target(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: left_id, .. },
                SemanticExpressionKind::Local { id: right_id, .. },
            ) => left_id == right_id,
            (
                SemanticExpressionKind::Field {
                    key: left_key,
                    receiver: left_receiver,
                    is_static: left_static,
                },
                SemanticExpressionKind::Field {
                    key: right_key,
                    receiver: right_receiver,
                    is_static: right_static,
                },
            ) => {
                left_static == right_static
                    && left_key == right_key
                    && Self::same_receiver(left_receiver.as_deref(), right_receiver.as_deref())
            }
            _ => false,
        }
    }

    fn same_receiver(
        left: Option<&SemanticExpression>,
        right: Option<&SemanticExpression>,
    ) -> bool {
        match (left, right) {
            (None, None) => true,
            (
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Local { id: left_id, .. },
                    ..
                }),
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Local { id: right_id, .. },
                    ..
                }),
            ) => left_id == right_id,
            (
                Some(SemanticExpression {
                    kind:
                        SemanticExpressionKind::Parameter {
                            index: left_index, ..
                        },
                    ..
                }),
                Some(SemanticExpression {
                    kind:
                        SemanticExpressionKind::Parameter {
                            index: right_index, ..
                        },
                    ..
                }),
            ) => left_index == right_index,
            _ => false,
        }
    }

    fn overwritten_local(target: &SemanticExpression) -> Option<i32> {
        match &target.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            // 仅值类型结构体局部的字段写才会在该局部本身被整颗覆写时变死；
            // 引用类型上的 `node.Next = cur; node = cur;` 是活堆写，绝不可删！
            SemanticExpressionKind::Field {
                is_static: false,
                key: _,
                receiver: Some(receiver),
            } => match &receiver.kind {
                SemanticExpressionKind::Local { id, .. }
                    if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    Some(*id)
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn has_later_assign(statements: &[StructuredStatement], start: usize, local_id: i32) -> bool {
        for statement in statements.iter().skip(start) {
            let StructuredStatement::Semantic { statement: sem, .. } = statement else {
                continue;
            };
            if let SemanticStatementKind::Assign { target, .. } = &sem.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                return true;
            }

            if Self::out_arguments(sem, local_id) > 0 {
                return true;
            }
        }

        false
    }

    /// 同级往后第一次覆盖这个局部的是 out 实参（不是直接赋值）。il2cpp 给每个局部清零，out 实参的栈槽地址交了出去，
    /// clang 删不掉这次清零；源码里是 `T x;` 或 `out T x`。这种初值即使是常量（不算可丢的右值）也能删。
    fn overwritten_by_out(statements: &[StructuredStatement], start: usize, local_id: i32) -> bool {
        for statement in statements.iter().skip(start) {
            let StructuredStatement::Semantic { statement: sem, .. } = statement else {
                continue;
            };
            if let SemanticStatementKind::Assign { target, .. } = &sem.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                return false;
            }

            if Self::out_arguments(sem, local_id) > 0 {
                return true;
            }
        }

        false
    }

    /// 这句（不算 lambda 体）里把这个局部当 out 实参交出去的次数。
    fn out_arguments(statement: &SemanticStatement, local_id: i32) -> i32 {
        let mut count: i32 = 0;
        let mut pending: Vec<Arc<SemanticExpression>> = SemanticExpressionWalk::roots(statement);
        while let Some(expression) = pending.pop() {
            if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
                continue;
            }

            if let SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } = &expression.kind
                && !parameter_types.is_empty()
            {
                for index in 0..arguments.len().min(parameter_types.len()) {
                    if matches!(&arguments[index].kind, SemanticExpressionKind::Local { id: passed, .. } if *passed == local_id)
                        && matches!(
                            &parameter_types[index],
                            TypeConstraint::ManagedByRef {
                                direction: ByRefDirection::Out,
                                ..
                            }
                        )
                    {
                        count += 1;
                    }
                }
            }

            for child in SemanticExpressionWalk::children(&expression) {
                pending.push(child);
            }
        }

        count
    }

    fn read_before_reassign(
        statements: &[StructuredStatement],
        start: usize,
        local_id: i32,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        captured: &HashSet<i32>,
        protected_by_handler: &HashSet<i32>,
    ) -> bool {
        for statement in statements.iter().skip(start) {
            let StructuredStatement::Semantic { statement: sem, .. } = statement else {
                if protected_by_handler.contains(&local_id) && Self::statement_may_throw(statement)
                {
                    return true;
                }
                if captured.contains(&local_id)
                    && StructuredTreeWalk::evaluated(statement).iter().any(|node| {
                        matches!(
                            node.kind,
                            SemanticExpressionKind::Call { .. }
                                | SemanticExpressionKind::NewObject { .. }
                        ) || matches!(
                            &node.kind,
                            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                                if name.as_ref().starts_with("call.")
                        )
                    })
                {
                    return true;
                }
                if Self::reads(statement, local_id)
                    || StructuredLabels::contains_jump_or_label(statement)
                    || Self::leaves_sequence(statement)
                {
                    return true;
                }
                continue;
            };

            if let SemanticStatementKind::Assign { target, value } = &sem.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                // t = y; t = t * s：覆盖赋值的右值仍读旧的 t，前一次不能删；
                // 若在 try 体中且 handler 读 t，且覆盖赋值右值可能抛异常（如 `step = GetNext();`），前一次也不能删！
                return Self::reads_assign(sem, local_id)
                    || (protected_by_handler.contains(&local_id)
                        && Self::expression_may_throw(value));
            }

            if let SemanticStatementKind::Assign {
                target,
                value: spilled,
            } = &sem.kind
                && let SemanticExpressionKind::Field {
                    is_static: false,
                    key: _,
                    receiver: Some(receiver),
                } = &target.kind
                && let SemanticExpressionKind::Local { id: scratch_id, .. } = &receiver.kind
                && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                && *scratch_id == local_id
            {
                if !Self::is_droppable(spilled, statics)
                    || Self::reads_expr(spilled, local_id)
                    || (protected_by_handler.contains(&local_id)
                        && Self::expression_may_throw(spilled))
                {
                    return true;
                }

                continue;
            }

            // `F(out x)`：除了这几个 out 实参之外这句不再提到它，就是覆盖（实参先求值，读不到 out 位上的旧值）。
            // 但若在 try 体中且 handler 读 x，F 抛出异常时 x 仍保持前一次赋值，绝不可删！
            let outs = Self::out_arguments(sem, local_id);
            if outs > 0 {
                if protected_by_handler.contains(&local_id) {
                    return true;
                }

                return SemanticExpressionWalk::all_statement(sem)
                    .iter()
                    .filter(|item| {
                        matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    })
                    .count()
                    > outs as usize;
            }

            // 在 try 体（或有 finally 保护的 catch 体）中，一旦处理器会读 localId，任何可能抛异常的中间语句都能让处理器读到前一次写。
            if protected_by_handler.contains(&local_id) && Self::statement_may_throw(statement) {
                return true;
            }

            // 被闭包 / 局部函数捕获的局部在任何调用点都可能被间接地读到，不能跨调用删掉前一次写。
            if captured.contains(&local_id)
                && StructuredTreeWalk::evaluated(statement).iter().any(|node| {
                    matches!(
                        node.kind,
                        SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::NewObject { .. }
                    ) || matches!(
                        &node.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.as_ref().starts_with("call.")
                    )
                })
            {
                return true;
            }

            // 区间里有 goto / 标签：跳转可以绕过后面的覆盖，从标签进来的路径没走过前面的写。
            // continue / break 同理：在覆盖之前离开这段，回到循环条件或走到循环后面，那里都可能读它
            // （Newtonsoft StringUtils.Trim：`start++; if (n != 0) continue; start = end;` 删掉 start++，条件里的 `s[start]` 每轮读同一个字符）。
            if Self::reads(statement, local_id)
                || StructuredLabels::contains_jump_or_label(statement)
                || Self::leaves_sequence(statement)
            {
                return true;
            }
        }

        false
    }

    fn statement_may_throw(statement: &StructuredStatement) -> bool {
        if let StructuredStatement::Semantic { statement: sem, .. } = statement {
            if matches!(
                sem.kind,
                SemanticStatementKind::Throw { .. } | SemanticStatementKind::StoreIntrinsic { .. }
            ) {
                return true;
            }

            if let SemanticStatementKind::Assign { target, .. } = &sem.kind
                && !matches!(target.kind, SemanticExpressionKind::Local { .. })
            {
                return true;
            }
        }

        StructuredTreeWalk::evaluated(statement)
            .iter()
            .any(|node| Self::expression_may_throw_node(node))
    }

    fn expression_may_throw(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::evaluated(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| Self::expression_may_throw_node(node))
    }

    fn expression_may_throw_node(node: &SemanticExpression) -> bool {
        match &node.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => false,
            SemanticExpressionKind::Call { .. } => !KnownPureCalls::cannot_throw(node),
            SemanticExpressionKind::NewObject { .. } => !KnownPureCalls::is_pure_new_object(node),
            SemanticExpressionKind::NewArray { .. } => true,
            SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Dereference { .. } => true,
            SemanticExpressionKind::Field {
                is_static: false,
                key: _,
                receiver: Some(receiver),
            } if matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index == -1) => {
                false
            }
            SemanticExpressionKind::Field {
                is_static: false,
                key: _,
                receiver: Some(receiver),
            } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => false,
            SemanticExpressionKind::Field { .. } => true,
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u" | "sdiv" | "udiv") =>
            {
                true
            }
            SemanticExpressionKind::Binary { .. } => false,
            SemanticExpressionKind::Unary { operator, .. }
                if matches!(operator.as_ref(), "cast" | "unbox" | "box") =>
            {
                true
            }
            SemanticExpressionKind::Unary { .. } => false,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(
                    name.as_ref(),
                    "Default"
                        | "Uninitialized"
                        | "ssa.select"
                        | "cselect"
                        | "truncate"
                        | "zero_extend"
                        | "sign_extend"
                ) =>
            {
                false
            }
            _ => true,
        }
    }

    /// 这句里有 continue / break（任何深度）：控制可能在这里离开当前的直线段。保守：嵌套循环里的也算。
    fn leaves_sequence(statement: &StructuredStatement) -> bool {
        if matches!(
            statement,
            StructuredStatement::Continue { .. } | StructuredStatement::Break { .. }
        ) {
            return true;
        }

        for child in StructuredBlocks::children(statement) {
            let StructuredStatement::Block { statements, .. } = &child else {
                continue;
            };
            for item in statements.iter() {
                if Self::leaves_sequence(item) {
                    return true;
                }
            }
        }

        false
    }

    fn reads(statement: &StructuredStatement, local_id: i32) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                if matches!(statement.kind, SemanticStatementKind::Assign { .. }) {
                    Self::reads_assign(statement, local_id)
                } else {
                    SemanticExpressionWalk::all_statement(statement).iter().any(|item| {
                        matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    })
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::reads_expr(condition, local_id)
                    || Self::reads(then, local_id)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::reads(otherwise, local_id))
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(|item| Self::reads(item, local_id))
            }
            StructuredStatement::While {
                condition, body, ..
            } => Self::reads_expr(condition, local_id) || Self::reads(body, local_id),
            StructuredStatement::DoWhile {
                body, condition, ..
            } => Self::reads(body, local_id) || Self::reads_expr(condition, local_id),
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                Self::reads_assign(initializer, local_id)
                    || (!extra_initializers.is_empty()
                        && extra_initializers
                            .iter()
                            .any(|init| Self::reads_assign(init, local_id)))
                    || Self::reads_expr(condition, local_id)
                    || Self::reads_assign(iterator, local_id)
                    || (!extra_iterators.is_empty()
                        && extra_iterators
                            .iter()
                            .any(|iter| Self::reads_assign(iter, local_id)))
                    || Self::reads(body, local_id)
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => Self::reads_expr(collection, local_id) || Self::reads(body, local_id),
            StructuredStatement::Using {
                initializer, body, ..
            } => Self::reads_expr(initializer, local_id) || Self::reads(body, local_id),
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::reads_expr(selector, local_id)
                    || cases.iter().any(|item| {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            return false;
                        };
                        Self::reads(body, local_id)
                    })
                    || Self::reads(default, local_id)
            }
            StructuredStatement::Try { catches, .. } => {
                (!catches.is_empty()
                    && catches.iter().any(|clause| {
                        clause
                            .filter
                            .as_ref()
                            .is_some_and(|filter| Self::reads_expr(filter, local_id))
                    }))
                    || StructuredBlocks::children(statement)
                        .iter()
                        .any(|child| Self::reads(child, local_id))
            }
            _ => false,
        }
    }

    fn reads_expr(expression: &SemanticExpression, local_id: i32) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|item| {
                matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            })
    }

    /// `t = …` 与 `t.f = …` 是写，不算对 `t` 的值读。右值里的 `t` 仍算读。
    fn reads_assign(assign: &SemanticStatement, local_id: i32) -> bool {
        let SemanticStatementKind::Assign { target, value } = &assign.kind else {
            return false;
        };
        if Self::reads_expr(value, local_id) {
            return true;
        }

        if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }

        // 仅当接收者是值类型局部（结构体字段写 `v.x = 1` 覆写的是 v 自身存储）才不算读；
        // 引用类型局部的字段写（`node = prev; node.Next = cur; node = cur;`）必须先读取对象引用 node！
        if let SemanticExpressionKind::Field {
            is_static: false,
            key: _,
            receiver: Some(receiver),
        } = &target.kind
            && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
        {
            return false;
        }

        Self::reads_expr(target, local_id)
    }

    fn sweep_block(
        block: &StructuredStatement,
        reads: &HashSet<i32>,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        host: &TypeKey,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(
            statements
                .iter()
                .filter_map(|statement| Self::sweep(statement, reads, statics, host)),
        )
    }

    fn sweep_body(
        statement: &StructuredStatement,
        reads: &HashSet<i32>,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        host: &TypeKey,
    ) -> Box<StructuredStatement> {
        // NOTE(port): C# 里各体位置类型恒为 Block，`Sweep` 永不返回 null；Rust 通用盒下
        // 若直接是可删的 Semantic 体（构造上不可能）保守保留原句。
        match Self::sweep(statement, reads, statics, host) {
            Some(swept) => Box::new(swept),
            None => Box::new(statement.clone()),
        }
    }

    fn sweep(
        statement: &StructuredStatement,
        reads: &HashSet<i32>,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        host: &TypeKey,
    ) -> Option<StructuredStatement> {
        if let StructuredStatement::Semantic { statement: sem, .. } = statement
            && let SemanticStatementKind::Assign { target, value } = &sem.kind
        {
            if Self::is_identity_assign(sem) {
                return None;
            }
            if let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &target.kind
                && matches!(
                    &receiver.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.as_ref() == "Default" || name.as_ref() == "Uninitialized"
                )
                && Self::is_droppable(value, statics)
            {
                return None;
            }
            if let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !reads.contains(id)
                && Self::is_droppable(value, statics)
            {
                return None;
            }
        }
        if let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Expression { value },
                    ..
                },
            ..
        } = statement
        {
            if Self::is_tls_helper_residue(value, statics, host) {
                return None;
            }
            // 纯数学调用没人读：`Mathf.Clamp01(t);` 是范围检查收完后剩下的那一次。
            if Self::is_pure_math_call(value)
                && matches!(&value.kind, SemanticExpressionKind::Call { arguments, .. } if arguments.iter().all(|item| Self::is_droppable_operand(item, statics)))
            {
                return None;
            }
        }

        match statement {
            StructuredStatement::Block { .. } => {
                Some(Self::sweep_block(statement, reads, statics, host))
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => Some(StructuredStatement::If {
                condition: condition.clone(),
                then: Self::sweep_body(then, reads, statics, host),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Self::sweep_body(otherwise, reads, statics, host)),
                evidence: evidence.clone(),
            }),
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => Some(StructuredStatement::While {
                condition: condition.clone(),
                body: Self::sweep_body(body, reads, statics, host),
                evidence: evidence.clone(),
            }),
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => Some(StructuredStatement::DoWhile {
                body: Self::sweep_body(body, reads, statics, host),
                condition: condition.clone(),
                evidence: evidence.clone(),
            }),
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => Some(StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Self::sweep_body(body, reads, statics, host),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            }),
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => Some(StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Self::sweep_body(body, reads, statics, host),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            }),
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => Some(StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Self::sweep_body(body, reads, statics, host),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            }),
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => Some(StructuredStatement::Switch {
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
                                body: Self::sweep_body(body, reads, statics, host),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Self::sweep_body(default, reads, statics, host),
                evidence: evidence.clone(),
            }),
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
            } => Some(StructuredStatement::Try {
                body: Self::sweep_body(body, reads, statics, host),
                handler: Self::sweep_body(handler, reads, statics, host),
                evidence: evidence.clone(),
                // 没人读的 catch 变量（接异常的局部后来的读都折掉了）：源码写不写它都一样，写了还占名字。
                exception: Self::kept_exception(exception.as_deref(), reads),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause| super::structured_ast::CatchClause {
                                body: Self::sweep_body(&clause.body, reads, statics, host),
                                evidence: clause.evidence.clone(),
                                exception: Self::kept_exception(clause.exception.as_deref(), reads),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Self::sweep_body(fin, reads, statics, host)),
                is_fault: *is_fault,
            }),
            other => Some(other.clone()),
        }
    }

    fn kept_exception(
        caught: Option<&SemanticExpression>,
        reads: &HashSet<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        caught.and_then(|caught| match &caught.kind {
            SemanticExpressionKind::Local { id, .. } if reads.contains(id) => {
                Some(Arc::new(caught.clone()))
            }
            _ => None,
        })
    }

    /// 回边 / 汇合抄写常留下 `x = x`。值没变，源码没有这次赋值。
    /// 不剥转换：`x = (int)x` 可能是截位。
    fn is_identity_assign(assign: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &assign.kind else {
            return false;
        };
        Self::same_lvalue(target, value)
    }

    fn same_lvalue(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: left_id, .. },
                SemanticExpressionKind::Local { id: right_id, .. },
            ) => left_id == right_id,
            (
                SemanticExpressionKind::Parameter {
                    index: left_index, ..
                },
                SemanticExpressionKind::Parameter {
                    index: right_index, ..
                },
            ) => left_index == right_index,
            (
                SemanticExpressionKind::Field {
                    key: left_key,
                    receiver: left_receiver,
                    is_static: left_static,
                },
                SemanticExpressionKind::Field {
                    key: right_key,
                    receiver: right_receiver,
                    is_static: right_static,
                },
            ) => {
                left_static == right_static
                    && left_key.name == right_key.name
                    && TypeKey::same_definition(&left_key.declaring_type, &right_key.declaring_type)
                    && match (left_receiver, right_receiver) {
                        (None, None) => true,
                        (Some(left_inner), Some(right_inner)) => {
                            Self::same_lvalue(left_inner, right_inner)
                        }
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// 只删编译器残留的那几类右值：类型句柄、Length/Count、局部拷贝、
    /// Default / 转换 / 纯比较 / 纯算术、页对齐的 ADRP 立即数、
    /// 以及未读的数组元素 / 字段读 / HFA 分栏 / 隐藏 MethodInfo*。
    /// 普通立即数赋值留下——CFG 测试和
    /// 用户的 `int n = 0` 都靠它们占位，死常量消除会把汇合尾的
    /// 标记一起吃掉。
    fn is_droppable(
        expression: &SemanticExpression,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    ) -> bool {
        if SemanticAbi::is_placeholder(expression) {
            return true;
        }
        match &expression.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Constant { .. } => Self::is_adrp_page(expression),
            SemanticExpressionKind::Unary { operator, operand } => {
                !matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "cast"
                        | "unbox"
                        | "box"
                ) && Self::is_droppable(operand, statics)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                Self::is_pure_operator(operator)
                    && Self::is_droppable_operand(left, statics)
                    && Self::is_droppable_operand(right, statics)
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                // 值类型上的纯取值访问器（`bounds.center.z`，内联的字段读）：读的是一颗值，不会抛。
                if !*is_static
                    && let Some(accessor) = receiver
                    && let SemanticExpressionKind::Call {
                        receiver: Some(owner),
                        ..
                    } = &accessor.kind
                    && matches!(owner.ty, TypeConstraint::ManagedValue { .. })
                    && InlinedAccessorPurity::is_pure_load(accessor)
                    && Self::is_droppable(owner, statics)
                {
                    return true;
                }

                let guard = Self::is_length_name(&key.name)
                    || receiver.is_none()
                    || receiver
                        .as_ref()
                        .is_some_and(|receiver| Self::is_copy_or_length_receiver(receiver))
                    || receiver.as_ref().is_some_and(|receiver| {
                        matches!(receiver.kind, SemanticExpressionKind::ArrayElement { .. })
                            && Self::is_droppable(receiver, statics)
                    });
                if guard {
                    return receiver
                        .as_ref()
                        .is_none_or(|receiver| Self::is_droppable(receiver, statics));
                }
                false
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                (second
                    .as_ref()
                    .is_none_or(|second| Self::is_droppable(second, statics)))
                    && (extra_indices.is_empty()
                        || extra_indices
                            .iter()
                            .all(|extra| Self::is_droppable_operand(extra, statics)))
                    && ((Self::is_droppable(array, statics) && Self::is_droppable(index, statics))
                        || (matches!(index.kind, SemanticExpressionKind::Constant { .. })
                            && Self::is_droppable(array, statics)))
            }
            SemanticExpressionKind::Call {
                display_name,
                receiver,
                arguments,
                method,
                ..
            } => {
                // Mathf / Math 的纯函数没有副作用。没人读的 compare.f(Clamp01(x), 0)
                // 只是编译器没看穿范围的标志位。
                if Self::is_pure_math_call(expression)
                    && arguments
                        .iter()
                        .all(|item| Self::is_droppable_operand(item, statics))
                {
                    return true;
                }
                if let Some(vector) = receiver
                    && KnownPureCalls::is_pure_value_getter(expression)
                    && Self::is_droppable(vector, statics)
                {
                    return true;
                }
                if matches!(display_name.as_ref(), "op_Implicit" | "op_Explicit")
                    && receiver.is_none()
                    && arguments.len() == 1
                    && KnownPureCalls::is_pure(expression)
                {
                    let converted = &arguments[0];
                    return Self::is_droppable(converted, statics)
                        || matches!(converted.kind, SemanticExpressionKind::Constant { .. });
                }
                if matches!(
                    display_name.as_ref(),
                    "op_Equality"
                        | "op_Inequality"
                        | "op_LessThan"
                        | "op_GreaterThan"
                        | "op_LessThanOrEqual"
                        | "op_GreaterThanOrEqual"
                ) && receiver.is_none()
                    && arguments.len() == 2
                    && KnownPureCalls::is_pure(expression)
                {
                    let left = &arguments[0];
                    let right = &arguments[1];
                    return (Self::is_droppable(left, statics)
                        && Self::is_droppable(right, statics))
                        || (matches!(left.kind, SemanticExpressionKind::Constant { .. })
                            && Self::is_droppable(right, statics))
                        || (matches!(right.kind, SemanticExpressionKind::Constant { .. })
                            && Self::is_droppable(left, statics));
                }
                if matches!(
                    display_name.as_ref(),
                    "get_Length" | "get_Count" | "Length" | "Count"
                ) && arguments.is_empty()
                    && let Some(receiver) = receiver
                    && Self::is_known_length_or_count_owner(
                        method.as_ref().map(|method| &method.declaring_type),
                    )
                {
                    return Self::is_copy_or_length_receiver(receiver);
                }
                // KeyValuePair 的 Key / Value 就是读字段；jump table 的下标（int n = (int)item.Key - 1）在 switch 收回 item.Key 之后没人读。
                if matches!(display_name.as_ref(), "get_Key" | "get_Value")
                    && let Some(pair) = receiver
                    && matches!(
                        &pair.ty,
                        TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "KeyValuePair`2"
                    )
                {
                    return Self::is_copy_or_length_receiver(pair);
                }
                // 光分配没构造（尾巴合并时 `new T(…)` 落在了汇合点上，各臂只剩 object_new）：没人读就什么也没发生。
                if display_name.as_ref() == UNINITIALIZED_NAME && receiver.is_none() {
                    return true;
                }
                false
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                // 数学值类型的构造只从实参算出一颗新值。
                (KnownPureCalls::is_pure_new_object(expression)
                    && arguments
                        .iter()
                        .all(|item| Self::is_droppable_operand(item, statics)))
                    || Self::is_unread_tls_host_allocation(expression, statics)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                Self::is_droppable_intrinsic(name)
                    && (arguments.is_empty()
                        || arguments
                            .iter()
                            .all(|item| Self::is_droppable_operand(item, statics)))
            }
            _ => false,
        }
    }

    fn is_droppable_operand(
        expression: &SemanticExpression,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    ) -> bool {
        Self::is_droppable(expression, statics)
            || matches!(expression.kind, SemanticExpressionKind::Constant { .. })
    }

    /// `get_thread_static_data` 被收成 `new T()` 之后，字段折叠把
    /// TLS 读改成静态字段，这句分配再也没人读。只删「类型上真有 ThreadStatic」
    /// 的未读构造——`new GameObject()` 这类有副作用的用户分配不在此列。
    /// 实参必须是可删残留（立即数 / MethodInfo / 局部），否则可能是真的
    /// `new T(userArg)`。
    fn is_unread_tls_host_allocation(
        created: &SemanticExpression,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    ) -> bool {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &created.kind
        else {
            return false;
        };
        statics.is_some_and(|statics| statics.has_thread_static_fields(object_type, None))
            && arguments
                .iter()
                .all(|item| Self::is_droppable_operand(item, statics))
    }

    /// 字段折叠之后，`get_thread_static_data` 有时剩一句空的
    /// `call.unknown()`。只在当前类型确有 ThreadStatic 时删——
    /// 别的空 helper 可能是没认出的真实调用。
    fn is_tls_helper_residue(
        expression: &SemanticExpression,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        host: &TypeKey,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        matches!(
            name.as_ref(),
            "call.unknown" | "object_new" | "call.indirect"
        ) && (arguments.is_empty()
            || arguments
                .iter()
                .all(|item| Self::is_droppable_operand(item, statics)))
            && statics.is_some_and(|statics| statics.has_thread_static_fields(host, None))
    }

    fn is_pure_math_call(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            receiver,
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return false;
        };
        if receiver.is_some() {
            return false;
        }

        if KnownPureCalls::cannot_throw(call) {
            return true;
        }

        let name: &str = match method {
            Some(method) => &method.name,
            None => &display_name,
        };
        if !matches!(
            name,
            "Clamp01"
                | "Clamp"
                | "Min"
                | "Max"
                | "Abs"
                | "Sign"
                | "Repeat"
                | "Floor"
                | "Ceil"
                | "Round"
        ) {
            return false;
        }

        // Math.Abs(int.MinValue / long.MinValue) 会抛 OverflowException，仅浮点 Abs 绝不抛。
        if name == "Abs" && !matches!(call.ty, TypeConstraint::Float { .. }) {
            return false;
        }

        let Some(method) = method else {
            return true;
        };
        let ty = &method.declaring_type;
        (ty.name.as_ref() == "Mathf" && ty.namespace.as_ref() == "UnityEngine")
            || (matches!(ty.name.as_ref(), "Math" | "MathF") && ty.namespace.as_ref() == "System")
    }

    fn is_pure_operator(operator: &str) -> bool {
        matches!(
            operator,
            "+" | "-"
                | "*"
                | "&"
                | "|"
                | "^"
                | "<<"
                | ">>"
                | "=="
                | "!="
                | "<"
                | ">"
                | "<="
                | ">="
                | "*f"
                | "/f"
                | "+f"
                | "-f"
                | "compare"
                | "compare.f"
                | "ssa.floatcompare"
                | "arm64.cmp"
                | "arm64.fcmp"
                | "arm64.nzcv.compare"
                | "arm64.nzcv.subtract"
        )
    }

    fn is_adrp_page(constant: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return false;
        };
        SemanticConstants::try_int64_value(value)
            .is_some_and(|bits| bits >= 0x1000 && (bits & 0xFFF) == 0)
    }

    fn is_copy_or_length_receiver(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(inner),
                ..
            } => Self::is_copy_or_length_receiver(inner),
            _ => false,
        }
    }

    fn is_length_name(name: &str) -> bool {
        matches!(name, "Length" | "Count" | "_size")
    }

    fn is_known_length_or_count_owner(owner: Option<&TypeKey>) -> bool {
        let Some(owner) = owner else {
            return true;
        };
        let ns = owner.namespace.as_ref();
        let name = owner.name.as_ref();
        if ns == "System" {
            return matches!(
                name,
                "Array"
                    | "String"
                    | "Span`1"
                    | "ReadOnlySpan`1"
                    | "Memory`1"
                    | "ReadOnlyMemory`1"
                    | "ArraySegment`1"
            );
        }

        if matches!(
            ns,
            "System.Collections"
                | "System.Collections.Generic"
                | "System.Collections.ObjectModel"
                | "System.Collections.Concurrent"
                | "System.Collections.Immutable"
        ) {
            return matches!(
                name,
                "List`1"
                    | "Dictionary`2"
                    | "HashSet`1"
                    | "Queue`1"
                    | "Stack`1"
                    | "LinkedList`1"
                    | "SortedList`2"
                    | "SortedDictionary`2"
                    | "SortedSet`1"
                    | "ICollection"
                    | "IList"
                    | "IDictionary"
                    | "ArrayList"
                    | "Hashtable"
                    | "BitArray"
                    | "ICollection`1"
                    | "IReadOnlyCollection`1"
                    | "IList`1"
                    | "IReadOnlyList`1"
                    | "IDictionary`2"
                    | "IReadOnlyDictionary`2"
                    | "ISet`1"
                    | "Collection`1"
                    | "ReadOnlyCollection`1"
                    | "KeyCollection"
                    | "ValueCollection"
                    | "ConcurrentDictionary`2"
                    | "ConcurrentQueue`1"
                    | "ConcurrentBag`1"
                    | "ConcurrentStack`1"
                    | "ImmutableArray`1"
                    | "ImmutableList`1"
                    | "ImmutableDictionary`2"
                    | "ImmutableHashSet`1"
            );
        }

        if ns == "System.Text" && name == "StringBuilder" {
            return true;
        }

        if ns == "Unity.Collections"
            && matches!(
                name,
                "NativeArray`1" | "NativeList`1" | "NativeSlice`1" | "NativeHashMap`2"
            )
        {
            return true;
        }

        false
    }

    fn is_droppable_intrinsic(name: &str) -> bool {
        matches!(
            name,
            "op_Implicit" | "op_Explicit" | "abi.return_cast"
                | "Default" | "Uninitialized"
                | "truncate" | "zero_extend" | "sign_extend"
                | "int_convert" | "uint_convert" | "float_convert" | "cast"
                | "ssa.select" | "cselect"
                | "load.unknown" | "load.compound" | "load.compound_part"
                | "insert.compound_part" | "arm64.lane_splat"
                | "arm64.fcmgt" | "arm64.fcmge" | "arm64.fcmlt" | "arm64.fcmle" | "arm64.fcmeq"
                | "arm64.cmgt" | "arm64.cmge" | "arm64.cmlt" | "arm64.cmle" | "arm64.cmeq"
                | "arm64.cmhi" | "arm64.cmhs" | "arm64.cmtst"
                | "arm64.xtn" | "arm64.xtn2" | "arm64.shl" | "arm64.uminv" | "arm64.umaxv"
                | "runtime.methodinfo"
                | "il2cpp.virtual" | "il2cpp.interface"
                // 数组元素写收成 arr[i].f 之后，剩下的
                // `addr = ptr.add(cursor, arr); field = ptr.add(addr, 32)`
                // 没人读。和 Binary + 一样没有副作用；不删的话发射层会把
                // 托管数组加进整数收成 ToPointer。2020–6000 的 AAPCS64
                // 都是这套数据指针算术，不绑类型名或脚本。
                | "ptr.add" | "ptr.subtract" | "arm64.add" | "arm64.sub"
                | "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
        ) || name == CAUGHT_WRAPPER_NAME
            || name == CAUGHT_EXCEPTION_NAME
            || name.starts_with(INTERNAL_CALL_PREFIX)
            || Self::is_metadata_usage(name)
    }
}
