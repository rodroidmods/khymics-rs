//! Port of `Khymics.Decompiler/Structuring/StructuredProjectedValueCopyPass.cs`
//! (914 lines): 把「先 default(T)、再按字段从同一颗值类型抄进来、最后整颗拿去用」
//! 收成对那颗来源的使用（il2cpp 按值传结构体的 ABI 残形）。
//!
//! C# `Dictionary<int, Projection> along` 在 Rust 侧用 `IndexMap` 承载（插入序
//! 与 C# 字典一致）；表达式一律以 `Arc<SemanticExpression>` 为边界、内部助手收
//! `&SemanticExpression` 并返回 owned 值，写回 `Arc<[SemanticExpression]>`
//! 元素表时用 `Arc::new(x.clone())` 展开——与兄弟文件口径一致。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, CallDispatch, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;

/// owned 值（`&Arc<SemanticExpression>` → `SemanticExpression`）。
fn owned(expression: &Arc<SemanticExpression>) -> SemanticExpression {
    (**expression).clone()
}

fn arc_of(expression: &SemanticExpression) -> Arc<SemanticExpression> {
    Arc::new(expression.clone())
}

fn walk_arc(expression: &Arc<SemanticExpression>) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all(Some(expression))
}

fn walk_expr(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
}

fn walk_statement(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all_statement(statement)
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// 以模板表达式的 ty/evidence 重建同形状节点并包 Arc。
fn rebuild(template: &SemanticExpression, kind: SemanticExpressionKind) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind,
        ty: template.ty.clone(),
        evidence: template.evidence.clone(),
    })
}

/// 裸块的语句表（非块为单元素表），供 C# `Block` 形参位置使用。
fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

/// C# `Projection(Source, Impure)` 记录。
#[derive(Clone, Default)]
struct Projection {
    source: Option<SemanticExpression>,
    impure: bool,
}

/// C# `StructuredProjectedValueCopyPass : IStructuredResugaringPass`。
pub struct StructuredProjectedValueCopyPass;

impl Default for StructuredProjectedValueCopyPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredProjectedValueCopyPass {
    pub fn new() -> Self {
        Self
    }
}

impl super::structuring_options::IStructuredResugaringPass for StructuredProjectedValueCopyPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &super::structuring_options::StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut absorbed: HashSet<i32> = HashSet::new();
        let rewritten = rewrite_block(&body, &mut IndexMap::new(), &mut absorbed);
        Box::new(sweep_dead_copies(rewritten, &absorbed))
    }
}

/// C# `RewriteBlock`。
fn rewrite_block(
    block: &StructuredStatement,
    along: &mut IndexMap<i32, Projection>,
    absorbed: &mut HashSet<i32>,
) -> StructuredStatement {
    let statements: Vec<StructuredStatement> = block_items(block)
        .iter()
        .map(|statement| rewrite_nested(statement, along, absorbed))
        .collect();
    StructuredStatementFactory::block(statements)
}

/// C# `RewriteNested`。
fn rewrite_nested(
    statement: &StructuredStatement,
    along: &mut IndexMap<i32, Projection>,
    absorbed: &mut HashSet<i32>,
) -> StructuredStatement {
    if matches!(statement, StructuredStatement::Label { .. }) {
        along.clear();
        return statement.clone();
    }

    if matches!(
        statement,
        StructuredStatement::Semantic { .. } | StructuredStatement::Block { .. }
    ) {
        return rewrite_flat(statement, along, absorbed);
    }

    // 循环的下一圈、catch / finally（体里任何一处都可能抛出）、分派器（状态之间来回跳）看到的是改过的值。
    // 循环外只清了零、还没抄过字段的投影照留（DifficultyManager 的 scratch 都在方法头 default，体里每圈先抄再用）：
    // 体里要先从这一圈的来源抄过才代换，与循环外的 default; 抄; 用 是同一回事。
    let mut inside = along.clone();
    if matches!(
        statement,
        StructuredStatement::While { .. }
            | StructuredStatement::DoWhile { .. }
            | StructuredStatement::For { .. }
            | StructuredStatement::Try { .. }
    ) {
        let cleared: Vec<(i32, Projection)> =
            if matches!(statement, StructuredStatement::Try { .. }) {
                Vec::new()
            } else {
                inside
                    .iter()
                    .filter(|(_, projection)| projection.source.is_none())
                    .map(|(id, projection)| (*id, projection.clone()))
                    .collect()
            };
        invalidate_by(statement, &mut inside);
        for (id, projection) in cleared {
            inside.insert(id, projection);
        }
    }

    let rewritten = rewrite_flat(statement, &mut inside, absorbed);
    // 出来之后同理：只清过零的投影照留（Car 的两次 FromToRotation 各在一个 if 里抄同一个方法头 default 的 scratch）。
    let fresh: Vec<(i32, Projection)> = along
        .iter()
        .filter(|(_, projection)| projection.source.is_none())
        .map(|(id, projection)| (*id, projection.clone()))
        .collect();
    invalidate_by(statement, along);
    for (id, projection) in fresh {
        along.insert(id, projection);
    }

    rewritten
}

/// C# `RewriteFlat`。
fn rewrite_flat(
    statement: &StructuredStatement,
    along: &mut IndexMap<i32, Projection>,
    absorbed: &mut HashSet<i32>,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Semantic {
            statement,
            evidence,
        } => StructuredStatement::Semantic {
            statement: rewrite_semantic(statement, along, absorbed),
            evidence: evidence.clone(),
        },
        StructuredStatement::Block { .. } => rewrite_block(statement, along, absorbed),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: rewrite_value(condition, along, absorbed),
            then: Box::new(rewrite_block(then, &mut along.clone(), absorbed)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(rewrite_block(otherwise, &mut along.clone(), absorbed))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: rewrite_value(condition, along, absorbed),
            body: Box::new(rewrite_block(body, &mut along.clone(), absorbed)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(rewrite_block(body, &mut along.clone(), absorbed)),
            condition: rewrite_value(condition, along, absorbed),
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
            initializer: rewrite_semantic(initializer, along, absorbed),
            condition: rewrite_value(condition, along, absorbed),
            iterator: rewrite_semantic(iterator, along, absorbed),
            body: Box::new(rewrite_block(body, &mut along.clone(), absorbed)),
            evidence: evidence.clone(),
            extra_initializers: extra_initializers.clone(),
            extra_iterators: extra_iterators.clone(),
        },
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            let new_cases: Vec<StructuredStatement> = cases
                .iter()
                .map(|item| match item {
                    StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } => StructuredStatement::SwitchCase {
                        matches: Arc::from(
                            matches
                                .iter()
                                .map(|m| owned(&rewrite_value(&arc_of(m), along, absorbed)))
                                .collect::<Vec<SemanticExpression>>(),
                        ),
                        body: Box::new(rewrite_block(body, &mut along.clone(), absorbed)),
                        evidence: case_evidence.clone(),
                        includes_default: *includes_default,
                    },
                    other => rewrite_flat(other, along, absorbed),
                })
                .collect();
            StructuredStatement::Switch {
                selector: rewrite_value(selector, along, absorbed),
                cases: Arc::from(new_cases),
                default: Box::new(rewrite_block(default, &mut along.clone(), absorbed)),
                evidence: evidence.clone(),
            }
        }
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
            body: Box::new(rewrite_block(body, &mut along.clone(), absorbed)),
            handler: Box::new(rewrite_block(handler, &mut along.clone(), absorbed)),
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

/// C# `RewriteSemantic`。
fn rewrite_semantic(
    statement: &SemanticStatement,
    along: &mut IndexMap<i32, Projection>,
    absorbed: &mut HashSet<i32>,
) -> SemanticStatement {
    observe(statement, along);
    let evidence = statement.evidence.clone();
    let kind = match &statement.kind {
        SemanticStatementKind::Assign { target, value } => SemanticStatementKind::Assign {
            target: target.clone(),
            value: rewrite_value(value, along, absorbed),
        },
        SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
            value: rewrite_value(value, along, absorbed),
        },
        SemanticStatementKind::Return { value } => SemanticStatementKind::Return {
            value: value
                .as_ref()
                .map(|returned| rewrite_value(returned, along, absorbed)),
        },
        SemanticStatementKind::Throw {
            value,
            runtime_raised,
            is_rethrow,
        } => SemanticStatementKind::Throw {
            value: rewrite_value(value, along, absorbed),
            runtime_raised: *runtime_raised,
            is_rethrow: *is_rethrow,
        },
        // 写入基址是这次写的目的地，不是读：t 被收成 x 之后，写进 t 的 store 不能变成写进 x。
        SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } => {
            // C# RewriteSemantic 直接用 Arguments.Length - 1（不是 StoreBase 助手）。
            let base = arguments.len() as i32 - 1;
            let new_arguments: Vec<SemanticExpression> = arguments
                .iter()
                .enumerate()
                .map(|(index, item)| {
                    if base >= 0 && index == base as usize {
                        item.clone()
                    } else {
                        owned(&rewrite_value(&arc_of(item), along, absorbed))
                    }
                })
                .collect();
            SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: Arc::from(new_arguments),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            }
        }
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => SemanticStatementKind::ConditionalBranch {
            condition: rewrite_value(condition, along, absorbed),
            true_block: *true_block,
            false_block: *false_block,
        },
        _ => return statement.clone(),
    };
    SemanticStatement { kind, evidence }
}

/// C# `Observe`。
fn observe(statement: &SemanticStatement, along: &mut IndexMap<i32, Projection>) {
    invalidate(statement, along, false);
    let (target, value) = match &statement.kind {
        SemanticStatementKind::Assign { target, value } => (target, value),
        _ => {
            if has_call(statement) {
                drop_impure(along);
            }
            return;
        }
    };

    if let Some(local) = local_id_of(target) {
        if is_default(value) {
            along.insert(local, Projection::default());
            return;
        }

        if has_call(statement) {
            drop_impure(along);
        }

        along.shift_remove(&local);
        return;
    }

    let projected = try_projected_copy(target, value).filter(|(scratch, source)| {
        !(matches!(&source.kind, SemanticExpressionKind::Local { id, .. } if *id == *scratch)
            || !is_copyable_source(source))
    });
    let Some((scratch, source)) = projected else {
        if let Some(invalidated) = scratch_of(target) {
            along.shift_remove(&invalidated);
        }
        return;
    };

    let Some(projection) = along.get(&scratch).cloned() else {
        return;
    };

    if projection.source.is_none() {
        let impure = !is_pure(&source);
        along.insert(
            scratch,
            Projection {
                source: Some(source),
                impure,
            },
        );
        return;
    }

    if !same_source(projection.source.as_ref(), Some(&source)) {
        along.shift_remove(&scratch);
    }
}

/// C# `TryProjectedCopy`：
/// <c>t.f = x.f</c>，或沿同一串字段更深的 <c>t.a.b = x.a.b</c>。
fn try_projected_copy(
    target: &SemanticExpression,
    value: &SemanticExpression,
) -> Option<(i32, SemanticExpression)> {
    let mut target = target.clone();
    let mut value = value.clone();
    loop {
        let (written_key, inner) = match &target.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } => (key.clone(), receiver.clone()),
            _ => return None,
        };
        let (copied_key, from) = match &value.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } => (key.clone(), receiver.clone()),
            _ => return None,
        };
        if !same_projected_field(&written_key, &copied_key) {
            return None;
        }
        if let Some(id) = local_id_of(&inner) {
            return Some((id, owned(&from)));
        }
        target = owned(&inner);
        value = owned(&from);
    }
}

/// C# `ScratchOf`：字段链（<c>t.f</c>、<c>t.a.b</c>）写进的那个局部。
fn scratch_of(target: &SemanticExpression) -> Option<i32> {
    let mut current = target.clone();
    loop {
        let receiver = match &current.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } => receiver.clone(),
            _ => return None,
        };
        if let Some(id) = local_id_of(&receiver) {
            return Some(id);
        }
        current = owned(&receiver);
    }
}

/// C# `RewriteValue`。
fn rewrite_value(
    expression: &Arc<SemanticExpression>,
    along: &IndexMap<i32, Projection>,
    absorbed: &mut HashSet<i32>,
) -> Arc<SemanticExpression> {
    if let Some(local) = local_id_of(expression)
        && let Some(projection) = along.get(&local)
        && let Some(source) = &projection.source
    {
        absorbed.insert(local);
        return arc_of(source);
    }

    match &expression.kind {
        SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } => rebuild(
            expression,
            SemanticExpressionKind::Field {
                key: key.clone(),
                receiver: rewrite_field_receiver(receiver.as_deref(), along, absorbed),
                is_static: *is_static,
            },
        ),
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            method,
            display_name,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
        } => rebuild(
            expression,
            SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver
                    .as_ref()
                    .map(|receiver| rewrite_value(receiver, along, absorbed)),
                arguments: Arc::from(
                    arguments
                        .iter()
                        .map(|item| owned(&rewrite_value(&arc_of(item), along, absorbed)))
                        .collect::<Vec<SemanticExpression>>(),
                ),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
        ),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => rebuild(
            expression,
            SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: rewrite_value(left, along, absorbed),
                right: rewrite_value(right, along, absorbed),
            },
        ),
        SemanticExpressionKind::Unary { operator, operand } => rebuild(
            expression,
            SemanticExpressionKind::Unary {
                operator: operator.clone(),
                operand: rewrite_value(operand, along, absorbed),
            },
        ),
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } => rebuild(
            expression,
            SemanticExpressionKind::ArrayElement {
                array: rewrite_value(array, along, absorbed),
                index: rewrite_value(index, along, absorbed),
                second: second
                    .as_ref()
                    .map(|second| rewrite_value(second, along, absorbed)),
                extra_indices: extra_indices.clone(),
            },
        ),
        SemanticExpressionKind::RuntimeIntrinsic { operation: _,
            name,
            arguments,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
        } => rebuild(
            expression,
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments: Arc::from(
                    arguments
                        .iter()
                        .map(|item| owned(&rewrite_value(&arc_of(item), along, absorbed)))
                        .collect::<Vec<SemanticExpression>>(),
                ),
                access: access.clone(),
                is_slot_address: *is_slot_address,
                access_width: *access_width,
                structure_return: structure_return.clone(),
                calls_resolved_method: *calls_resolved_method,
                float_registers: float_registers.clone(),
                argument_registers: argument_registers.clone(),
                usage_method: usage_method.clone(),
                usage_field: usage_field.clone(),
            },
        ),
        SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } => rebuild(
            expression,
            SemanticExpressionKind::NewObject {
                object_type: object_type.clone(),
                arguments: Arc::from(
                    arguments
                        .iter()
                        .map(|item| owned(&rewrite_value(&arc_of(item), along, absorbed)))
                        .collect::<Vec<SemanticExpression>>(),
                ),
                parameter_types: parameter_types.clone(),
                members: members.clone(),
                collection_items: collection_items.clone(),
            },
        ),
        SemanticExpressionKind::NewArray {
            element_type,
            length,
            extra_lengths,
            elements,
            raw_byte_elements,
        } => rebuild(
            expression,
            SemanticExpressionKind::NewArray {
                element_type: element_type.clone(),
                length: rewrite_value(length, along, absorbed),
                extra_lengths: extra_lengths
                    .iter()
                    .map(|item| owned(&rewrite_value(&arc_of(item), along, absorbed)))
                    .collect(),
                elements: elements
                    .iter()
                    .map(|item| owned(&rewrite_value(&arc_of(item), along, absorbed)))
                    .collect(),
                raw_byte_elements: raw_byte_elements.clone(),
            },
        ),
        _ => expression.clone(),
    }
}

/// C# `RewriteFieldReceiver`。
fn rewrite_field_receiver(
    receiver: Option<&SemanticExpression>,
    along: &IndexMap<i32, Projection>,
    absorbed: &mut HashSet<i32>,
) -> Option<Arc<SemanticExpression>> {
    let receiver = receiver?;
    // 字段读仍挂在抄写局部上：t.g 在只抄了 t.f 时不能变成 x.g。
    if let Some(projected) = local_id_of(receiver)
        && let Some(bound) = along.get(&projected)
        && bound.source.is_some()
    {
        return Some(arc_of(receiver));
    }
    Some(rewrite_value(&arc_of(receiver), along, absorbed))
}

/// C# `SweepDeadCopies`。
fn sweep_dead_copies(body: StructuredStatement, absorbed: &HashSet<i32>) -> StructuredStatement {
    if absorbed.is_empty() {
        return body;
    }

    let mut reads: HashSet<i32> = HashSet::new();
    collect_value_reads(&body, &mut reads);
    let dead: HashSet<i32> = absorbed
        .iter()
        .copied()
        .filter(|id| !reads.contains(id))
        .collect();
    if dead.is_empty() {
        body
    } else {
        sweep_block(&body, &dead)
    }
}

/// C# `Sweep(Block, dead)`。
fn sweep_block(block: &StructuredStatement, dead: &HashSet<i32>) -> StructuredStatement {
    let kept: Vec<StructuredStatement> = block_items(block)
        .iter()
        .filter_map(|statement| sweep(statement, dead))
        .collect();
    StructuredStatementFactory::block(kept)
}

/// 嵌套块位置的 Sweep 结果（C# `Sweep(Then)` 等返回块本身）。
fn sweep_as_block(statement: &StructuredStatement, dead: &HashSet<i32>) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => sweep_block(statement, dead),
        _ => sweep(statement, dead).unwrap_or_else(|| statement.clone()),
    }
}

/// C# `Sweep(Statement, dead)`。
fn sweep(statement: &StructuredStatement, dead: &HashSet<i32>) -> Option<StructuredStatement> {
    match statement {
        StructuredStatement::Semantic {
            statement: semantic,
            ..
        } => {
            if let SemanticStatementKind::Assign { target, value } = &semantic.kind {
                if let Some(local) = local_id_of(target)
                    && dead.contains(&local)
                    && is_default(value)
                {
                    return None;
                }
                if matches!(target.kind, SemanticExpressionKind::Field { .. })
                    && let Some(scratch) = scratch_of(target)
                    && dead.contains(&scratch)
                    && is_pure_copy(value)
                {
                    return None;
                }
            }
            if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &semantic.kind
                && let Some(copied) = is_copy_into_scratch(arguments)
                && dead.contains(&copied)
            {
                return None;
            }
            Some(statement.clone())
        }
        StructuredStatement::Block { .. } => Some(sweep_block(statement, dead)),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => Some(StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(sweep_as_block(then, dead)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(sweep_as_block(otherwise, dead))),
            evidence: evidence.clone(),
        }),
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => Some(StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(sweep_as_block(body, dead)),
            evidence: evidence.clone(),
        }),
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => Some(StructuredStatement::DoWhile {
            body: Box::new(sweep_as_block(body, dead)),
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
            body: Box::new(sweep_as_block(body, dead)),
            evidence: evidence.clone(),
            extra_initializers: extra_initializers.clone(),
            extra_iterators: extra_iterators.clone(),
        }),
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            let new_cases: Vec<StructuredStatement> = cases
                .iter()
                .map(|item| match item {
                    StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } => StructuredStatement::SwitchCase {
                        matches: matches.clone(),
                        body: Box::new(sweep_as_block(body, dead)),
                        evidence: case_evidence.clone(),
                        includes_default: *includes_default,
                    },
                    other => sweep_as_block(other, dead),
                })
                .collect();
            Some(StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(new_cases),
                default: Box::new(sweep_as_block(default, dead)),
                evidence: evidence.clone(),
            })
        }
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
            body: Box::new(sweep_as_block(body, dead)),
            handler: Box::new(sweep_as_block(handler, dead)),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: catches.clone(),
            finally: finally.clone(),
            is_fault: *is_fault,
        }),
        _ => Some(statement.clone()),
    }
}

/// C# `CollectValueReads(StructuredStatement, reads)`。
fn collect_value_reads(statement: &StructuredStatement, reads: &mut HashSet<i32>) {
    match statement {
        StructuredStatement::Semantic {
            statement: semantic,
            ..
        } => {
            match &semantic.kind {
                SemanticStatementKind::Assign { target, value } => {
                    collect_value_reads_expr(value, reads);
                    collect_assign_target_reads(target, reads);
                }
                SemanticStatementKind::StoreIntrinsic { arguments, .. }
                    if is_copy_into_scratch(arguments).is_some() =>
                {
                    // 写进 scratch 的纯拷贝不算读 scratch。
                    let base = store_base(arguments.len());
                    for (index, argument) in arguments.iter().enumerate() {
                        if base < 0 || index != base as usize {
                            collect_value_reads_expr(argument, reads);
                        }
                    }
                }
                _ => {
                    for node in walk_statement(semantic) {
                        collect_local(&node, reads);
                    }
                }
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                collect_value_reads(child, reads);
            }
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            collect_value_reads_expr(condition, reads);
            collect_value_reads(then, reads);
            if let Some(otherwise) = otherwise {
                collect_value_reads(otherwise, reads);
            }
        }
        StructuredStatement::While {
            condition, body, ..
        } => {
            collect_value_reads_expr(condition, reads);
            collect_value_reads(body, reads);
        }
        StructuredStatement::DoWhile {
            body, condition, ..
        } => {
            collect_value_reads_expr(condition, reads);
            collect_value_reads(body, reads);
        }
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            ..
        } => {
            if let SemanticStatementKind::Assign { target, value } = &initializer.kind {
                collect_value_reads_expr(value, reads);
                collect_assign_target_reads(target, reads);
            }
            collect_value_reads_expr(condition, reads);
            if let SemanticStatementKind::Assign { target, value } = &iterator.kind {
                collect_value_reads_expr(value, reads);
                collect_assign_target_reads(target, reads);
            }
            collect_value_reads(body, reads);
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            collect_value_reads_expr(selector, reads);
            for item in cases.iter() {
                if let StructuredStatement::SwitchCase { matches, body, .. } = item {
                    for m in matches.iter() {
                        collect_value_reads_expr(m, reads);
                    }
                    collect_value_reads(body, reads);
                }
            }
            collect_value_reads(default, reads);
        }
        StructuredStatement::Try { body, handler, .. } => {
            collect_value_reads(body, reads);
            collect_value_reads(handler, reads);
        }
        _ => {}
    }
}

/// C# `CollectValueReads(SemanticExpression, reads)`。
fn collect_value_reads_expr(expression: &SemanticExpression, reads: &mut HashSet<i32>) {
    for node in walk_expr(expression) {
        collect_local(&node, reads);
    }
}

/// C# `CollectAssignTargetReads`。
fn collect_assign_target_reads(target: &SemanticExpression, reads: &mut HashSet<i32>) {
    if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
        return;
    }
    // 写进局部（或它深层的字段）不是读它。
    if scratch_of(target).is_some() {
        return;
    }
    collect_value_reads_expr(target, reads);
}

/// C# `CollectLocal`。
fn collect_local(expression: &SemanticExpression, reads: &mut HashSet<i32>) {
    if let Some(id) = local_id_of(expression) {
        reads.insert(id);
    }
}

/// C# `Invalidate`：这句让哪些投影不再成立。
fn invalidate(statement: &SemanticStatement, along: &mut IndexMap<i32, Projection>, strict: bool) {
    if along.is_empty() {
        return;
    }

    let mut written: HashSet<i32> = HashSet::new();
    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
        && let Some(assigned) = stack_root(target)
    {
        written.insert(assigned);
    }

    if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
        let base = store_base(arguments.len());
        if is_copy_into_scratch(arguments).is_none()
            && !arguments.is_empty()
            && base >= 0
            && into_stack(&arguments[base as usize])
            && let Some(stored) = stack_root(&arguments[base as usize])
        {
            written.insert(stored);
            along.shift_remove(&stored);
        }
    }

    for node in walk_statement(statement) {
        let SemanticExpressionKind::Call {
            parameter_types,
            arguments,
            ..
        } = &node.kind
        else {
            continue;
        };
        if parameter_types.is_empty() {
            continue;
        }
        for index in 0..arguments.len().min(parameter_types.len()) {
            if matches!(
                &parameter_types[index],
                TypeConstraint::ManagedByRef {
                    direction,
                    ..
                } if *direction != ByRefDirection::In
            ) && let Some(passed) = stack_root(&arguments[index])
            {
                written.insert(passed);
                along.shift_remove(&passed);
            }
        }
    }

    let effects = has_call(statement) || writes_heap(statement);
    let mentioned: Option<HashSet<i32>> = if strict {
        None
    } else {
        Some(
            walk_statement(statement)
                .iter()
                .filter_map(|node| local_id_of(node))
                .collect(),
        )
    };
    let snapshot: Vec<(i32, Projection)> = along.iter().map(|(id, p)| (*id, p.clone())).collect();
    for (id, projection) in snapshot {
        let Some(source) = &projection.source else {
            continue;
        };
        if walk_expr(source)
            .iter()
            .filter_map(|node| local_id_of(node))
            .any(|local| written.contains(&local))
            || (effects
                && reads_heap(source)
                && mentioned.as_ref().is_none_or(|set| !set.contains(&id)))
        {
            along.shift_remove(&id);
        }
    }
}

/// C# `InvalidateBy`：嵌套语句里每一句（含条件、for 的初始化与步进）的效果。
fn invalidate_by(nested: &StructuredStatement, along: &mut IndexMap<i32, Projection>) {
    if matches!(nested, StructuredStatement::Label { .. }) {
        along.clear();
        return;
    }

    for statement in inner(nested) {
        if along.is_empty() {
            return;
        }
        invalidate(&statement, along, true);
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let Some(root) = stack_root(target)
        {
            along.shift_remove(&root);
        }
    }
}

/// C# `Inner`。
fn inner(statement: &StructuredStatement) -> Vec<SemanticStatement> {
    match statement {
        StructuredStatement::Semantic { statement, .. } => vec![statement.clone()],
        StructuredStatement::Block { statements, .. } => {
            statements.iter().flat_map(inner).collect()
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            let mut out = vec![probe(condition)];
            out.extend(inner(then));
            if let Some(otherwise) = otherwise {
                out.extend(inner(otherwise));
            }
            out
        }
        StructuredStatement::While {
            condition, body, ..
        } => {
            let mut out = vec![probe(condition)];
            out.extend(inner(body));
            out
        }
        StructuredStatement::DoWhile {
            body, condition, ..
        } => {
            let mut out = inner(body);
            out.push(probe(condition));
            out
        }
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            ..
        } => {
            let mut out = vec![initializer.clone(), probe(condition)];
            out.extend(inner(body));
            out.push(iterator.clone());
            out
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            let mut out = vec![probe(selector)];
            for item in cases.iter() {
                if let StructuredStatement::SwitchCase { matches, body, .. } = item {
                    for m in matches.iter() {
                        out.push(probe_arc(m));
                    }
                    out.extend(inner(body));
                }
            }
            out.extend(inner(default));
            out
        }
        StructuredStatement::Try { body, handler, .. } => {
            let mut out = inner(body);
            out.extend(inner(handler));
            out
        }
        // foreach 每圈调 MoveNext / Current，using 末尾调 Dispose：都按一次调用算，再加上体里的效果。
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            evidence,
            ..
        } => {
            let mut out = Vec::new();
            match item {
                Some(item) => out.push(assign_stmt(item.clone(), opaque(evidence), evidence)),
                None => out.push(probe(collection)),
            }
            out.push(probe_arc(&opaque(evidence)));
            out.extend(inner(body));
            out
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            ..
        } => {
            let mut out = vec![assign_stmt(resource.clone(), initializer.clone(), evidence)];
            out.extend(inner(body));
            out.push(probe_arc(&opaque(evidence)));
            out
        }
        _ => Vec::new(),
    }
}

fn assign_stmt(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign { target, value },
        evidence: evidence.clone(),
    }
}

/// C# `Opaque(evidence)`。
fn opaque(evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: None,
            display_name: Arc::from("<opaque>"),
            receiver: None,
            arguments: Arc::from(Vec::<SemanticExpression>::new()),
            dispatch: CallDispatch::Direct,
            parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
            structure_return: None,
            inlined_accessor: InlinedAccessorKind::None,
            inlined_field: None,
            hidden_method_info: None,
            runtime_method_stack_offset: None,
            generic_arguments_proven: false,
            instance_value_return: None,
            usage_instance: None,
            receiver_read: None,
            limited_argument: None,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
        },
        ty: TypeConstraint::Unknown {
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    })
}

/// C# `Probe`。
fn probe(value: &Arc<SemanticExpression>) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Expression {
            value: value.clone(),
        },
        evidence: value.evidence.clone(),
    }
}

fn probe_arc(value: &SemanticExpression) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Expression {
            value: arc_of(value),
        },
        evidence: value.evidence.clone(),
    }
}

/// C# `StackRoot`：写到的是哪个局部：局部本身，或它（值类型）身上的字段。
fn stack_root(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            ..
        } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => stack_root(receiver),
        _ => None,
    }
}

/// C# `IntoStack`。
fn into_stack(destination: &SemanticExpression) -> bool {
    matches!(destination.kind, SemanticExpressionKind::Local { .. })
        && matches!(destination.ty, TypeConstraint::ManagedValue { .. })
        || matches!(destination.kind, SemanticExpressionKind::Field { .. })
            && stack_root(destination).is_some()
}

/// C# `ReadsHeap`。
fn reads_heap(source: &SemanticExpression) -> bool {
    walk_expr(source).iter().any(|item| match &item.kind {
        SemanticExpressionKind::ArrayElement { .. } => true,
        SemanticExpressionKind::Field {
            is_static: true, ..
        } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => !matches!(receiver.ty, TypeConstraint::ManagedValue { .. }),
        _ => false,
    })
}

/// C# `WritesHeap`。
fn writes_heap(statement: &SemanticStatement) -> bool {
    match &statement.kind {
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
            let base = store_base(arguments.len());
            arguments.is_empty() || base < 0 || !into_stack(&arguments[base as usize])
        }
        SemanticStatementKind::Assign { target, .. } => {
            !matches!(target.kind, SemanticExpressionKind::Local { .. })
                && stack_root(target).is_none()
        }
        _ => false,
    }
}

/// C# `IsDefault`。
fn is_default(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized")
    )
}

/// C# `SameProjectedField`。
fn same_projected_field(
    left: &khymics_core::model::FieldKey,
    right: &khymics_core::model::FieldKey,
) -> bool {
    left.name == right.name && TypeKey::same_definition(&left.declaring_type, &right.declaring_type)
}

/// C# `SameSource`。
fn same_source(left: Option<&SemanticExpression>, right: Option<&SemanticExpression>) -> bool {
    match (left, right) {
        (None, None) => true,
        (None, _) | (_, None) => false,
        (Some(left), Some(right)) => match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    is_static: sa,
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    is_static: sb,
                },
            ) => {
                ka.name == kb.name
                    && TypeKey::same_definition(&ka.declaring_type, &kb.declaring_type)
                    && sa == sb
                    && same_source(ra.as_deref(), rb.as_deref())
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: aa,
                    index: ia,
                    second: sa,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: ab,
                    index: ib,
                    second: sb,
                    ..
                },
            ) => {
                same_source(Some(aa), Some(ab))
                    && same_source(Some(ia), Some(ib))
                    && same_source(sa.as_deref(), sb.as_deref())
            }
            (
                SemanticExpressionKind::Unary {
                    operator: oa,
                    operand: pa,
                },
                SemanticExpressionKind::Unary {
                    operator: ob,
                    operand: pb,
                },
            ) => oa == ob && same_source(Some(pa), Some(pb)),
            (
                SemanticExpressionKind::Constant { value: va, .. },
                SemanticExpressionKind::Constant { value: vb, .. },
            ) => va == vb,
            _ => false,
        },
    }
}

/// C# `IsCopyableSource`。
fn is_copyable_source(expression: &SemanticExpression) -> bool {
    if !matches!(
        expression.kind,
        SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. }
    ) {
        return false;
    }
    is_pure(expression) || is_array_with_evaluated_indices(expression)
}

/// C# `IsArrayWithEvaluatedIndices`。
fn is_array_with_evaluated_indices(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::ArrayElement {
        array,
        index,
        second,
        ..
    } = &expression.kind
    else {
        return false;
    };
    is_pure(array) && is_evaluated_index(index) && second.as_deref().is_none_or(is_evaluated_index)
}

/// C# `IsEvaluatedIndex`。
fn is_evaluated_index(expression: &SemanticExpression) -> bool {
    if is_pure(expression) || matches!(expression.kind, SemanticExpressionKind::Call { .. }) {
        return true;
    }
    match &expression.kind {
        SemanticExpressionKind::Unary { operand, .. } => is_evaluated_index(operand),
        SemanticExpressionKind::Binary { left, right, .. } => {
            is_evaluated_index(left) && is_evaluated_index(right)
        }
        _ => false,
    }
}

/// C# `DropImpure`。
fn drop_impure(along: &mut IndexMap<i32, Projection>) {
    let ids: Vec<i32> = along
        .iter()
        .filter(|(_, projection)| projection.impure)
        .map(|(id, _)| *id)
        .collect();
    for id in ids {
        along.shift_remove(&id);
    }
}

/// C# `HasCall`。
fn has_call(statement: &SemanticStatement) -> bool {
    walk_statement(statement).iter().any(|item| {
        matches!(
            item.kind,
            SemanticExpressionKind::NewObject { .. } | SemanticExpressionKind::NewArray { .. }
        ) || (matches!(item.kind, SemanticExpressionKind::Call { .. })
            && !is_conversion_operator(item))
    })
}

/// C# `StoreBase`：<c>(值…, 基址, 位移)</c> 是倒数第二个，<c>(值, 目标)</c> 是最后一个。
fn store_base(arguments_len: usize) -> i32 {
    if arguments_len >= 3 {
        arguments_len as i32 - 2
    } else {
        arguments_len as i32 - 1
    }
}

/// C# `IsCopyIntoScratch`：写进一个局部（scratch）、写入的值都是纯拷贝的 store。
fn is_copy_into_scratch(arguments: &[SemanticExpression]) -> Option<i32> {
    let basis = store_base(arguments.len());
    if basis < 1 {
        return None;
    }
    let basis = basis as usize;
    let local = match &arguments[basis].kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return None,
    };
    for argument in &arguments[..basis] {
        if !is_pure_copy(argument) {
            return None;
        }
    }
    Some(local)
}

/// C# `IsPureCopy`。
fn is_pure_copy(expression: &SemanticExpression) -> bool {
    if let SemanticExpressionKind::Unary { operand, .. } = &expression.kind {
        return is_pure_copy(operand);
    }
    if !matches!(
        expression.kind,
        SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. }
    ) {
        return false;
    }
    if is_pure(expression) {
        return true;
    }
    let root = match &expression.kind {
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => owned(receiver),
        _ => expression.clone(),
    };
    is_array_with_evaluated_indices(&root)
}

/// C# `IsPure`（本趟私有版）。
fn is_pure(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Field { receiver, .. } => {
            receiver.as_ref().is_none_or(|receiver| is_pure(receiver))
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            is_pure(array) && is_pure(index) && second.as_ref().is_none_or(|second| is_pure(second))
        }
        SemanticExpressionKind::Binary { left, right, .. } => is_pure(left) && is_pure(right),
        SemanticExpressionKind::Unary { operand, .. } => is_pure(operand),
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } if is_conversion_operator(expression) => {
            receiver.as_ref().is_none_or(|receiver| is_pure(receiver))
                && arguments.iter().all(is_pure)
        }
        _ => false,
    }
}

/// C# `IsConversionOperator`。
fn is_conversion_operator(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &expression.kind
    else {
        return false;
    };
    let name: &str = match method {
        Some(method) => &method.name,
        None => display_name,
    };
    let simple = match name.rfind('.') {
        Some(dot) => &name[dot + 1..],
        None => name,
    };
    matches!(
        simple,
        "op_Implicit" | "op_Explicit" | "op_CheckedExplicit" | "op_UncheckedExplicit"
    )
}

// `walk_arc` 在他处未用时避免死代码告警（与兄弟文件的 walk 助手同径）。
#[allow(dead_code)]
fn _walk_arc_marker(expression: &Arc<SemanticExpression>) -> Vec<Arc<SemanticExpression>> {
    walk_arc(expression)
}
