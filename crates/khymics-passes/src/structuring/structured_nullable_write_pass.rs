//! Port of `Khymics.Decompiler/Structuring/StructuredNullableWritePass.cs` (184 lines):
//! `Nullable<T>` 的 hasValue/value 两段写收成整颗写 `n = v` / `n = null` / `n = h ? v : null`。
//!
//! NOTE(port): C# 调 `Emit.CSharpTypeRenderer.IsNullable(owner)`，该面尚未落地；
//! 此处按 `register_value_local_typing.rs` 同口径本地镜像（`System.Nullable\`1`/`Nullable` 名判据）。

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// NOTE(port): `CSharpTypeRenderer.IsNullable` 本地镜像（口径同 `register_value_local_typing`）。
fn is_nullable(type_key: &TypeKey) -> bool {
    matches!(type_key.name.as_ref(), "Nullable`1" | "Nullable")
        || (type_key.namespace.as_ref() == "System"
            && matches!(type_key.name.as_ref(), "Nullable`1" | "Nullable"))
}

/// C# `StructuredNullableWritePass : IStructuredResugaringPass`。
pub struct StructuredNullableWritePass;

impl Default for StructuredNullableWritePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredNullableWritePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredNullableWritePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let has_candidate = StructuredExpressionWalk::all(&body).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Field { key, .. } if matches!(key.name.as_ref(), "hasValue" | "value") && is_nullable(&key.declaring_type))
        });
        if has_candidate {
            Box::new(block_pass(&body))
        } else {
            body
        }
    }
}

fn default_intrinsic(
    ty: &TypeConstraint,
    evidence: &khymics_core::evidence::EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from("Default"),
            arguments: Arc::from(Vec::new()),
            access: None,
            is_slot_address: false,
            access_width: 0,
            structure_return: None,
            calls_resolved_method: false,
            float_registers: Arc::from(Vec::new()),
            argument_registers: Arc::from(Vec::new()),
            usage_method: None,
            usage_field: None,
        },
        ty.clone(),
        evidence.clone(),
    ))
}

/// C# `Block`。
fn block_pass(block: &StructuredStatement) -> StructuredStatement {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return block.clone();
    };
    let mut changed = false;
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    let mut index = 0usize;
    while index < statements.len() {
        let statement = StructuredRewrite::map_children(
            &statements[index],
            JumpScope::root(None),
            &|child, _scope| block_pass(child),
        );
        if statement != statements[index] {
            changed = true;
        }
        let assign_parts = if let StructuredStatement::Semantic {
            statement: sem,
            evidence: sev,
        } = &statement
            && let SemanticStatementKind::Assign { target, value } = &sem.kind
        {
            Some((
                target.clone(),
                value.clone(),
                sem.evidence.clone(),
                sev.clone(),
            ))
        } else {
            None
        };
        let Some((target, value, sem_evidence, stmt_evidence)) = assign_parts else {
            output.push(statement);
            index += 1;
            continue;
        };
        let rebuild = |new_target: Arc<SemanticExpression>, new_value: Arc<SemanticExpression>| {
            StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: new_target,
                        value: new_value,
                    },
                    evidence: sem_evidence.clone(),
                },
                evidence: stmt_evidence.clone(),
            }
        };

        if let Some(flagged) = has_value_of(&target)
            && let Some(flag) = is_constant(&value)
        {
            if flag == 0 {
                output.push(rebuild(
                    flagged.clone(),
                    default_intrinsic(&flagged.ty, &value.evidence),
                ));
                changed = true;
                index += 1;
                continue;
            }
            // n.hasValue = 1 紧跟 n.value = v。
            if index + 1 < statements.len() {
                if let StructuredStatement::Semantic {
                    statement: next_sem,
                    ..
                } = nearest_original(&statements[index + 1])
                    && let SemanticStatementKind::Assign {
                        target: next,
                        value: stored,
                    } = &next_sem.kind
                    && let Some(same) = whole_value_of(next)
                    && StructuralEquality::equal_expression(&same, &flagged)
                {
                    output.push(rebuild(flagged, Arc::new((**stored).clone())));
                    index += 2;
                    changed = true;
                    continue;
                }
            }
        }

        if let Some(tested) = has_value_of(&target)
            && is_constant(&value).is_none()
        {
            // 两句之间可以夹几句给局部的纯读。
            let mut gap = index + 1;
            while gap < statements.len() && gap <= index + 4 {
                if let Some(gap_stmt) = statement_at(&statements, gap, block) {
                    if is_gap_read(&gap_stmt, &tested, &value) {
                        gap += 1;
                        continue;
                    }
                }
                break;
            }
            let payload_parts = if gap < statements.len() {
                if let StructuredStatement::Semantic {
                    statement: gap_sem, ..
                } = nearest_original(&statements[gap])
                    && let SemanticStatementKind::Assign {
                        target: payload_target,
                        value: payload,
                    } = &gap_sem.kind
                {
                    Some((payload_target.clone(), payload.clone()))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((payload_target, payload)) = payload_parts
                && let Some(payload_owner) = whole_value_of(&payload_target)
                && StructuralEquality::equal_expression(&payload_owner, &tested)
            {
                let whole = match source_of(&value) {
                    Some(from)
                        if StructuralEquality::equal_expression(
                            &from,
                            &source_of(&payload).unwrap_or_else(|| tested.clone()),
                        ) =>
                    {
                        from
                    }
                    _ => Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("ssa.select"),
                            arguments: Arc::from(vec![
                                (*value).clone(),
                                (*Arc::new(SemanticExpression::new(
                                    SemanticExpressionKind::Unary {
                                        operator: Arc::from("cast"),
                                        operand: payload.clone(),
                                    },
                                    tested.ty.clone(),
                                    payload.evidence.clone(),
                                )))
                                .clone(),
                                (*default_intrinsic(&tested.ty, &payload.evidence)).clone(),
                            ]),
                            access: None,
                            is_slot_address: false,
                            access_width: 0,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::new()),
                            argument_registers: Arc::from(Vec::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        tested.ty.clone(),
                        payload.evidence.clone(),
                    )),
                };
                for kept in index + 1..gap {
                    output.push(statements[kept].clone());
                }
                output.push(rebuild(tested, whole));
                index = gap + 1;
                changed = true;
                continue;
            }

            if let Some(alone) = source_of(&value) {
                output.push(rebuild(tested, alone));
                changed = true;
                index += 1;
                continue;
            }
        }

        if let Some(written) = whole_value_of(&target)
            && index + 1 < statements.len()
        {
            // n.value = v 紧跟 n.hasValue = 1。
            if let StructuredStatement::Semantic {
                statement: next_sem,
                ..
            } = nearest_original(&statements[index + 1])
                && let SemanticStatementKind::Assign {
                    target: after,
                    value: set,
                } = &next_sem.kind
                && let Some(other) = has_value_of(after)
                && StructuralEquality::equal_expression(&other, &written)
                && is_constant(set).is_some_and(|on| on != 0)
            {
                output.push(rebuild(written, value.clone()));
                index += 2;
                changed = true;
                continue;
            }
        }

        if through_value(&target) && is_zero(&value) {
            changed = true;
            index += 1;
            continue;
        }

        output.push(statement);
        index += 1;
    }
    if changed {
        StructuredStatement::Block {
            statements: Arc::from(output),
            evidence: evidence.clone(),
        }
    } else {
        block.clone()
    }
}

/// C# 在循环里读的是 `block.Statements` 原句（MapChildren 只改写当前句参与判定）。
fn nearest_original(statement: &StructuredStatement) -> StructuredStatement {
    statement.clone()
}

fn statement_at(
    statements: &[StructuredStatement],
    index: usize,
    _block: &StructuredStatement,
) -> Option<StructuredStatement> {
    statements.get(index).cloned()
}

/// C# `IsGapRead`。
fn is_gap_read(
    statement: &StructuredStatement,
    nullable: &SemanticExpression,
    flag: &SemanticExpression,
) -> bool {
    let StructuredStatement::Semantic { statement: sem, .. } = statement else {
        return false;
    };
    let SemanticStatementKind::Assign {
        target,
        value: read,
    } = &sem.kind
    else {
        return false;
    };
    let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind else {
        return false;
    };
    let all = CoreWalk::all(Some(read));
    let clean = all.iter().all(|node| {
        !matches!(
            node.kind,
            SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Lambda { .. }
        ) && (!matches!(&node.kind, SemanticExpressionKind::Call { inlined_accessor, .. } if *inlined_accessor != khymics_core::ir::InlinedAccessorKind::Getter)
            || KnownPureCalls::is_pure(node))
    });
    clean
        && !all
            .iter()
            .any(|node| StructuralEquality::equal_expression(node, nullable))
        && !CoreWalk::all(Some(&Arc::new(flag.clone()))).iter().any(
            |node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if id == local_id),
        )
}

/// C# `SourceOf`。
fn source_of(value: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    match &value.kind {
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
            ..
        } if matches!(key.name.as_ref(), "hasValue" | "value")
            && is_nullable(&key.declaring_type) =>
        {
            Some(receiver.clone())
        }
        SemanticExpressionKind::Call {
            method: Some(method),
            receiver: Some(receiver),
            arguments,
            ..
        } if matches!(
            method.name.as_ref(),
            "get_HasValue" | "GetValueOrDefault" | "get_Value"
        ) && is_nullable(&method.declaring_type)
            && arguments.is_empty() =>
        {
            Some(receiver.clone())
        }
        _ => None,
    }
}

/// C# `HasValueOf`。
fn has_value_of(target: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &target.kind
        && key.name.as_ref() == "hasValue"
        && is_nullable(&key.declaring_type)
    {
        return Some(receiver.clone());
    }
    None
}

/// C# `WholeValueOf`。
fn whole_value_of(target: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &target.kind
        && key.name.as_ref() == "value"
        && is_nullable(&key.declaring_type)
    {
        return Some(receiver.clone());
    }
    None
}

/// C# `ThroughValue`。
fn through_value(target: &SemanticExpression) -> bool {
    if whole_value_of(target).is_some() {
        return true;
    }
    if let SemanticExpressionKind::Field {
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &target.kind
    {
        return through_value(receiver);
    }
    false
}

/// C# `IsConstant`（`out long bits` 以 `Option<i64>` 表达）。
fn is_constant(value: &SemanticExpression) -> Option<i64> {
    if let SemanticExpressionKind::Constant {
        value: ConstValue::Bool(flag),
        ..
    } = &value.kind
    {
        return Some(if *flag { 1 } else { 0 });
    }
    if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
        return SemanticConstants::try_int64(value);
    }
    None
}

/// C# `IsZero`。
fn is_zero(value: &SemanticExpression) -> bool {
    match &value.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => name.as_ref() == "Default" && arguments.is_empty(),
        SemanticExpressionKind::NewObject { arguments, .. } => {
            !arguments.is_empty() && arguments.iter().all(is_zero)
        }
        SemanticExpressionKind::Constant { value: raw, .. } => {
            matches!(raw, ConstValue::F32(f) if *f == 0.0)
                || matches!(raw, ConstValue::F64(f) if *f == 0.0)
                || SemanticConstants::try_int64(value).is_some_and(|bits| bits == 0)
        }
        _ => false,
    }
}
