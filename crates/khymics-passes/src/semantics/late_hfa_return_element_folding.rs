//! Port of `Khymics.Decompiler/Semantics/LateHfaReturnElementFolding.cs`.
//!
//! 目标在降层时还没解出的调用（共享泛型经 `MethodInfo*` 的 `bl`、接口 / 虚分派的 `blr`）返回类型说不清，提升又只把
//! x0、v0 记成调用的结果寄存器：调用之后读到的 v1..v3 降成了「未绑定的 SSA live-in vK」。分派解出之后，那次调用若返回 HFA
//! （AAPCS64：第 k 个元素在 v<sub>k</sub>），vK 就是返回值的第 k 个元素。降层在原因后面记下杀掉它的那次调用的结果局部（v0 那颗）
//! 和第几个元素（前缀不变，ABI 占位的剪枝照旧认它），这里按记号接——按身份，不按位置：从「之后某次返回 HFA 的调用」往下扫
//! 会把别的调用的 v1 接过来（sa TransformSyncer.OnDeserialize：第一次 `reader.Read<Vector3>()` 的 y、z 被接成了随后
//! `Quaternion.Euler` 里 `Internal_FromEulerRad` 返回值的 y、z）。
//! 结果局部得只赋值一次、就是那次调用，返回类型是元素够多的 HFA；否则原样留着。
//!
//! NOTE(port): C#'s `IL2CPP_TRACE_ACCESS` console trace is dropped.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use super::call_result_register_binding::CallResultRegisterBinding;
use super::instance_offset_fields::InstanceOffsetFields;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{AbiLayoutClassifier, IInstanceFieldLookup};

const TAG: &str = " · 可能是调用 #";
const INFIX: &str = " 的第 ";
const SUFFIX: &str = " 个元素";

/// C# `record LateHfaReturnElementFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct LateHfaReturnElementFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct LateHfaReturnElementFolding;

impl LateHfaReturnElementFolding {
    /// 降层附在「未绑定的 SSA live-in vK」原因后面的记号：vK 被哪次调用的结果局部杀掉、是第几个元素。
    pub fn marker(result_local: i32, element: i32) -> String {
        format!("{TAG}{result_local}{INFIX}{element}{SUFFIX}")
    }

    /// 记号里那次调用的结果局部；没有记号为 null。
    pub fn producer(reason: &str) -> Option<i32> {
        Self::parse(reason).map(|(id, _)| id)
    }

    /// 记号里那次调用的结果局部与元素号；没有记号为 null。
    pub fn producer_element(reason: &str) -> Option<(i32, i32)> {
        Self::parse(reason)
    }

    fn parse(reason: &str) -> Option<(i32, i32)> {
        let start = reason.find(TAG)?;
        if !reason.ends_with(SUFFIX) {
            return None;
        }
        let rest = &reason[start + TAG.len()..reason.len() - SUFFIX.len()];
        let infix = rest.find(INFIX)?;
        if infix == 0 {
            return None;
        }
        // C# `int.TryParse(..., NumberStyles.None, InvariantCulture)`: digits only.
        let id_part = &rest[..infix];
        let el_part = &rest[infix + INFIX.len()..];
        if id_part.is_empty()
            || !id_part.bytes().all(|b| b.is_ascii_digit())
            || el_part.is_empty()
            || !el_part.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        Some((id_part.parse().ok()?, el_part.parse().ok()?))
    }

    pub fn apply(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> LateHfaReturnElementFoldingResult {
        let Some(abi) = abi else {
            return LateHfaReturnElementFoldingResult { method, folded: 0 };
        };

        // 结果局部 -> 它的全部赋值（目标, 值）。
        let mut assigned: HashMap<i32, Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)>> =
            HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { .. })
                {
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!()
                    };
                    assigned
                        .entry(*id)
                        .or_default()
                        .push((target.clone(), value.clone()));
                }
            }
        }

        let next_local_id = Cell::new(
            method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .flat_map(SemanticExpressionWalk::all_statement)
                .filter_map(|expr| match &expr.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .max()
                .unwrap_or(0)
                + 1,
        );

        // 首字段投影的那次：整颗值另起局部，在赋值原处把整颗调用结果写进去，再改原赋值。
        let hoisted: std::cell::RefCell<
            HashMap<i32, (Arc<SemanticExpression>, Arc<SemanticExpression>)>,
        > = std::cell::RefCell::new(HashMap::new());
        let folded = Cell::new(0i32);
        let result = SemanticExpressionMap::map_method(&method, &|expression| {
            let SemanticExpressionKind::Unknown { reason, .. } = &expression.kind else {
                return expression.clone();
            };
            let Some((id, element)) = Self::parse(reason) else {
                return expression.clone();
            };
            let Some(values) = assigned.get(&id) else {
                return expression.clone();
            };
            let [(target, rhs)] = values.as_slice() else {
                return expression.clone();
            };

            // 调用结果的类型认出来了（或只读了它的首个字段、投影回来）。
            let mut producer: Option<Arc<SemanticExpression>> = None;
            let mut managed: Option<khymics_core::ir::TypeConstraint> = None;
            let mut projected_from_first_field = false;
            if let SemanticExpressionKind::Call { .. } = &rhs.kind
                && let khymics_core::ir::TypeConstraint::ManagedValue { ty: direct_ty, .. } =
                    &rhs.ty
                && (matches!(
                    &target.ty,
                    khymics_core::ir::TypeConstraint::Unknown { .. }
                        | khymics_core::ir::TypeConstraint::ManagedValue { .. }
                ))
                && (match &target.ty {
                    khymics_core::ir::TypeConstraint::ManagedValue { ty: held, .. } => {
                        held == direct_ty
                    }
                    _ => true,
                })
            {
                producer = Some(rhs.clone());
                managed = Some(rhs.ty.clone());
            } else if let SemanticExpressionKind::Field {
                key: first_field_key,
                receiver: Some(field_call),
                is_static: false,
            } = &rhs.kind
                && matches!(&field_call.kind, SemanticExpressionKind::Call { .. })
                && matches!(
                    &field_call.ty,
                    khymics_core::ir::TypeConstraint::ManagedValue { .. }
                )
                && let Some(lookup) = lookup
                && let khymics_core::ir::TypeConstraint::ManagedValue {
                    ty: field_owner, ..
                } = &field_call.ty
                && let Some(zero_field) = InstanceOffsetFields::resolve(
                    field_owner,
                    0,
                    field_call,
                    lookup,
                    None,
                    &expression.evidence,
                    None,
                )
                && let SemanticExpressionKind::Field { key: zero_key, .. } = &zero_field.kind
                && zero_key.name == first_field_key.name
            {
                producer = Some(field_call.clone());
                managed = Some(field_call.ty.clone());
                projected_from_first_field = true;
            }

            let (Some(producer), Some(managed)) = (producer, managed) else {
                return expression.clone();
            };
            if !CallResultRegisterBinding::same_call(&expression, &producer) {
                return expression.clone();
            }
            let Some(layout) = abi.try_classify_value_type_return(&managed) else {
                return expression.clone();
            };
            if !layout.is_homogeneous_floating_aggregate() {
                return expression.clone();
            }
            let count = layout.homogeneous_element_count;
            let kind = layout.homogeneous_element_kind;
            if element >= count {
                return expression.clone();
            }

            folded.set(folded.get() + 1);
            let width = if kind
                == Some(khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Float64)
            {
                64
            } else {
                32
            };
            let whole: Arc<SemanticExpression> = if projected_from_first_field {
                let mut hoisted = hoisted.borrow_mut();
                if !hoisted.contains_key(&id) {
                    let whole_local = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: next_local_id.get(),
                            preferred_name: None,
                            ssa_identity: 0,
                        },
                        ty: managed.clone(),
                        evidence: producer.evidence.clone(),
                    });
                    next_local_id.set(next_local_id.get() + 1);
                    hoisted.insert(id, (whole_local, producer.clone()));
                }
                hoisted.get(&id).expect("just inserted").0.clone()
            } else {
                Arc::new(SemanticExpression {
                    kind: target.kind.clone(),
                    ty: managed.clone(),
                    evidence: target.evidence.clone(),
                })
            };

            if let Some(lookup) = lookup
                && let khymics_core::ir::TypeConstraint::ManagedValue { ty: owner, .. } = &managed
                && let Some(field) = InstanceOffsetFields::resolve(
                    owner,
                    element as i64 * (width / 8) as i64,
                    &whole,
                    lookup,
                    None,
                    &expression.evidence,
                    None,
                )
                && matches!(&field.ty, khymics_core::ir::TypeConstraint::Float { width: found, .. } if *found == width)
            {
                return Arc::new(field);
            }

            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("load.compound_part"),
                    arguments: Arc::from(vec![
                        (*whole).clone(),
                        SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: khymics_core::ir::ConstValue::I64(element as i64),
                                written_to_register: false,
                            },
                            ty: khymics_core::ir::TypeConstraint::Integer {
                                width: 32,
                                signedness: khymics_core::ir::Signedness::Signed,
                                evidence: expression.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            evidence: expression.evidence.clone(),
                        },
                    ]),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                    argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: khymics_core::ir::TypeConstraint::Float {
                    width,
                    evidence: expression.evidence.clone(),
                },
                evidence: expression.evidence.clone(),
            })
        });

        let hoisted = hoisted.into_inner();
        let result = if !hoisted.is_empty() {
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            for block in &result.blocks {
                let mut builder: Vec<SemanticStatement> = Vec::new();
                let mut block_changed = false;
                for stmt in block.statements.iter() {
                    if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && let SemanticExpressionKind::Field {
                            key: field_key,
                            receiver: Some(_),
                            is_static: false,
                        } = &value.kind
                        && let Some((whole_local, producer)) = hoisted.get(id)
                    {
                        builder.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: whole_local.clone(),
                                value: producer.clone(),
                            },
                            evidence: stmt.evidence.clone(),
                        });
                        let mut kind = value.kind.clone();
                        if let SemanticExpressionKind::Field { receiver: recv, .. } = &mut kind {
                            *recv = Some(whole_local.clone());
                        }
                        builder.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: Arc::new(SemanticExpression {
                                    kind,
                                    ty: value.ty.clone(),
                                    evidence: value.evidence.clone(),
                                }),
                            },
                            evidence: stmt.evidence.clone(),
                        });
                        let _ = field_key;
                        block_changed = true;
                        continue;
                    }
                    builder.push(stmt.clone());
                }
                if block_changed {
                    rewritten.insert(
                        block.id,
                        SemanticBlock {
                            id: block.id,
                            statements: Arc::from(builder),
                            exception_successors: block.exception_successors.clone(),
                        },
                    );
                }
            }
            if rewritten.is_empty() {
                result
            } else {
                SemanticReachability::keep_reachable(&result, &rewritten)
            }
        } else {
            result
        };

        if folded.get() > 0 {
            LateHfaReturnElementFoldingResult {
                method: result,
                folded: folded.get(),
            }
        } else {
            LateHfaReturnElementFoldingResult { method, folded: 0 }
        }
    }
}
