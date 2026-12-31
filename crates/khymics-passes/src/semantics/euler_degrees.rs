//! Port of `Khymics.Decompiler/Semantics/EulerDegrees.cs`.
//!
//! `Quaternion.Euler` 的度数实参从弧度还原。`Euler(x, y, z)` 就是
//! `Internal_FromEulerRad(new Vector3(x, y, z) * Deg2Rad)`；内联之后乘 Deg2Rad
//! 分进了各分量（`new Vector3(a * Deg2Rad, b * -Deg2Rad, …)`：取负的度数，
//! clang 把负号挪进了常数），常量分量被预先算成了弧度（`180f * Deg2Rad` 成了 π）。
//! 乘的是 ±Deg2Rad 就除回；常量弧度只在「某个整度或半度（单精度）乘 Deg2Rad
//! 恰好得到它」时还原，往返不精确的不动——写回的 Euler 算出来的弧度每一位都与原来相同。
//!
//! NOTE(port): the C# `Func<SemanticExpression.Local, SemanticExpression?>?`
//! callback maps to `&dyn Fn(&SemanticExpression) -> Option<Arc<SemanticExpression>>`;
//! `out`-free `SemanticExpression` values map to `Arc<SemanticExpression>`.

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind, TypeConstraint};

use super::semantic_constants::SemanticConstants;

/// `Mathf.Deg2Rad`（单精度，`PI * 2F / 360F`）。
pub const DEG2RAD: f32 = 0.017453292_f32;

pub struct EulerDegrees;

impl EulerDegrees {
    /// 一个弧度分量对应的度数；不是乘 ±Deg2Rad、也不是能精确往返的常量时为 null。
    /// `radian` 给局部读一个机会：它装着某个度数乘 Deg2Rad（几次内联的 Euler 共用的那一份）时返回那个度数。
    pub fn component(
        component: &SemanticExpression,
        radian: Option<&dyn Fn(&SemanticExpression) -> Option<Arc<SemanticExpression>>>,
    ) -> Option<Arc<SemanticExpression>> {
        match &component.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "*" | "*f") => {
                if Self::is_deg2rad(right) {
                    Some(left.clone())
                } else if Self::is_deg2rad(left) {
                    Some(right.clone())
                } else if Self::is_negated_deg2rad(right) {
                    Some(Self::negate(left))
                } else if Self::is_negated_deg2rad(left) {
                    Some(Self::negate(right))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                Self::component(operand, radian).map(|degrees| Self::negate(&degrees))
            }
            // 两臂都是度数的选择（`Euler(c ? -60f : 30f, 0f, 0f)`，clang 把乘 Deg2Rad 提前算进了两臂）。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let first = Self::component(&arguments[1], radian)?;
                let second = Self::component(&arguments[2], radian)?;
                let SemanticExpressionKind::RuntimeIntrinsic {
                    access,
                    is_slot_address,
                    access_width,
                    structure_return,
                    calls_resolved_method,
                    float_registers,
                    argument_registers,
                    usage_method,
                    usage_field,
                    ..
                } = &component.kind
                else {
                    return None;
                };
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: name.clone(),
                        arguments: Arc::from([
                            arguments[0].clone(),
                            (*first).clone(),
                            (*second).clone(),
                        ]),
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
                    ty: first.ty.clone(),
                    evidence: component.evidence.clone(),
                }))
            }
            SemanticExpressionKind::Constant { .. } => Self::constant_degrees(component),
            SemanticExpressionKind::Local { .. } => radian.and_then(|f| f(component)),
            _ => None,
        }
    }

    /// 整颗向量乘 Deg2Rad（`v * Deg2Rad`、`Deg2Rad * v`，向量乘标量的运算符）时的那颗度数向量；不是时为 null。
    pub fn whole(vector: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        match &vector.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                display_name,
                method,
                ..
            } if receiver.is_none() && arguments.len() == 2 => {
                let name = method
                    .as_ref()
                    .map(|m| m.name.as_ref())
                    .unwrap_or(display_name.as_ref());
                if name == "op_Multiply" {
                    if Self::is_deg2rad(&arguments[1]) {
                        Some(Arc::new(arguments[0].clone()))
                    } else if Self::is_deg2rad(&arguments[0]) {
                        Some(Arc::new(arguments[1].clone()))
                    } else {
                        None
                    }
                } else if name == "Scale" {
                    if Self::is_deg2rad_splat(&arguments[1]) {
                        Some(Arc::new(arguments[0].clone()))
                    } else if Self::is_deg2rad_splat(&arguments[0]) {
                        Some(Arc::new(arguments[1].clone()))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            // clang 把两臂的 Euler 并成一次 Internal_FromEulerRad。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let first = Self::whole_or_lanes(&arguments[1])?;
                let second = Self::whole_or_lanes(&arguments[2])?;
                let SemanticExpressionKind::RuntimeIntrinsic {
                    access,
                    is_slot_address,
                    access_width,
                    structure_return,
                    calls_resolved_method,
                    float_registers,
                    argument_registers,
                    usage_method,
                    usage_field,
                    ..
                } = &vector.kind
                else {
                    return None;
                };
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: name.clone(),
                        arguments: Arc::from([
                            arguments[0].clone(),
                            (*first).clone(),
                            (*second).clone(),
                        ]),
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
                    ty: first.ty.clone(),
                    evidence: vector.evidence.clone(),
                }))
            }
            _ => None,
        }
    }

    /// 一臂是折好的常量（`new Vector3(0f, 3.1415927f, 0f)`，clang 把 180f * Deg2Rad 算好了）：逐分量换回度数。
    fn whole_or_lanes(vector: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        if let Some(whole) = Self::whole(vector) {
            return Some(whole);
        }
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } = &vector.kind
        else {
            return None;
        };
        if arguments.is_empty() {
            return None;
        }
        let mut degrees = Vec::new();
        for lane in arguments.iter() {
            degrees.push((*Self::component(lane, None)?).clone());
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: object_type.clone(),
                arguments: Arc::from(degrees),
                parameter_types: parameter_types.clone(),
                members: members.clone(),
                collection_items: collection_items.clone(),
            },
            ty: vector.ty.clone(),
            evidence: vector.evidence.clone(),
        }))
    }

    fn is_deg2rad_splat(vector: &SemanticExpression) -> bool {
        let SemanticExpressionKind::NewObject { arguments, .. } = &vector.kind else {
            return false;
        };
        !arguments.is_empty() && arguments.iter().all(Self::is_deg2rad)
    }

    /// 常量分量：单精度弧度（浮点数或按位存放）对应的度数；整数位型的 0（xzr 清零，`UInt64/i32=0`）就是 0f 度。
    fn constant_degrees(constant: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return None;
        };
        if !matches!(value, ConstValue::F32(_))
            && SemanticConstants::try_int64_value(value).is_some_and(|bits| bits == 0)
        {
            return Some(Self::degree(0.0, constant));
        }
        let radians = Self::single(constant)?;
        let degrees = Self::degrees(radians)?;
        Some(Self::degree(degrees, constant))
    }

    fn degree(degrees: f32, source: &SemanticExpression) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::F32(degrees),
                written_to_register: false,
            },
            ty: TypeConstraint::Float {
                width: 32,
                evidence: source.evidence.clone(),
            },
            evidence: source.evidence.clone(),
        })
    }

    /// 弧度恰好是某个半度的整数倍（整度也是）乘 Deg2Rad（单精度）的结果时，那个度数；0 就是 0（保留符号）。
    /// 只认这一个候选：单精度弧度除回去离那个度数远不到四分之一度。
    pub fn degrees(radians: f32) -> Option<f32> {
        if !radians.is_finite() {
            return None;
        }
        // C# `Math.Round` 默认银行家舍入（ToEven）；Rust 用 round_ties_even。
        let degrees = ((radians as f64 / DEG2RAD as f64 * 2.0).round_ties_even() / 2.0) as f32;
        if degrees * DEG2RAD == radians {
            Some(degrees)
        } else {
            None
        }
    }

    /// 常量的单精度值：单精度浮点数，或类型是 32 位浮点、按位存放的整数（`UInt64/Float=0x40490FDB`）。
    fn single(constant: &SemanticExpression) -> Option<f32> {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return None;
        };
        match value {
            ConstValue::F32(single) => Some(*single),
            _ => {
                if let TypeConstraint::Float { width: 32, .. } = &constant.ty
                    && let Some(bits) = SemanticConstants::try_int64_value(value)
                {
                    Some(f32::from_bits(bits as i32 as u32))
                } else {
                    None
                }
            }
        }
    }

    /// `Mathf.Deg2Rad` 本身，或恰好等于它的单精度常量（差一位就不是：写回的 Euler 乘的是真正的 Deg2Rad）。
    fn is_deg2rad(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Field { key, .. } => {
                key.name.as_ref() == "Deg2Rad"
                    && key.declaring_type.namespace.as_ref() == "UnityEngine"
                    && key.declaring_type.name.as_ref() == "Mathf"
            }
            SemanticExpressionKind::Constant { .. } => Self::single(expression) == Some(DEG2RAD),
            _ => false,
        }
    }

    fn is_negated_deg2rad(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                Self::is_deg2rad(operand)
            }
            SemanticExpressionKind::Constant { .. } => Self::single(expression) == Some(-DEG2RAD),
            _ => false,
        }
    }

    fn negate(value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &value.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                operand.clone()
            }
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(single),
                ..
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F32(-*single),
                    written_to_register: false,
                },
                ty: value.ty.clone(),
                evidence: value.evidence.clone(),
            }),
            _ => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("-"),
                    operand: value.clone(),
                },
                ty: value.ty.clone(),
                evidence: value.evidence.clone(),
            }),
        }
    }
}

// Evidence type kept for signature parity with C# helpers that thread it.
#[allow(dead_code)]
fn _evidence_marker(_: &EvidenceSet) {}
