//! Port of `Khymics.Decompiler/Semantics/ScalarViewOfWholeValueFolding.cs`.
//!
//! 寄存器里的整颗值当标量运算的操作数：HFA 按约定用首个 lane 的寄存器代表整颗值，小结构体在通用寄存器里也是一颗；
//! 可标量指令（`fmul s0, s0, s1`、`cmp w8, w9`）读的只是低位那个成员。留着整颗写出来就是 `safeArea / w`（Rect 没有这种运算，类型也不对）、`curLanguage != pair`。
//! - 结果是浮点的 `+f -f *f /f`、浮点比较：操作数是结构体、另一边是浮点或同一种结构体时，读首个叶子字段。
//! - 结果上再取字段（`(v *f s).y`，按分量算的那条 lane）：写成分量上的运算。
//! - 整数比较：操作数是结构体、另一边是整数 / 枚举时，读首个叶子字段（同样是整数 / 枚举才算）。
//! - float 自己的方法（`Single.GetHashCode`）的接收者是结构体：读首个叶子字段。
//! - bool 和含最低位的掩码按位与（`ldrb w8; and w8, w8, #0xff`）：还是这个 bool。
//!
//! NOTE(port): `lookup.IsValueType(owner)` in C# takes only the owner; Rust's
//! `IInstanceFieldLookup::is_value_type` adds an optional context — used here.

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticMethod,
    TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use super::indirect_result_abi::IndirectResultAbi;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::IInstanceFieldLookup;

pub struct ScalarViewOfWholeValueFolding;

impl ScalarViewOfWholeValueFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let context = method.method.declaring_type.clone();
        let definitions = SemanticDefinitions::collect(&method);
        SemanticExpressionMap::map_method(&method, &|expression| {
            Self::rewrite(expression, lookup, &context, &definitions)
        })
    }

    fn rewrite(
        expression: Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
                    && matches!(&expression.ty, TypeConstraint::Float { .. }) =>
            {
                Self::on_float(&expression, lookup, context)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::is_scalar_float_rounding_or_convert(name) && arguments.len() == 1 => {
                match Self::rewrite_scalar_float_operand(
                    &Arc::new(arguments[0].clone()),
                    definitions,
                    lookup,
                    context,
                ) {
                    Some(scalar_operand) => {
                        let mut kind = expression.kind.clone();
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            arguments: args, ..
                        } = &mut kind
                        {
                            *args = Arc::from([(*scalar_operand).clone()]);
                        }
                        Arc::new(SemanticExpression {
                            kind,
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        })
                    }
                    None => expression,
                }
            }
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(
                    operator.as_ref(),
                    "<" | "<=" | ">" | ">=" | "==" | "!=" | "compare.f"
                ) =>
            {
                Self::on_compare(&expression, lookup, context)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } if matches!(&receiver.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")) => {
                Self::on_lane(&expression, receiver)
            }
            SemanticExpressionKind::Call {
                method: Some(callee),
                receiver: Some(whole),
                ..
            } if callee.declaring_type.namespace.as_ref() == "System"
                && Self::is_float_primitive(&callee.declaring_type)
                && matches!(&whole.ty, TypeConstraint::ManagedValue { ty: owner, .. } if !TypeKey::same_definition(owner, &callee.declaring_type)) =>
            {
                let leaf = Self::first_leaf(whole, lookup, context);
                if Arc::ptr_eq(&leaf, whole) {
                    expression.clone()
                } else {
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::Call { receiver, .. } = &mut kind {
                        *receiver = Some(leaf);
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&"
                && matches!(&right.kind, SemanticExpressionKind::Constant { .. })
                && Self::is_boolean(&left.ty)
                && SemanticConstants::try_int64(right)
                    .is_some_and(|bits| bits & 1 != 0 && bits != 1) =>
            {
                left.clone()
            }
            _ => expression.clone(),
        }
    }

    fn is_scalar_float_rounding_or_convert(name: &str) -> bool {
        name.starts_with("arm64.frint")
            || matches!(
                name,
                "arm64.fcvtms"
                    | "arm64.fcvtps"
                    | "arm64.fcvtns"
                    | "arm64.fcvtzs"
                    | "arm64.fcvtas"
                    | "arm64.fcvtmu"
                    | "arm64.fcvtpu"
                    | "arm64.fcvtnu"
                    | "arm64.fcvtzu"
                    | "arm64.fcvtau"
            )
    }

    fn rewrite_scalar_float_operand(
        arg: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let resolved = match &arg.kind {
            SemanticExpressionKind::Local { id, .. } => {
                definitions.get(id).cloned().unwrap_or_else(|| arg.clone())
            }
            _ => arg.clone(),
        };
        if matches!(&resolved.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f"))
            && matches!(&resolved.ty, TypeConstraint::ManagedValue { .. })
        {
            let lane = Self::on_float(&resolved, lookup, context);
            if !Arc::ptr_eq(&lane, &resolved)
                && let SemanticExpressionKind::Binary { left, right, .. } = &lane.kind
                && (matches!(&left.ty, TypeConstraint::Float { .. })
                    || matches!(&right.ty, TypeConstraint::Float { .. }))
            {
                let result_type = if matches!(&left.ty, TypeConstraint::Float { .. }) {
                    left.ty.clone()
                } else {
                    right.ty.clone()
                };
                return Some(Arc::new(SemanticExpression {
                    kind: lane.kind.clone(),
                    ty: result_type,
                    evidence: lane.evidence.clone(),
                }));
            }
        }
        if matches!(&arg.ty, TypeConstraint::ManagedValue { .. }) {
            let leaf = Self::first_leaf(arg, lookup, context);
            if !Arc::ptr_eq(&leaf, arg) {
                return Some(leaf);
            }
        }
        None
    }

    fn on_float(
        scalar: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &scalar.kind
        else {
            return scalar.clone();
        };
        let new_left = Self::first_leaf(left, lookup, context);
        let new_right = Self::first_leaf(right, lookup, context);
        if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
            scalar.clone()
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: new_left,
                    right: new_right,
                },
                ty: scalar.ty.clone(),
                evidence: scalar.evidence.clone(),
            })
        }
    }

    fn on_compare(
        compared: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &compared.kind
        else {
            return compared.clone();
        };
        // 两边都是整颗 HFA 的大小比较（`fcmp s0, s3` 比的是首个 lane：Vector3.Min 的 x 路）也一样，这些类型根本没有大小比较运算符。== / != 是整颗值的运算符，不在此列。
        if matches!(&left.ty, TypeConstraint::Float { .. })
            || matches!(&right.ty, TypeConstraint::Float { .. })
            || (!matches!(operator.as_ref(), "==" | "!=")
                && matches!(&left.ty, TypeConstraint::ManagedValue { .. })
                && TypeConstraintShape::same(Some(&left.ty), Some(&right.ty)))
        {
            let new_left = Self::first_leaf(left, lookup, context);
            let new_right = Self::first_leaf(right, lookup, context);
            if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                return compared.clone();
            }
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: new_left,
                    right: new_right,
                },
                ty: compared.ty.clone(),
                evidence: compared.evidence.clone(),
            });
        }

        if !matches!(&left.kind, SemanticExpressionKind::Constant { .. })
            && let Some(right_leaf) = Self::first_leaf_of(right, &left.ty, lookup, context)
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: left.clone(),
                    right: right_leaf,
                },
                ty: compared.ty.clone(),
                evidence: compared.evidence.clone(),
            });
        }

        if !matches!(&right.kind, SemanticExpressionKind::Constant { .. })
            && let Some(left_leaf) = Self::first_leaf_of(left, &right.ty, lookup, context)
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: left_leaf,
                    right: right.clone(),
                },
                ty: compared.ty.clone(),
                evidence: compared.evidence.clone(),
            });
        }
        compared.clone()
    }

    /// 结构体值沿首个字段往下，第一个和另一侧同型的成员（另一侧是枚举：`pair.key`）或整数叶子；另一侧不是整数视图、这一侧不是结构体时为 null。
    fn first_leaf_of(
        value: &Arc<SemanticExpression>,
        other: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        if matches!(&value.kind, SemanticExpressionKind::Constant { .. })
            || !matches!(&value.ty, TypeConstraint::ManagedValue { ty: owner, .. } if lookup.is_value_type(owner, Some(context)) == Some(true) && !IndirectResultAbi::is_primitive(&value.ty))
            || !matches!(
                other,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::ManagedValue { .. }
            )
            || TypeConstraintShape::same(Some(&value.ty), Some(other))
        {
            return None;
        }

        let mut current = value.clone();
        for _depth in 0..4 {
            let TypeConstraint::ManagedValue { ty: type_key, .. } = &current.ty else {
                break;
            };
            let Some(fields) = lookup.value_type_instance_fields(type_key, Some(context)) else {
                break;
            };
            if fields.is_empty() {
                break;
            }
            // 若另一侧整数宽度已覆盖整个多字段结构体，绝不能投影成首字段（会静默丢弃高 32 位字段的比较语义）。
            if let TypeConstraint::Integer {
                width: other_width, ..
            } = other
                && fields.len() > 1
                && let Some(struct_bytes) = lookup.unboxed_instance_size(type_key, Some(context))
                && struct_bytes > 0
                && *other_width >= struct_bytes * 8
            {
                return None;
            }
            let first = fields.iter().min_by_key(|f| f.offset)?;
            current = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: first.key.clone(),
                    receiver: Some(current.clone()),
                    is_static: false,
                },
                ty: first.ty.clone(),
                evidence: value.evidence.clone(),
            });
            if TypeConstraintShape::same(Some(&current.ty), Some(other)) {
                return Some(current);
            }
        }

        if matches!(
            &current.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) && matches!(
            other,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) {
            Some(current)
        } else {
            None
        }
    }

    fn on_lane(
        field: &Arc<SemanticExpression>,
        lanes: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &lanes.kind
        else {
            return field.clone();
        };
        let SemanticExpressionKind::Field { key, .. } = &field.kind else {
            return field.clone();
        };
        let side = |operand: &Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if let TypeConstraint::ManagedValue {
                ty: operand_type, ..
            } = &operand.ty
                && TypeKey::same_definition(operand_type, &key.declaring_type)
            {
                // `field with { Receiver = operand }`
                let mut kind = field.kind.clone();
                if let SemanticExpressionKind::Field { receiver, .. } = &mut kind {
                    *receiver = Some(operand.clone());
                }
                Arc::new(SemanticExpression {
                    kind,
                    ty: field.ty.clone(),
                    evidence: field.evidence.clone(),
                })
            } else {
                operand.clone()
            }
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: side(left),
                right: side(right),
            },
            ty: field.ty.clone(),
            evidence: lanes.evidence.clone(),
        })
    }

    /// 结构体值沿首个字段一路往下的浮点叶子；不是结构体、叶子不是浮点时原样返回。
    fn first_leaf(
        value: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Arc<SemanticExpression> {
        if matches!(&value.kind, SemanticExpressionKind::Constant { .. })
            || !matches!(&value.ty, TypeConstraint::ManagedValue { ty: owner, .. } if lookup.is_value_type(owner, Some(context)) == Some(true) && !IndirectResultAbi::is_primitive(&value.ty))
        {
            return value.clone();
        }
        let mut current = value.clone();
        for _depth in 0..4 {
            let TypeConstraint::ManagedValue { ty: type_key, .. } = &current.ty else {
                break;
            };
            let Some(fields) = lookup.value_type_instance_fields(type_key, Some(context)) else {
                break;
            };
            if fields.is_empty() {
                break;
            }
            let first = fields.iter().min_by_key(|f| f.offset);
            let Some(first) = first else { break };
            current = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: first.key.clone(),
                    receiver: Some(current.clone()),
                    is_static: false,
                },
                ty: first.ty.clone(),
                evidence: value.evidence.clone(),
            });
        }
        if matches!(&current.ty, TypeConstraint::Float { .. }) {
            current
        } else {
            value.clone()
        }
    }

    /// 接收者是 float 的方法（`Single.GetHashCode(&v.x)`）交过来的是首个成员的地址：`Vector3.GetHashCode` 内联之后就是逐分量这样调。
    fn is_float_primitive(type_key: &TypeKey) -> bool {
        matches!(type_key.name.as_ref(), "Single" | "Double")
    }

    fn is_boolean(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean")
    }
}
