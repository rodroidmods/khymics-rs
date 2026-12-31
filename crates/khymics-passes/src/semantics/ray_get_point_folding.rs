//! Port of `Khymics.Decompiler/Semantics/RayGetPointFolding.cs`.
//!
//! 把 `ray.origin + ray.direction * t` 收成 `ray.GetPoint(t)`。
//! Unity 的 `Ray.GetPoint` 就是这一式，il2cpp 内联之后只剩向量加减。认的是同一接收者上的 origin / direction，不是某个游戏方法。

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticMethod, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

/// C# `record RayGetPointFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct RayGetPointFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct RayGetPointFolding;

impl RayGetPointFolding {
    pub fn apply(method: SemanticMethod) -> RayGetPointFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::MATH_VECTOR) {
            return RayGetPointFoldingResult {
                method,
                folded: 0,
            };
        }
        let folded = Cell::new(0i32);
        let rewritten =
            SemanticExpressionMap::map_method(&method, &|expression| match Self::try_get_point(
                &expression,
            ) {
                Some(point) => {
                    folded.set(folded.get() + 1);
                    point
                }
                None => expression,
            });
        if folded.get() == 0 {
            RayGetPointFoldingResult { method, folded: 0 }
        } else {
            RayGetPointFoldingResult {
                method: rewritten,
                folded: folded.get(),
            }
        }
    }

    fn try_get_point(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "+f") {
            return None;
        }
        if let Some((ray, origin)) = Self::try_origin(left)
            && let Some(distance) = Self::try_scaled_direction(right, &ray)
        {
            return Some(Self::get_point(&origin, &ray, &distance, expression));
        }
        if let Some((ray, origin)) = Self::try_origin(right)
            && let Some(distance) = Self::try_scaled_direction(left, &ray)
        {
            return Some(Self::get_point(&origin, &ray, &distance, expression));
        }
        None
    }

    fn try_scaled_direction(
        expression: &Arc<SemanticExpression>,
        ray: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "*" | "*f") {
            return None;
        }
        if Self::try_direction(left, ray) && Self::is_scale(right) {
            return Some(right.clone());
        }
        if Self::try_direction(right, ray) && Self::is_scale(left) {
            return Some(left.clone());
        }
        None
    }

    fn try_origin(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        Self::try_named_access(expression, "origin").map(|ray| (ray, expression.clone()))
    }

    fn try_direction(expression: &Arc<SemanticExpression>, ray: &Arc<SemanticExpression>) -> bool {
        Self::try_named_access(expression, "direction").is_some_and(|other| Self::same(ray, &other))
    }

    fn try_named_access(
        expression: &Arc<SemanticExpression>,
        name: &str,
    ) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver: Some(from_call),
                arguments,
                ..
            } if arguments.is_empty()
                && Self::is_name(
                    method
                        .as_ref()
                        .map(|m| m.name.as_ref())
                        .unwrap_or(display_name.as_ref()),
                    name,
                ) =>
            {
                Some(from_call.clone())
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(from_field),
                ..
            } if Self::is_name(&key.name, name) => Some(from_field.clone()),
            _ => None,
        }
    }

    fn is_name(actual: &str, expected: &str) -> bool {
        actual == expected || actual == format!("get_{expected}")
    }

    fn is_scale(expression: &Arc<SemanticExpression>) -> bool {
        matches!(
            &expression.ty,
            TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
        ) || matches!(
            &expression.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
        )
    }

    fn get_point(
        origin: &Arc<SemanticExpression>,
        ray: &Arc<SemanticExpression>,
        distance: &Arc<SemanticExpression>,
        expression: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let declared = match &ray.ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        };
        let type_key = Self::method_type(origin)
            .or(declared)
            .unwrap_or_else(|| TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Ray"));
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(type_key, "GetPoint")),
                display_name: Arc::from("GetPoint"),
                receiver: Some(ray.clone()),
                arguments: Arc::from([(**distance).clone()]),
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
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    fn method_type(expression: &Arc<SemanticExpression>) -> Option<TypeKey> {
        match &expression.kind {
            SemanticExpressionKind::Call {
                method: Some(method),
                ..
            } => Some(method.declaring_type.clone()),
            SemanticExpressionKind::Field { key, .. } => Some(key.declaring_type.clone()),
            _ => None,
        }
    }

    fn same(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Call {
                    display_name: da,
                    receiver: ra,
                    ..
                },
                SemanticExpressionKind::Call {
                    display_name: db,
                    receiver: rb,
                    ..
                },
            ) => {
                da == db
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    ..
                },
            ) => {
                ka.name == kb.name
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same(a, b),
                        _ => false,
                    }
            }
            _ => false,
        }
    }
}
