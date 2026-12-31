//! Port of `Khymics.Decompiler/Structuring/StructuredFullySharedLocalPass.cs` (120 lines):
//! 局部的类型里还写着完全共享的占位（<c>__Il2CppFullySharedGenericType</c>，发射成 T），可这个方法没有类型形参：T 是这次调用的实例，调用点说得出来。
//! <list type="bullet">
//! <item><c>Job&lt;T&gt; job; …; RegisterJob&lt;PathResult&gt;(job);</c>：泛型方法的类型实参就是 T。</item>
//! <item><c>T y = default(T); EqualityComparer&lt;object&gt;.Default.Equals(ref x, y);</c>（内联的 <c>EqualsDefault</c>，完全共享的代码按地址传）：同一次调用的另一个实参说得出 T，比较器也是这个实例。</item>
//! </list>

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_core::model::TypeKey;

use crate::semantics::fact_db_semantic_adapters::FactDbSemanticAdapters;
use crate::semantics::fully_shared_generic_abi::ANY_TYPE_NAME;
use crate::semantics::printed_generic_type_keys::PrintedGenericTypeKeys;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredFullySharedLocalPass : IStructuredResugaringPass`。
pub struct StructuredFullySharedLocalPass;

impl IStructuredResugaringPass for StructuredFullySharedLocalPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if PrintedGenericTypeKeys::type_parameters_in_scope(&context.semantic.method) {
            return body;
        }

        let mut closed: HashMap<i32, TypeConstraint> = HashMap::new();
        for call in StructuredExpressionWalk::all(&body) {
            let SemanticExpressionKind::Call {
                method, arguments, ..
            } = &call.kind
            else {
                continue;
            };
            let placeholders: Vec<&SemanticExpression> = arguments
                .iter()
                .filter(|argument| {
                    matches!(&argument.kind, SemanticExpressionKind::Local { .. })
                        && Self::mentions_type(&argument.ty)
                })
                .collect();
            if placeholders.is_empty() {
                continue;
            }

            if let Some(method) = method
                && method.generic_arguments.len() == 1
                && !Self::mentions_key(&method.generic_arguments[0])
            {
                let stated = method.generic_arguments[0].clone();
                for local in &placeholders {
                    closed.insert(local_id(local), Self::substitute_type(&local.ty, &stated));
                }
                continue;
            }

            let sibling = arguments
                .iter()
                .filter_map(|argument| match &argument.kind {
                    SemanticExpressionKind::Local { .. } => match &argument.ty {
                        TypeConstraint::ManagedValue { ty, .. }
                            if !Self::mentions_type(&argument.ty) =>
                        {
                            Some(ty.clone())
                        }
                        _ => None,
                    },
                    _ => None,
                })
                .next();
            if let Some(sibling) = sibling {
                for local in &placeholders {
                    closed.insert(
                        local_id(local),
                        TypeConstraint::ManagedValue {
                            ty: sibling.clone(),
                            evidence: local.evidence.clone(),
                        },
                    );
                }
            }
        }

        if closed.is_empty() {
            return body;
        }

        let none: Option<
            &fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement,
        > = None;
        Box::new(StructuredExpressionMap::map_block(
            &body,
            &|node: Arc<SemanticExpression>| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if let Some(ty) = closed.get(id) {
                        let mut rewritten = (*node).clone();
                        rewritten.ty = ty.clone();
                        return Arc::new(rewritten);
                    }
                    node
                }
                SemanticExpressionKind::Call {
                    method: Some(method),
                    receiver: Some(receiver),
                    arguments,
                    ..
                } => {
                    let shared = method.declaring_type.clone();
                    let instance = arguments.iter().find_map(|argument| {
                        let SemanticExpressionKind::Local { id, .. } = &argument.kind else {
                            return None;
                        };
                        if !closed.contains_key(id) {
                            return None;
                        }
                        match &argument.ty {
                            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                            _ => None,
                        }
                    });
                    if Self::shared(&shared)
                        && let Some(instance) = instance
                    {
                        let mut rewritten = (*node).clone();
                        if let SemanticExpressionKind::Call {
                            method: rewritten_method,
                            receiver: rewritten_receiver,
                            parameter_types,
                            ..
                        } = &mut rewritten.kind
                        {
                            *rewritten_receiver = Some(Self::closed_static(receiver, &instance));
                            if let Some(rewritten_method) = rewritten_method {
                                rewritten_method.declaring_type = Self::closed(&shared, &instance);
                            }
                            *parameter_types = Arc::from(Vec::<TypeConstraint>::new());
                        }
                        return Arc::new(rewritten);
                    }
                    node
                }
                _ => node,
            },
            none,
        ))
    }
}

fn local_id(expression: &SemanticExpression) -> i32 {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => unreachable!("checked by caller"),
    }
}

impl StructuredFullySharedLocalPass {
    /// <summary>实例从静态取值来（<c>EqualityComparer&lt;T&gt;.Default</c>）：类型上的实参一起闭合。</summary>
    fn closed_static(
        receiver: &Arc<SemanticExpression>,
        instance: &TypeKey,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Call {
            method: Some(method),
            receiver: None,
            ..
        } = &receiver.kind
            && Self::shared(&method.declaring_type)
        {
            let mut getter = (**receiver).clone();
            if let SemanticExpressionKind::Call {
                method: rewritten_method,
                ..
            } = &mut getter.kind
                && let Some(rewritten_method) = rewritten_method
            {
                rewritten_method.declaring_type = Self::closed(&method.declaring_type, instance);
            }
            return Arc::new(getter);
        }
        receiver.clone()
    }

    /// <summary>类型的唯一实参还是共享的那份：占位，或发射成 object 的引用共享。</summary>
    fn shared(ty: &TypeKey) -> bool {
        match ty.generic_arguments.as_ref() {
            [argument] => {
                Self::is_placeholder(argument)
                    || (argument.namespace.as_ref() == "System"
                        && argument.name.as_ref() == "Object")
            }
            [] => ty.name.ends_with("`1"),
            _ => false,
        }
    }

    /// C# `Closed`。
    fn closed(shared: &TypeKey, instance: &TypeKey) -> TypeKey {
        let mut closed = shared.clone();
        closed.generic_arguments = Arc::from(vec![instance.clone()]);
        closed
    }

    /// C# `Mentions(TypeConstraint)`。
    fn mentions_type(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => Self::mentions_key(key),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Self::mentions_key(key),
            _ => false,
        }
    }

    /// C# `Mentions(TypeKey)`。
    fn mentions_key(key: &TypeKey) -> bool {
        Self::is_placeholder(key)
            || key
                .generic_arguments
                .iter()
                .any(|argument| Self::mentions_key(argument))
    }

    /// C# `IsPlaceholder`。
    fn is_placeholder(key: &TypeKey) -> bool {
        key.name.as_ref() == ANY_TYPE_NAME || FactDbSemanticAdapters::is_bare_type_parameter(key)
    }

    /// C# `Substitute(TypeConstraint, TypeKey)`。
    fn substitute_type(ty: &TypeConstraint, stated: &TypeKey) -> TypeConstraint {
        match ty {
            TypeConstraint::ManagedValue { ty: key, evidence } => TypeConstraint::ManagedValue {
                ty: Self::substitute_key(key, stated),
                evidence: evidence.clone(),
            },
            TypeConstraint::ManagedReference {
                ty: Some(key),
                evidence,
            } => TypeConstraint::ManagedReference {
                ty: Some(Self::substitute_key(key, stated)),
                evidence: evidence.clone(),
            },
            _ => ty.clone(),
        }
    }

    /// C# `Substitute(TypeKey, TypeKey)`。
    fn substitute_key(key: &TypeKey, stated: &TypeKey) -> TypeKey {
        if Self::is_placeholder(key) {
            return stated.clone();
        }
        if key.generic_arguments.is_empty() {
            return key.clone();
        }
        let mut substituted = key.clone();
        substituted.generic_arguments = Arc::from(
            key.generic_arguments
                .iter()
                .map(|argument| Self::substitute_key(argument, stated))
                .collect::<Vec<_>>(),
        );
        substituted
    }
}
