//! Port of `Khymics.Decompiler/Structuring/StructuredByRefDirectionPass.cs` (57 lines):
//! 调用处 byref 实参的方向（<c>ref</c> / <c>out</c> / <c>in</c>）按被调方法 metadata 的形参属性定（PARAM_ATTRIBUTE_OUT / IN）。
//! 共享泛型实例化的调用点签名里常常没有 byref（<c>TryGetData&lt;object&gt;</c> 的 <c>Il2CppObject**</c>），实参是字段 / 栈槽地址时
//! 各趟只能先标成 ref：<c>data.TryGetData&lt;List&lt;int&gt;&gt;("…", ref ids)</c>，而声明是 <c>out T data</c>——ref 要求实参先有确定值，
//! 局部就多出一句 <c>List&lt;int&gt; ids = default(List&lt;int&gt;);</c>，读法也和源码不同；<c>in</c> 形参写成 <c>ref</c> 编译不过。
//! 只改已经是 byref 的形参的方向；查不到签名、元数对不上的不动。判据只用 metadata 的形参属性。
//!
//! NOTE(port): C# 的 `context.FieldLookup is IMethodReturnTypeLookup` 向下转型在 Rust 里以
//! 显式槽位承载（`with_lookups`，默认 `None`），找不到槽位等价于转型失败。

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind, TypeConstraint};

use crate::semantics::semantic_resolvers::IMethodReturnTypeLookup;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredByRefDirectionPass : IStructuredResugaringPass`。
pub struct StructuredByRefDirectionPass {
    lookup: Option<Arc<dyn IMethodReturnTypeLookup + Send + Sync>>,
}

impl Default for StructuredByRefDirectionPass {
    fn default() -> Self {
        Self::new()
    }
}

impl StructuredByRefDirectionPass {
    pub fn new() -> Self {
        Self { lookup: None }
    }

    /// 槽位装配：C# 从 `context.FieldLookup` 向下转型取 `IMethodReturnTypeLookup` 的面。
    pub fn with_lookups(
        mut self,
        lookup: Option<Arc<dyn IMethodReturnTypeLookup + Send + Sync>>,
    ) -> Self {
        self.lookup = lookup;
        self
    }
}

impl IStructuredResugaringPass for StructuredByRefDirectionPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let lookup_face = self.lookup.clone().or_else(|| context.return_types.clone());
        let Some(lookup) = lookup_face.as_ref() else {
            return body;
        };
        if !StructuredExpressionWalk::all(&body)
            .iter()
            .any(|expression| Self::is_by_ref_call(expression))
        {
            return body;
        }
        let lookup: &dyn IMethodReturnTypeLookup = lookup.as_ref();
        let none: Option<
            &fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement,
        > = None;
        Box::new(StructuredExpressionMap::map_block(
            &body,
            &|expression: Arc<SemanticExpression>| Self::synchronize(expression, lookup),
            none,
        ))
    }
}

impl StructuredByRefDirectionPass {
    /// C# `IsByRefCall`。
    fn is_by_ref_call(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Call { method: Some(_), parameter_types, .. }
                if !parameter_types.is_empty()
                    && parameter_types
                        .iter()
                        .any(|ty| matches!(ty, TypeConstraint::ManagedByRef { .. }))
        )
    }

    /// C# `Synchronize`。
    fn synchronize(
        expression: Arc<SemanticExpression>,
        lookup: &dyn IMethodReturnTypeLookup,
    ) -> Arc<SemanticExpression> {
        if !Self::is_by_ref_call(&expression) {
            return expression;
        }
        let (method, parameter_types) = match &expression.kind {
            SemanticExpressionKind::Call {
                method: Some(method),
                parameter_types,
                ..
            } => (method.clone(), parameter_types.clone()),
            _ => return expression,
        };
        let Some(declared) = lookup.method_parameter_types(&method) else {
            return expression;
        };
        if declared.len() != parameter_types.len() {
            return expression;
        }

        let mut builder: Option<Vec<TypeConstraint>> = None;
        for index in 0..declared.len() {
            if let (
                TypeConstraint::ManagedByRef {
                    direction: current_direction,
                    ..
                },
                TypeConstraint::ManagedByRef { direction, .. },
            ) = (&parameter_types[index], &declared[index])
                && current_direction != direction
            {
                let builder = builder.get_or_insert_with(|| parameter_types.to_vec());
                let mut updated = parameter_types[index].clone();
                if let TypeConstraint::ManagedByRef {
                    direction: slot, ..
                } = &mut updated
                {
                    *slot = *direction;
                }
                builder[index] = updated;
            }
        }

        match builder {
            None => expression,
            Some(builder) => {
                let mut rewritten = (*expression).clone();
                if let SemanticExpressionKind::Call {
                    parameter_types, ..
                } = &mut rewritten.kind
                {
                    *parameter_types = Arc::from(builder);
                }
                Arc::new(rewritten)
            }
        }
    }
}
