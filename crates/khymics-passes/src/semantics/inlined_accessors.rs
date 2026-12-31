//! Port of `Khymics.Decompiler/Semantics/InlinedAccessors.cs`.
//!
//! NOTE(port): the `StructuredMethod` overload of
//! `TransformingSetterTemplate` is structuring-bound and stays deferred;
//! everything else here is ported.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticAbi, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

/// 内联访问器折回前的两道闸，事实来自 metadata 与访问器自己的机器码。
pub trait IInlinedAccessorPolicy: Send + Sync {
    /// 在 `context` 类型的方法体里写 `receiver.field` 能否编译；查不到事实时为 false。
    fn can_access_field_directly(
        &self,
        field: &FieldKey,
        context: &TypeKey,
        receiver_type: Option<&TypeConstraint>,
    ) -> bool;

    /// 访问器本体核验为单次实例字段读（`setter` 时为单次写入形参）。
    fn is_trivial_accessor(&self, accessor: &MethodKey, field: &FieldKey, setter: bool) -> bool;

    /// 按本体在 `field` 的声明类型上找唯一同型访问器；做不了本体核验时为 null。
    fn find_trivial_accessor(
        &self,
        _field: &FieldKey,
        _is_static: bool,
        _setter: bool,
    ) -> Option<MethodKey> {
        None
    }

    /// 静态取值器（转换运算符）；没有、或做不了本体核验时为 null。
    fn find_parameter_getter(&self, _field: &FieldKey) -> Option<MethodKey> {
        None
    }

    /// 单字段结构体的恒等静态工厂；没有、或做不了本体核验时为 null。
    fn find_wrapping_factory(&self, _field: &FieldKey) -> Option<MethodKey> {
        None
    }

    /// 在 `context` 里调 `callee` 能否编译；查不到事实时为 true。
    fn can_call_directly(
        &self,
        _callee: &MethodKey,
        _context: &TypeKey,
        _receiver_type: Option<&TypeConstraint>,
    ) -> bool {
        true
    }

    /// 调不到的 `callee` 经可达转发方法转来的候选；没有时为 null。
    fn find_forwarder(
        &self,
        _callee: &MethodKey,
        _callee_is_static: bool,
        _arguments: i32,
        _return_type: &TypeConstraint,
        _dispatch: CallDispatch,
        _context: &TypeKey,
    ) -> Option<InlinedForwarder> {
        None
    }

    /// 纯变换单参 setter 候选（`this.f = F(value); return;`）。
    fn find_transforming_setters(
        &self,
        _field: &FieldKey,
        _is_static: bool,
        _context: &TypeKey,
    ) -> Vec<InlinedTransformingSetter> {
        Vec::new()
    }

    /// C# 的适配器同时实现 `IMethodReturnTypeLookup`，调用方按它取形参类型；
    /// Rust 里以默认方法承接（适配器未实现时为 None，等价于 C# 的类型测试失败）。
    fn method_parameter_types(&self, _method: &MethodKey) -> Option<Arc<[TypeConstraint]>> {
        None
    }

    /// 同名更短重载与其固定尾部实参。
    fn find_short_overloads(
        &self,
        _callee: &MethodKey,
        _callee_is_static: bool,
        _arguments: i32,
        _context: &TypeKey,
    ) -> Vec<InlinedOverload> {
        Vec::new()
    }
}

/// 经本体核验的单字段纯变换 setter：`this.f = ValueTemplate(param0)`。
#[derive(Clone, Debug)]
pub struct InlinedTransformingSetter {
    pub method: MethodKey,
    pub value_template: Arc<SemanticExpression>,
    pub parameter_type: TypeConstraint,
}

/// 较短的重载、它补上的固定尾部实参，以及它自己各形参的类型。
#[derive(Clone, Debug)]
pub struct InlinedOverload {
    pub method: MethodKey,
    pub parameters: i32,
    pub tail: Arc<[SemanticExpression]>,
    pub parameter_types: Arc<[TypeConstraint]>,
}

/// 转发方法与它各形参的来处：`sources[j]` 是转发方法第 j 个形参在被调调用里的位置
/// （-1 是被调方法的接收者，0 起是被调方法的实参）。
#[derive(Clone, Debug)]
pub struct InlinedForwarder {
    pub method: MethodKey,
    pub is_static: bool,
    pub sources: Arc<[i32]>,
}

/// 内联访问器折叠的共同闸门（C# `InlinedAccessorGate`）。
pub struct InlinedAccessorGate;

impl InlinedAccessorGate {
    #[allow(clippy::too_many_arguments)]
    pub fn should_resugar(
        field: &FieldKey,
        receiver: Option<&SemanticExpression>,
        accessor: &MethodKey,
        current: &MethodKey,
        lookup: Option<&dyn IInlinedAccessorPolicy>,
        setter: bool,
        curated: bool,
    ) -> bool {
        // 声明类型自己（泛型定义相同即可）里，任何访问级别的字段都能直接写。
        if TypeKey::same_definition(&field.declaring_type, &current.declaring_type) {
            return false;
        }
        let Some(policy) = lookup else {
            return true;
        };
        if policy.can_access_field_directly(
            field,
            &current.declaring_type,
            receiver.map(|receiver| &receiver.ty),
        ) {
            return false;
        }
        curated || policy.is_trivial_accessor(accessor, field, setter)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn find_verified(
        field: &FieldKey,
        receiver: Option<&SemanticExpression>,
        current: &MethodKey,
        lookup: Option<&dyn IInlinedAccessorPolicy>,
        is_static: bool,
        setter: bool,
    ) -> Option<MethodKey> {
        if TypeKey::same_definition(&field.declaring_type, &current.declaring_type) {
            return None;
        }
        let policy = lookup?;
        if policy.can_access_field_directly(
            field,
            &current.declaring_type,
            receiver.map(|receiver| &receiver.ty),
        ) {
            return None;
        }
        let found = policy.find_trivial_accessor(field, is_static, setter)?;
        if Self::calls_itself(&found, current, receiver) {
            None
        } else {
            Some(found)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn find_transforming_setters(
        field: &FieldKey,
        receiver: Option<&SemanticExpression>,
        current: &MethodKey,
        lookup: Option<&dyn IInlinedAccessorPolicy>,
        is_static: bool,
    ) -> Vec<InlinedTransformingSetter> {
        if TypeKey::same_definition(&field.declaring_type, &current.declaring_type) {
            return Vec::new();
        }
        let Some(policy) = lookup else {
            return Vec::new();
        };
        if policy.can_access_field_directly(
            field,
            &current.declaring_type,
            receiver.map(|receiver| &receiver.ty),
        ) {
            return Vec::new();
        }
        policy
            .find_transforming_setters(field, is_static, &current.declaring_type)
            .into_iter()
            .filter(|candidate| !Self::calls_itself(&candidate.method, current, receiver))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn find_parameter_accessor(
        field: &FieldKey,
        receiver: Option<&SemanticExpression>,
        current: &MethodKey,
        lookup: Option<&dyn IInlinedAccessorPolicy>,
        factory: bool,
    ) -> Option<MethodKey> {
        if TypeKey::same_definition(&field.declaring_type, &current.declaring_type) {
            return None;
        }
        let policy = lookup?;
        if policy.can_access_field_directly(
            field,
            &current.declaring_type,
            receiver.map(|receiver| &receiver.ty),
        ) {
            return None;
        }
        let found = if factory {
            policy.find_wrapping_factory(field)
        } else {
            policy.find_parameter_getter(field)
        }?;
        if InlinedAccessorBodies::same_method(&found, current)
            || !policy.can_call_directly(&found, &current.declaring_type, None)
        {
            None
        } else {
            Some(found)
        }
    }

    /// 折回成的调用会不会就是当前方法自己（同方法，或同名而接收者是 this）。
    pub fn calls_itself(
        accessor: &MethodKey,
        current: &MethodKey,
        receiver: Option<&SemanticExpression>,
    ) -> bool {
        InlinedAccessorBodies::same_method(accessor, current)
            || (accessor.name == current.name
                && matches!(
                    receiver.map(|receiver| &receiver.kind),
                    Some(SemanticExpressionKind::Parameter { index, .. }) if *index < 0
                ))
    }
}

/// 内联访问器折回的读在机器码里只是一次字段读（C# `InlinedAccessorPurity`）。
pub struct InlinedAccessorPurity;

impl InlinedAccessorPurity {
    pub fn is_pure_load_call(call: &SemanticExpression) -> bool {
        matches!(&call.kind, SemanticExpressionKind::Call {
            inlined_accessor: InlinedAccessorKind::Getter,
            receiver: Some(_),
            arguments,
            structure_return: None,
            ..
        } if arguments.is_empty())
    }

    pub fn is_pure_load(expression: &SemanticExpression) -> bool {
        matches!(expression.kind, SemanticExpressionKind::Call { .. })
            && Self::is_pure_load_call(expression)
    }

    /// 折回的静态访问器读同样只是一次静态字段读（没有接收者）。
    pub fn is_pure_static_load(call: &SemanticExpression) -> bool {
        matches!(
            &call.kind,
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                receiver: None,
                ..
            }
        )
    }
}

/// 访问器本体的形状核验（C# `InlinedAccessorBodies`）。
pub struct InlinedAccessorBodies;

impl InlinedAccessorBodies {
    /// 本体只剩一句 `return this.f`（跳转、ABI 占位不算语句）。
    pub fn is_trivial_getter(body: &SemanticMethod, field_name: &str) -> bool {
        if body.is_static || field_name.is_empty() {
            return false;
        }
        let mut returned: Option<Arc<SemanticExpression>> = None;
        for statement in Self::statements(body) {
            if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind
                && returned.is_none()
            {
                returned = Some(value.clone());
                continue;
            }
            return false;
        }
        returned.is_some_and(|returned| {
            let loaded = Self::peel_conversions(returned);
            Self::is_this_field(&loaded, field_name) || Self::is_unnamed_this_load(&loaded)
        })
    }

    /// 本体恰好一句 `this.f = value` 加 `return`（链式 setter 返回 this 也认）。
    pub fn is_trivial_setter(body: &SemanticMethod, field_name: &str) -> bool {
        if body.is_static || field_name.is_empty() {
            return false;
        }
        let mut stored = false;
        for statement in Self::statements(body) {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if !stored
                        && Self::is_this_field(target, field_name)
                        && matches!(
                            &Self::peel_conversions(value.clone()).kind,
                            SemanticExpressionKind::Parameter { index: 0, .. }
                        ) =>
                {
                    stored = true;
                }
                SemanticStatementKind::Return { value: None } => {}
                SemanticStatementKind::Return { value: Some(value) }
                    if stored
                        && matches!(&value.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0) =>
                    {}
                _ => return false,
            }
        }
        stored
    }

    /// 本体恰好一句 `return this.f`（静态：`return T.f`）时读的那个字段。
    pub fn trivial_getter_field(body: &SemanticMethod) -> Option<FieldKey> {
        let mut returned: Option<Arc<SemanticExpression>> = None;
        for statement in Self::statements(body) {
            if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind
                && returned.is_none()
            {
                returned = Some(value.clone());
                continue;
            }
            return None;
        }
        returned.and_then(|returned| Self::own_field(body, &Self::peel_conversions(returned)))
    }

    /// 静态本体恰好一句 `return p0.f` 时读的那个字段。
    pub fn parameter_getter_field(body: &SemanticMethod) -> Option<FieldKey> {
        if !body.is_static {
            return None;
        }
        let statements = Self::statements(body);
        if statements.len() != 1 {
            return None;
        }
        let SemanticStatementKind::Return { value: Some(value) } = &statements[0].kind else {
            return None;
        };
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &Self::peel_conversions(value.clone()).kind
        else {
            return None;
        };
        if matches!(
            &Self::peel_conversions(receiver.clone()).kind,
            SemanticExpressionKind::Parameter { index: 0, .. }
        ) {
            Some(key.clone())
        } else {
            None
        }
    }

    /// 静态本体恰好一句原样返回自己的形参（单字段结构体工厂）。
    pub fn returns_its_parameter(body: &SemanticMethod) -> bool {
        if !body.is_static {
            return false;
        }
        let statements = Self::statements(body);
        statements.len() == 1
            && matches!(&statements[0].kind, SemanticStatementKind::Return { value: Some(value) }
                if matches!(&Self::peel_conversions(value.clone()).kind,
                    SemanticExpressionKind::Parameter { index: 0, .. }))
    }

    /// 本体恰好一句 `this.f = value`（静态：`T.f = value`）加 `return` 时写的字段。
    pub fn trivial_setter_field(body: &SemanticMethod) -> Option<FieldKey> {
        let mut stored: Option<FieldKey> = None;
        for statement in Self::statements(body) {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if stored.is_none()
                        && Self::own_field(body, target).is_some()
                        && matches!(
                            &Self::peel_conversions(value.clone()).kind,
                            SemanticExpressionKind::Parameter { index: 0, .. }
                        ) =>
                {
                    stored = Self::own_field(body, target);
                }
                SemanticStatementKind::Return { value: None } => {}
                SemanticStatementKind::Return { value: Some(value) }
                    if stored.is_some()
                        && matches!(&value.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0) =>
                    {}
                _ => return None,
            }
        }
        stored
    }

    /// 从单参 setter 提升体抽取纯变换模板 `this.f = F(param0)`。
    pub fn transforming_setter_template(
        body: &SemanticMethod,
        field_name: &str,
    ) -> Option<Arc<SemanticExpression>> {
        if field_name.is_empty() {
            return None;
        }
        Self::extract_transforming_setter_template(
            &Self::statements(body),
            body.is_static,
            field_name,
        )
    }

    fn extract_transforming_setter_template(
        statements: &[SemanticStatement],
        is_static: bool,
        field_name: &str,
    ) -> Option<Arc<SemanticExpression>> {
        let mut locals: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let mut stored: Option<Arc<SemanticExpression>> = None;
        for statement in statements {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if !locals.contains_key(id)) =>
                {
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!()
                    };
                    let expanded = Self::expand_setter_expression(
                        value,
                        &locals,
                        is_static,
                        field_name,
                        stored.as_deref(),
                    );
                    locals.insert(*id, expanded);
                }
                SemanticStatementKind::Assign { target, value }
                    if Self::own_field_at(is_static, target)
                        .is_some_and(|written| written.name.as_ref() == field_name) =>
                {
                    // 前一次同字段写若是无副作用值，允许被当前写覆盖。
                    if stored
                        .as_ref()
                        .is_some_and(|stored| !Self::is_pure_overwritable_value(stored))
                    {
                        return None;
                    }
                    stored = Some(Self::expand_setter_expression(
                        value,
                        &locals,
                        is_static,
                        field_name,
                        stored.as_deref(),
                    ));
                }
                SemanticStatementKind::Return { value: None } => {}
                SemanticStatementKind::Return { value: Some(value) }
                    if stored.is_some()
                        && matches!(&value.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0) =>
                    {}
                _ => return None,
            }
        }
        let stored = stored?;
        if matches!(
            &Self::peel_conversions(stored.clone()).kind,
            SemanticExpressionKind::Parameter { index: 0, .. }
        ) {
            return None;
        }
        let mut param_uses = 0;
        for node in SemanticExpressionWalk::all(Some(&stored)) {
            match &node.kind {
                SemanticExpressionKind::Parameter { index: 0, .. } => param_uses += 1,
                SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Unknown { .. } => return None,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("load.") || name.starts_with("store.") =>
                {
                    return None;
                }
                _ => {}
            }
        }
        if param_uses == 1 { Some(stored) } else { None }
    }

    fn expand_setter_expression(
        expression: &Arc<SemanticExpression>,
        locals: &IndexMap<i32, Arc<SemanticExpression>>,
        is_static: bool,
        field_name: &str,
        current_field_value: Option<&SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        SemanticExpressionRewrite::expression(
            expression.clone(),
            &|node: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && let Some(bound) = locals.get(id)
                {
                    return bound.clone();
                }
                if let Some(current_field_value) = current_field_value
                    && Self::own_field_at(is_static, &node)
                        .is_some_and(|read| read.name.as_ref() == field_name)
                {
                    return Arc::new(current_field_value.clone());
                }
                node
            },
            true,
        )
    }

    fn is_pure_overwritable_value(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .all(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Unary { .. }
                        | SemanticExpressionKind::Binary { .. }
                        | SemanticExpressionKind::Field { .. }
                )
            })
    }

    /// 调用点字段赋值的右值与 setter 模板结构合一，抽出绑到 `Parameter(0)` 的原始实参。
    pub fn try_unify_parameter_template(
        template: &Arc<SemanticExpression>,
        actual: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut bound: Option<Arc<SemanticExpression>> = None;
        if Self::match_template(template, actual, &mut bound) {
            bound
        } else {
            None
        }
    }

    fn match_template(
        pattern: &Arc<SemanticExpression>,
        candidate: &Arc<SemanticExpression>,
        bound: &mut Option<Arc<SemanticExpression>>,
    ) -> bool {
        let peeled_pattern = Self::peel_conversions(pattern.clone());
        let p = match &peeled_pattern.kind {
            SemanticExpressionKind::AddressOf { target } => Self::peel_conversions(target.clone()),
            _ => peeled_pattern,
        };
        let peeled_candidate = Self::peel_conversions(candidate.clone());
        let a = match &peeled_candidate.kind {
            SemanticExpressionKind::AddressOf { target } => Self::peel_conversions(target.clone()),
            _ => peeled_candidate,
        };
        if matches!(&p.kind, SemanticExpressionKind::Parameter { index: 0, .. }) {
            if bound.is_some() {
                return false;
            }
            *bound = Some(a);
            return true;
        }
        match (&p.kind, &a.kind) {
            (
                SemanticExpressionKind::Call {
                    method: p_method,
                    display_name: p_name,
                    receiver: p_receiver,
                    arguments: p_args,
                    dispatch: p_dispatch,
                    ..
                },
                SemanticExpressionKind::Call {
                    method: a_method,
                    display_name: a_name,
                    receiver: a_receiver,
                    arguments: a_args,
                    dispatch: a_dispatch,
                    ..
                },
            ) => {
                if p_dispatch != a_dispatch
                    || p_args.len() != a_args.len()
                    || p_receiver.is_none() != a_receiver.is_none()
                    || !Self::same_call_target(p_method, p_name, a_method, a_name)
                {
                    return false;
                }
                if let (Some(p_receiver), Some(a_receiver)) = (p_receiver, a_receiver)
                    && !Self::match_template(p_receiver, a_receiver, bound)
                {
                    return false;
                }
                p_args.iter().zip(a_args.iter()).all(|(p_arg, a_arg)| {
                    Self::match_template(&Arc::new(p_arg.clone()), &Arc::new(a_arg.clone()), bound)
                })
            }
            (
                SemanticExpressionKind::Binary {
                    operator: p_op,
                    left: p_left,
                    right: p_right,
                },
                SemanticExpressionKind::Binary {
                    operator: a_op,
                    left: a_left,
                    right: a_right,
                },
            ) => {
                p_op == a_op
                    && Self::match_template(p_left, a_left, bound)
                    && Self::match_template(p_right, a_right, bound)
            }
            (
                SemanticExpressionKind::Unary {
                    operator: p_op,
                    operand: p_operand,
                },
                SemanticExpressionKind::Unary {
                    operator: a_op,
                    operand: a_operand,
                },
            ) => p_op == a_op && Self::match_template(p_operand, a_operand, bound),
            (
                SemanticExpressionKind::Field {
                    key: p_key,
                    receiver: p_receiver,
                    is_static: p_static,
                },
                SemanticExpressionKind::Field {
                    key: a_key,
                    receiver: a_receiver,
                    is_static: a_static,
                },
            ) => {
                if p_static != a_static
                    || !FieldKey::same_definition(p_key, a_key)
                    || p_receiver.is_none() != a_receiver.is_none()
                {
                    return false;
                }
                match (p_receiver, a_receiver) {
                    (None, None) => true,
                    (Some(p_receiver), Some(a_receiver)) => {
                        Self::match_template(p_receiver, a_receiver, bound)
                    }
                    _ => false,
                }
            }
            (
                SemanticExpressionKind::NewObject {
                    object_type: p_type,
                    arguments: p_args,
                    ..
                },
                SemanticExpressionKind::NewObject {
                    object_type: a_type,
                    arguments: a_args,
                    ..
                },
            ) => {
                TypeKey::same_definition(p_type, a_type)
                    && p_args.len() == a_args.len()
                    && p_args.iter().zip(a_args.iter()).all(|(p_arg, a_arg)| {
                        Self::match_template(
                            &Arc::new(p_arg.clone()),
                            &Arc::new(a_arg.clone()),
                            bound,
                        )
                    })
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: p_name,
                    arguments: p_args,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: a_name,
                    arguments: a_args,
                    ..
                },
            ) => {
                p_name == a_name
                    && p_args.len() == a_args.len()
                    && p_args.iter().zip(a_args.iter()).all(|(p_arg, a_arg)| {
                        Self::match_template(
                            &Arc::new(p_arg.clone()),
                            &Arc::new(a_arg.clone()),
                            bound,
                        )
                    })
            }
            (
                SemanticExpressionKind::Constant { value: p_value, .. },
                SemanticExpressionKind::Constant { value: a_value, .. },
            ) => Self::constants_equal(p_value, a_value),
            _ => false,
        }
    }

    fn same_call_target(
        left_method: &Option<MethodKey>,
        left_name: &str,
        right_method: &Option<MethodKey>,
        right_name: &str,
    ) -> bool {
        match (left_method, right_method) {
            (Some(left), Some(right)) => Self::same_method(left, right),
            _ => left_name == right_name,
        }
    }

    fn constants_equal(left: &ConstValue, right: &ConstValue) -> bool {
        if left == right {
            return true;
        }
        if let (Some(li), Some(ri)) = (
            SemanticConstants::try_int64_value(left),
            SemanticConstants::try_int64_value(right),
        ) {
            return li == ri;
        }
        match (left, right) {
            (ConstValue::F32(lf), ConstValue::F32(rf)) => lf.to_bits() == rf.to_bits(),
            (ConstValue::F64(ld), ConstValue::F64(rd)) => ld.to_bits() == rd.to_bits(),
            _ => false,
        }
    }

    /// 本体恰好一句把自己的形参原样转给 `callee` 的调用时，各形参在那次调用里的位置。
    pub fn forwarded_sources(
        body: &SemanticMethod,
        callee: &MethodKey,
        callee_is_static: bool,
        parameters: i32,
        dispatch: Option<CallDispatch>,
    ) -> Option<Arc<[i32]>> {
        let forwarded = Self::forwarded_call(body)?;
        let SemanticExpressionKind::Call {
            method: Some(target),
            receiver,
            arguments,
            dispatch: actual_dispatch,
            structure_return,
            ..
        } = &forwarded.kind
        else {
            return None;
        };
        if structure_return.is_some()
            || dispatch.is_some_and(|required| required != *actual_dispatch)
            || !Self::same_method(target, callee)
            || receiver.is_none() != callee_is_static
            || (!body.is_static
                && !matches!(receiver.as_deref().map(|r| &r.kind),
                    Some(SemanticExpressionKind::Parameter { index, .. }) if *index < 0))
        {
            return None;
        }
        let mut sources = vec![i32::MIN; parameters.max(0) as usize];
        let claim =
            |value: &Arc<SemanticExpression>, position: i32, sources: &mut Vec<i32>| -> bool {
                let SemanticExpressionKind::Parameter { index, .. } =
                    &Self::peel_conversions(value.clone()).kind
                else {
                    return false;
                };
                if *index < 0 {
                    return position < 0;
                }
                if *index >= parameters || sources[*index as usize] != i32::MIN {
                    return false;
                }
                sources[*index as usize] = position;
                true
            };
        if let Some(receiver) = receiver
            && !claim(receiver, -1, &mut sources)
        {
            return None;
        }
        for (index, argument) in arguments.iter().enumerate() {
            if !claim(&Arc::new(argument.clone()), index as i32, &mut sources) {
                return None;
            }
        }
        if sources.iter().all(|source| *source != i32::MIN) {
            Some(Arc::from(sources))
        } else {
            None
        }
    }

    fn forwarded_call(body: &SemanticMethod) -> Option<Arc<SemanticExpression>> {
        let mut forwarded: Option<Arc<SemanticExpression>> = None;
        for statement in Self::statements(body) {
            match &statement.kind {
                SemanticStatementKind::Return { value: Some(value) }
                    if forwarded.is_none()
                        && matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
                {
                    forwarded = Some(value.clone());
                }
                SemanticStatementKind::Expression { value }
                    if forwarded.is_none()
                        && matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
                {
                    forwarded = Some(value.clone());
                }
                SemanticStatementKind::Return { value: None } => {}
                _ => return None,
            }
        }
        forwarded
    }

    /// 本体恰好一句转给 `callee` 的调用、头 `parameters` 个实参正是自己的形参、其余都是固定值时，那几个固定值。
    pub fn overload_tail(
        body: &SemanticMethod,
        callee: &MethodKey,
        callee_is_static: bool,
        parameters: i32,
    ) -> Option<Arc<[SemanticExpression]>> {
        let mut forwarded: Option<Arc<SemanticExpression>> = None;
        let mut held: IndexMap<i32, (Arc<SemanticExpression>, i32)> = IndexMap::new();
        for statement in Self::statements(body) {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if forwarded.is_none()
                        && matches!(&target.kind, SemanticExpressionKind::Local { .. })
                        && Self::is_fixed_value(value) =>
                {
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!()
                    };
                    if held.contains_key(id) {
                        return None;
                    }
                    let order = held.len() as i32;
                    held.insert(*id, (value.clone(), order));
                }
                SemanticStatementKind::Return { value: Some(value) }
                    if forwarded.is_none()
                        && matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
                {
                    forwarded = Some(value.clone());
                }
                SemanticStatementKind::Expression { value }
                    if forwarded.is_none()
                        && matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
                {
                    forwarded = Some(value.clone());
                }
                SemanticStatementKind::Return { value: None } => {}
                _ => return None,
            }
        }
        let forwarded = forwarded?;
        let SemanticExpressionKind::Call {
            method: Some(target),
            receiver,
            arguments,
            structure_return,
            ..
        } = &forwarded.kind
        else {
            return None;
        };
        if structure_return.is_some()
            || !Self::same_method(target, callee)
            || receiver.is_none() != callee_is_static
            || (!callee_is_static
                && !matches!(receiver.as_deref().map(|r| &r.kind),
                    Some(SemanticExpressionKind::Parameter { index, .. }) if *index < 0))
            || (arguments.len() as i32) <= parameters
        {
            return None;
        }
        for index in 0..parameters.max(0) as usize {
            let SemanticExpressionKind::Parameter { index: source, .. } =
                &Self::peel_conversions(Arc::new(arguments[index].clone())).kind
            else {
                return None;
            };
            if *source != index as i32 {
                return None;
            }
        }
        let mut tail: Vec<SemanticExpression> = Vec::new();
        let mut effected = -1i32;
        for argument in arguments.iter().skip(parameters.max(0) as usize) {
            let mut value = Arc::new(argument.clone());
            if let SemanticExpressionKind::Local { id, .. } =
                &Self::peel_conversions(value.clone()).kind
                && let Some((known, order)) = held.shift_remove(id)
            {
                if matches!(
                    known.kind,
                    SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
                ) {
                    if order < effected {
                        return None;
                    }
                    effected = order;
                }
                value = known;
            }
            if !Self::is_fixed_value(&value) {
                return None;
            }
            tail.push((*value).clone());
        }
        if held.is_empty() {
            Some(Arc::from(tail))
        } else {
            None
        }
    }

    /// 不依赖任何形参与局部的值：常量、无参静态调用、静态字段、实参都是固定值的分配。
    fn is_fixed_value(value: &Arc<SemanticExpression>) -> bool {
        match &Self::peel_conversions(value.clone()).kind {
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Call {
                receiver: None,
                arguments,
                ..
            } => arguments.is_empty(),
            SemanticExpressionKind::Field {
                is_static: true, ..
            } => true,
            SemanticExpressionKind::NewObject { arguments, .. } => arguments
                .iter()
                .all(|argument| Self::is_fixed_value(&Arc::new(argument.clone()))),
            _ => false,
        }
    }

    /// 同一个方法（同一实例化）：两边都有 token 时按 token、名字与程序集认，否则按名字与类型定义。
    pub fn same_method(left: &MethodKey, right: &MethodKey) -> bool {
        left.name == right.name
            && (match (left.token, right.token) {
                (Some(first), Some(second)) => {
                    first == second
                        && Self::same_assembly(
                            left.declaring_type.assembly.as_ref(),
                            right.declaring_type.assembly.as_ref(),
                        )
                }
                _ => TypeKey::same_definition(&left.declaring_type, &right.declaring_type),
            })
            && left.generic_arguments[..] == right.generic_arguments[..]
    }

    fn same_assembly(left: &str, right: &str) -> bool {
        left.is_empty()
            || right.is_empty()
            || Self::strip_dll(left).eq_ignore_ascii_case(Self::strip_dll(right))
    }

    fn strip_dll(name: &str) -> &str {
        name.strip_suffix(".dll").unwrap_or(name)
    }

    fn own_field(body: &SemanticMethod, expression: &SemanticExpression) -> Option<FieldKey> {
        Self::own_field_at(body.is_static, expression)
    }

    fn own_field_at(is_static: bool, expression: &SemanticExpression) -> Option<FieldKey> {
        match &expression.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } if !is_static
                && matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0) =>
            {
                Some(key.clone())
            }
            SemanticExpressionKind::Field {
                key,
                receiver: None,
                is_static: true,
            } if is_static => Some(key.clone()),
            _ => None,
        }
    }

    /// 判定语句集：可达块、去掉跳转与 ABI 占位、再去掉只写不读的值类型局部上的字段写。
    fn statements(body: &SemanticMethod) -> Vec<SemanticStatement> {
        let reachable = SemanticReachability::statement_reachable(body);
        let mut statements: Vec<SemanticStatement> = body
            .blocks
            .iter()
            .filter(|block| reachable.contains(&block.id))
            .flat_map(|block| block.statements.iter())
            .filter(|statement| {
                !matches!(statement.kind, SemanticStatementKind::Branch { .. })
                    && !SemanticAbi::is_placeholder_statement(statement)
            })
            .cloned()
            .collect();
        let unread = Self::write_only_value_locals(&statements);
        if !unread.is_empty() {
            statements.retain(|statement| !Self::is_write_only_field_store(statement, &unread));
        }
        statements
    }

    /// 只写不读的值类型局部（sret 槽上重叠写剩下的字段）。
    fn write_only_value_locals(statements: &[SemanticStatement]) -> IndexSet<i32> {
        let mut written: IndexSet<i32> = IndexSet::new();
        let mut read: IndexSet<i32> = IndexSet::new();
        for statement in statements {
            let mut reads = SemanticExpressionWalk::all_statement(statement);
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Field { .. } = &target.kind
            {
                let field_root = Self::field_root(target);
                if matches!(field_root.ty, TypeConstraint::ManagedValue { .. })
                    && let SemanticExpressionKind::Local { id, .. } = &field_root.kind
                {
                    written.insert(*id);
                    reads = SemanticExpressionWalk::all(Some(value));
                }
            }
            for item in reads {
                if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                    read.insert(*id);
                }
            }
        }
        written.retain(|id| !read.contains(id));
        written
    }

    fn is_write_only_field_store(statement: &SemanticStatement, unread: &IndexSet<i32>) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        matches!(&target.kind, SemanticExpressionKind::Field { .. })
            && matches!(&Self::field_root(target).kind, SemanticExpressionKind::Local { id, .. } if unread.contains(id))
            && SemanticExpressionWalk::all(Some(value)).iter().all(|item| {
                matches!(
                    item.kind,
                    SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. }
                )
            })
    }

    fn field_root(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &current.kind
        {
            current = receiver.clone();
        }
        current
    }

    /// 实例本体读写的 `this.f`（窄转换已剥）。
    fn is_this_field(expression: &SemanticExpression, field_name: &str) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } if key.name.as_ref() == field_name
            && matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0))
    }

    /// 共享泛型本体常认不出字段名，只剩 `load(this, 常数)`：仍是一次对 `this` 的读。
    fn is_unnamed_this_load(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            ..
        } if (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
            && arguments.len() == 2
            && matches!(&arguments[0].kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0)
            && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }))
    }

    /// 窄字段读进 W / S 寄存器时的宽度转换不算第二次计算（最多剥 4 层）。
    pub fn peel_conversions(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression;
        for _ in 0..4 {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if operator.as_ref() == "cast" || operator.as_ref() == "truncate" =>
                {
                    current = operand.clone();
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "zero_extend" | "sign_extend" | "truncate" | "int_convert" | "abi.return_cast"
                ) && arguments.len() == 1 =>
                {
                    current = Arc::new(arguments[0].clone());
                }
                _ => break,
            }
        }
        current
    }
}
