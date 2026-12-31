//! Port of `Khymics.Decompiler/Structuring/StructuredEnumSwitchPass.cs` (526 lines):
//! 给 `switch (查找循环的下标)` 补上枚举定型。
//!
//! 源码是 `switch ((E)i)`，机器层选择子是整数。il2cpp 把
//! `Enum.GetValues(typeof(E)).Length` 编进查找循环上界；循环变量
//! 随后就是 jump table 的选择子。把 case 立即数改成 `E` 的定型，
//! 发射层才能写出成员名，而不是猜「哪个枚举碰巧有这些数」。
//!
//! 选择子本身已经是枚举时，同样把 case 字面量收成那个类型。
//! il2cpp 还经常写成 `switch (e.value__)`；`value__` 是
//! 底层整数，源码选择子是枚举。
//!
//! 稠密 jump table 的选择子经常被收成比较里的整数视图（形参或字段
//! 的 `Type` 变成了 `i32`）。声明类型仍在方法形参表 /
//! metadata 字段上，按下标或字段名取回来，不猜枚举名、脚本或 Unity 版本。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
    Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};
use crate::semantics::allocation_ctor_folding::{
    try_parse_type_usage_name, type_key_from_full_name,
};

/// C# `StructuredEnumSwitchPass : IStructuredResugaringPass`。
pub struct StructuredEnumSwitchPass;

impl IStructuredResugaringPass for StructuredEnumSwitchPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut type_handles: HashMap<i32, TypeKey> = HashMap::new();
        let mut enums: HashMap<i32, TypeKey> = HashMap::new();
        Self::collect_type_handles(&body, &mut type_handles);
        Self::collect_get_values_bounds(&body, &type_handles, &mut enums, context);
        Self::collect_bounded_indices(&body, &type_handles, &mut enums);
        Box::new(Self::apply(&body, &enums, context))
    }
}

impl StructuredEnumSwitchPass {
    fn collect_type_handles(statement: &StructuredStatement, types: &mut HashMap<i32, TypeKey>) {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(key) = Self::try_type_handle(value, types)
                    && !Self::is_system_enum(&key)
                {
                    types.entry(*id).or_insert(key);
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_type_handles(child, types);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_type_handles(then, types);
                if let Some(otherwise) = otherwise {
                    Self::collect_type_handles(otherwise, types);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => {
                Self::collect_type_handles(body, types);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    Self::collect_type_handles(case_body_of(item), types);
                }
                Self::collect_type_handles(default, types);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect_type_handles(body, types);
                Self::collect_type_handles(handler, types);
            }
            _ => {}
        }
    }

    fn collect_get_values_bounds(
        statement: &StructuredStatement,
        type_handles: &HashMap<i32, TypeKey>,
        enums: &mut HashMap<i32, TypeKey>,
        context: &StructuredResugaringContext,
    ) {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    if let Some(from_values) = Self::try_get_values_enum(value, type_handles, enums)
                    {
                        enums.insert(*id, from_values);
                    } else if matches!(
                        value.kind,
                        SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Field { .. }
                    ) && let Some(declared) = Self::declared_enum(value, context)
                    {
                        enums.entry(*id).or_insert(declared);
                    }
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_get_values_bounds(child, type_handles, enums, context);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_get_values_bounds(then, type_handles, enums, context);
                if let Some(otherwise) = otherwise {
                    Self::collect_get_values_bounds(otherwise, type_handles, enums, context);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => {
                Self::collect_get_values_bounds(body, type_handles, enums, context);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    Self::collect_get_values_bounds(
                        case_body_of(item),
                        type_handles,
                        enums,
                        context,
                    );
                }
                Self::collect_get_values_bounds(default, type_handles, enums, context);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect_get_values_bounds(body, type_handles, enums, context);
                Self::collect_get_values_bounds(handler, type_handles, enums, context);
            }
            _ => {}
        }
    }

    /// 和 `Enum.GetValues(typeof(E)).Length` 比较的局部就是 E 的下标：哪种循环、比较写在哪里都一样（for 条件、while (true) 里的 `if (i >= n) break;`）。
    fn collect_bounded_indices(
        body: &StructuredStatement,
        type_handles: &HashMap<i32, TypeKey>,
        enums: &mut HashMap<i32, TypeKey>,
    ) {
        let compares: Vec<Arc<SemanticExpression>> = StructuredExpressionWalk::all(body)
            .into_iter()
            .filter(|expression| {
                matches!(
                    &expression.kind,
                    SemanticExpressionKind::Binary { operator, .. }
                        if Self::is_comparison(operator)
                )
            })
            .collect();
        for compare in compares.iter() {
            let SemanticExpressionKind::Binary { left, right, .. } = &compare.kind else {
                continue;
            };
            for (index, bound) in [(left, right), (right, left)] {
                if let Some(local_id) = Self::peel_local_id(index)
                    && !enums.contains_key(&local_id)
                    && let Some(key) = Self::try_get_values_enum(bound, type_handles, enums)
                {
                    enums.insert(local_id, key);
                }
            }
        }
    }

    fn is_comparison(op: &str) -> bool {
        matches!(
            op.trim_end_matches('u'),
            "<" | "<=" | ">" | ">=" | "==" | "!="
        )
    }

    fn apply(
        statement: &StructuredStatement,
        types: &HashMap<i32, TypeKey>,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { statements, .. } => StructuredStatementFactory::block(
                statements
                    .iter()
                    .map(|item| Self::apply(item, types, context))
                    .collect::<Vec<_>>(),
            ),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::apply(then, types, context)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::apply(otherwise, types, context))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::apply(body, types, context)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::apply(body, types, context)),
                condition: condition.clone(),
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
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::apply(body, types, context)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch { .. } => Self::apply_switch(statement, types, context),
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
                body: Box::new(Self::apply(body, types, context)),
                handler: Box::new(Self::apply(handler, types, context)),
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

    fn apply_switch(
        selection: &StructuredStatement,
        types: &HashMap<i32, TypeKey>,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        let StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } = selection
        else {
            return selection.clone();
        };
        let rewritten_cases: Vec<StructuredStatement> = cases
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
                    body: Box::new(Self::apply(body, types, context)),
                    evidence: case_evidence.clone(),
                    includes_default: *includes_default,
                }
            })
            .collect();
        let rewritten_default = Self::apply(default, types, context);
        let peeled_selector =
            Self::peel_enum_value_field(selector, context).unwrap_or_else(|| selector.clone());
        let Some(key) = Self::try_switch_enum(&peeled_selector, types, context) else {
            return StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(rewritten_cases),
                default: Box::new(rewritten_default),
                evidence: evidence.clone(),
            };
        };

        StructuredStatement::Switch {
            selector: Self::retype_selector(&peeled_selector, &key),
            cases: Arc::from(
                rewritten_cases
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
                                    .map(|matched| Self::retype(matched, &key))
                                    .collect::<Vec<_>>(),
                            ),
                            body: body.clone(),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(rewritten_default),
            evidence: evidence.clone(),
        }
    }

    fn try_switch_enum(
        selector: &Arc<SemanticExpression>,
        types: &HashMap<i32, TypeKey>,
        context: &StructuredResugaringContext,
    ) -> Option<TypeKey> {
        let current = Self::peel(selector);
        if let Some(typed) = Self::enum_key(&current.ty, context) {
            return Some(typed);
        }

        if let Some(declared) = Self::declared_enum(&current, context) {
            return Some(declared);
        }

        Self::peel_local_id(&current).and_then(|id| types.get(&id).cloned())
    }

    /// jump table 把选择子收成整数之后，声明类型仍在方法形参或字段上。
    /// 只按下标 / 字段名取，对不上就不猜。
    fn declared_enum(
        selector: &SemanticExpression,
        context: &StructuredResugaringContext,
    ) -> Option<TypeKey> {
        if let SemanticExpressionKind::Parameter { index, .. } = &selector.kind {
            for declared in context.semantic.parameters.iter() {
                if let SemanticExpressionKind::Parameter {
                    index: declared_index,
                    ..
                } = &declared.kind
                    && declared_index == index
                    && let Some(key) = Self::enum_key(&declared.ty, context)
                {
                    return Some(key);
                }
            }

            return None;
        }

        if let SemanticExpressionKind::Field {
            key,
            is_static: false,
            ..
        } = &selector.kind
            && let Some(lookup) = &context.field_lookup
            && let Some(binding) =
                lookup.find_instance_field_by_name(&key.declaring_type, &key.name, None)
        {
            return Self::enum_key(&binding.ty, context);
        }

        None
    }

    fn retype_selector(
        selector: &Arc<SemanticExpression>,
        key: &TypeKey,
    ) -> Arc<SemanticExpression> {
        let current = Self::peel(selector);
        let evidence = current.evidence.clone();
        let underlying = match &current.ty {
            TypeConstraint::Integer { .. } => current.ty.clone(),
            _ => TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
        };
        let enum_type = TypeConstraint::Enum {
            ty: key.clone(),
            underlying: Box::new(underlying),
            evidence: evidence.clone(),
        };
        match &current.kind {
            SemanticExpressionKind::Parameter { .. } => Arc::new(SemanticExpression {
                ty: enum_type,
                ..(*current).clone()
            }),
            // 局部别的地方还是整数（查找循环的下标）：源码是 switch ((E)i)，整数局部接不住枚举 case。
            SemanticExpressionKind::Local { .. }
                if matches!(current.ty, TypeConstraint::Integer { .. }) =>
            {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: current.clone(),
                    },
                    ty: enum_type,
                    evidence,
                })
            }
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Field { .. } => {
                Arc::new(SemanticExpression {
                    ty: enum_type,
                    ..(*current).clone()
                })
            }
            _ => selector.clone(),
        }
    }

    pub(crate) fn enum_key(ty: &TypeConstraint, context: &StructuredResugaringContext) -> Option<TypeKey> {
        match ty {
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedValue { ty, .. } if Self::is_enum(ty, context) => {
                Some(ty.clone())
            }
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } if Self::is_enum(reference, context) => Some(reference.clone()),
            _ => None,
        }
    }

    fn is_enum(key: &TypeKey, context: &StructuredResugaringContext) -> bool {
        context
            .enums
            .as_ref()
            .is_some_and(|enums| enums.is_enum(key))
            || context.field_lookup.as_ref().is_some_and(|lookup| {
                lookup
                    .find_instance_field_by_name(key, "value__", None)
                    .is_some()
            })
    }

    /// il2cpp（2020–6000）把 `switch (e)` 编成读 `value__`。
    /// 源码选择子就是枚举本身。
    fn peel_enum_value_field(
        expression: &Arc<SemanticExpression>,
        context: &StructuredResugaringContext,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Field {
            key,
            is_static: false,
            receiver: Some(receiver),
            ..
        } = &expression.kind
        else {
            return None;
        };
        if key.name.as_ref() != "value__" {
            return None;
        }

        if Self::enum_key(&receiver.ty, context).is_some()
            || Self::type_key_of(&receiver.ty).is_some_and(|key| Self::is_enum(&key, context))
        {
            Some(receiver.clone())
        } else {
            None
        }
    }

    fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
            _ => None,
        }
    }

    fn retype(matched: &SemanticExpression, key: &TypeKey) -> SemanticExpression {
        if !matches!(matched.kind, SemanticExpressionKind::Constant { .. }) {
            return matched.clone();
        }

        let underlying = match &matched.ty {
            TypeConstraint::Integer { .. } => matched.ty.clone(),
            _ => TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: matched.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
        };
        SemanticExpression {
            ty: TypeConstraint::Enum {
                ty: key.clone(),
                underlying: Box::new(underlying),
                evidence: matched.evidence.clone(),
            },
            ..matched.clone()
        }
    }

    fn local_enum(
        expression: &Arc<SemanticExpression>,
        enums: &HashMap<i32, TypeKey>,
    ) -> Option<TypeKey> {
        Self::peel_local_id(expression).and_then(|id| enums.get(&id).cloned())
    }

    fn try_get_values_enum(
        expression: &Arc<SemanticExpression>,
        type_handles: &HashMap<i32, TypeKey>,
        enums: &HashMap<i32, TypeKey>,
    ) -> Option<TypeKey> {
        let mut current = Self::peel(expression);
        let mut receiver: Arc<SemanticExpression> = current.clone();
        if Self::is_length_of(&current, &mut receiver) {
            current = Self::peel(&receiver);
        }

        if let SemanticExpressionKind::Call {
            display_name,
            receiver: call_receiver,
            arguments,
            ..
        } = &current.kind
            && display_name.as_ref() == "GetValues"
        {
            for argument in arguments.iter() {
                let argument = Arc::new(argument.clone());
                if let Some(key) = Self::try_type_handle(&argument, type_handles)
                    && !Self::is_system_enum(&key)
                {
                    return Some(key);
                }
            }

            if let Some(receiver_type) = call_receiver
                && let Some(from_receiver) = Self::try_type_handle(receiver_type, type_handles)
                && !Self::is_system_enum(&from_receiver)
            {
                return Some(from_receiver);
            }
        }

        Self::local_enum(&current, enums)
    }

    fn is_length_of(
        expression: &Arc<SemanticExpression>,
        receiver: &mut Arc<SemanticExpression>,
    ) -> bool {
        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(call_receiver),
            ..
        } = &expression.kind
            && matches!(
                display_name.as_ref(),
                "get_Length" | "get_Count" | "Length" | "Count"
            )
        {
            *receiver = call_receiver.clone();
            return true;
        }

        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(field_receiver),
            ..
        } = &expression.kind
            && matches!(key.name.as_ref(), "Length" | "Count" | "_size")
        {
            *receiver = field_receiver.clone();
            return true;
        }

        *receiver = expression.clone();
        false
    }

    fn try_type_handle(
        expression: &Arc<SemanticExpression>,
        types: &HashMap<i32, TypeKey>,
    ) -> Option<TypeKey> {
        let current = Self::peel(expression);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(bound) = types.get(id)
        {
            return Some(bound.clone());
        }

        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind else {
            return None;
        };

        // NOTE(port): C# `FactDbVirtualDispatchResolver.TryParseTypeUsageName` /
        // `TypeKeyFromFullName` 的本地镜像在
        // `crate::semantics::allocation_ctor_folding`（pub(crate)）。
        if let Some((assembly, full_name)) = try_parse_type_usage_name(name) {
            return type_key_from_full_name(&assembly, Self::trim_call_suffix(&full_name));
        }

        const TYPEOF_PREFIX: &str = "typeof:";
        if let Some(rest) = name.strip_prefix(TYPEOF_PREFIX) {
            return type_key_from_full_name("", Self::trim_call_suffix(rest));
        }
        None
    }

    fn trim_call_suffix(name: &str) -> &str {
        match name.find('(') {
            Some(open) => &name[..open],
            None => name,
        }
    }

    fn is_system_enum(key: &TypeKey) -> bool {
        key.name.as_ref() == "Enum"
            && (key.namespace.as_ref() == "System" || key.namespace.is_empty())
    }

    fn peel_local_id(expression: &Arc<SemanticExpression>) -> Option<i32> {
        let current = Self::peel(expression);
        match &current.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Unary { operand, .. } => Self::peel(operand),
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(display_name.as_ref(), "op_Implicit" | "op_Explicit")
                && arguments.len() == 1 =>
            {
                Self::peel(&Arc::new(arguments[0].clone()))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "op_Implicit" | "op_Explicit") && arguments.len() == 1 => {
                Self::peel(&Arc::new(arguments[0].clone()))
            }
            _ => expression.clone(),
        }
    }
}

fn case_body_of(case: &StructuredStatement) -> &StructuredStatement {
    match case {
        StructuredStatement::SwitchCase { body, .. } => body,
        _ => unreachable!("Switch.cases 恒为 SwitchCase 变体"),
    }
}
