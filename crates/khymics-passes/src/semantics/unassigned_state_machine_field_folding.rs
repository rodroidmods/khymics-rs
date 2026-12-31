//! Port of `Khymics.Decompiler/Semantics/UnassignedStateMachineFieldFolding.cs`.
//!
//! 把迭代器 `MoveNext` 里从未赋值、名字却对得上状态机字段的局部收成
//! `this.duration`。
//!
//! 启动方法折进宿主时，捕获会变成形参；直接反编译 `MoveNext` 时这些读
//! 常常停在 callee-saved 上，发射层就写成 `float duration = default`。
//! 对不上名字就不改。
//!
//! NOTE(port): `CompilerGeneratedNames.*`（Wave 0 foundation）未移植，本文件按
//! 其定义内联 normalize / same_type_name / user_capture_name / is_state_machine_field
//! 子集；`SharedGenericUseFolding.ConcreteWitness`（F5）按签名跨家族引用，
//! 查不到时降级为方法声明类型；`DisplayClassLambdaFolding.IsStateMachineName`（F3）同理。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::display_class_lambda_folding::DisplayClassLambdaFolding;
use super::loop_counter_sinking::try_int64;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::shared_generic_use_folding::SharedGenericUseFolding;
use super::straight_line_merge::{keep_reachable, successors};

#[derive(Clone, Debug)]
pub struct UnassignedStateMachineFieldFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct UnassignedStateMachineFieldFolding;

impl UnassignedStateMachineFieldFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> UnassignedStateMachineFieldFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::CLOSURE) {
            return UnassignedStateMachineFieldFoldingResult {
                method,
                folded: 0,
            };
        }
        if method.is_static {
            return UnassignedStateMachineFieldFoldingResult { method, folded: 0 };
        }
        let Some(self_param) = Self::this_parameter(&method) else {
            return UnassignedStateMachineFieldFoldingResult { method, folded: 0 };
        };
        if !Self::is_move_next_state_machine(&method, &self_param) {
            return UnassignedStateMachineFieldFoldingResult { method, folded: 0 };
        }

        let fields = Self::bind_unassigned_fields(&method, &self_param, lookup);
        let state = Self::bind_state_field(&method, &self_param, lookup);
        if fields.is_empty() && state.is_none() {
            return UnassignedStateMachineFieldFoldingResult { method, folded: 0 };
        }

        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut folded: i32 = 0;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                if let Some(state_field) = &state {
                    if let Some(written) =
                        Self::try_rewrite_state_access(&statements[index], &self_param, state_field)
                    {
                        statements[index] = written;
                        folded += 1;
                        changed = true;
                        continue;
                    }
                }

                let mut local_folded: i32 = 0;
                let next = Self::rewrite_statement(&statements[index], &fields, &mut local_folded);
                if local_folded == 0 {
                    continue;
                }
                statements[index] = next;
                folded += local_folded;
                changed = true;
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if folded == 0 {
            UnassignedStateMachineFieldFoldingResult { method, folded: 0 }
        } else {
            UnassignedStateMachineFieldFoldingResult {
                method: keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn bind_unassigned_fields(
        method: &SemanticMethod,
        self_param: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> HashMap<i32, SemanticExpression> {
        let reachable = Self::reachable_blocks(method);
        let mut assigned: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .filter(|block| reachable.contains(&block.id))
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    if !Self::is_scope_placeholder(value) {
                        assigned.insert(*id);
                    }
                }
                // 帧上的值类型临时量常只按字段写：那也是它的定义。
                if let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } = &target.kind
                {
                    if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                        if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) {
                            assigned.insert(*id);
                        }
                    }
                }
            }
        }

        // 作 out / ref 实参交给调用的局部是被调方写的：赋过值。
        assigned.extend(by_ref_arguments_in(method, &reachable));

        let owner = method.method.declaring_type.clone();
        let mut fields: HashMap<i32, SemanticExpression> = HashMap::new();
        for expression in method
            .blocks
            .iter()
            .filter(|block| reachable.contains(&block.id))
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
                continue;
            };
            if assigned.contains(id) || fields.contains_key(id) {
                continue;
            }
            if let Some(field) = Self::bind_field(&expression, &owner, self_param, lookup, method) {
                fields.insert(*id, field);
            }
        }
        fields
    }

    /// 共享泛型状态机常把 `<>1__state` 收成 `load.unknown(this)` / `store.unknown(n, this)`。
    fn bind_state_field(
        method: &SemanticMethod,
        self_param: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticExpression> {
        let binding = lookup?.find_state_field(
            &method.method.declaring_type,
            Some(&method.method.declaring_type),
        )?;
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: binding.key.clone(),
                receiver: Some(Arc::new(self_param.clone())),
                is_static: false,
            },
            ty: binding.ty.clone(),
            evidence: self_param.evidence.clone(),
        })
    }

    fn try_rewrite_state_access(
        statement: &SemanticStatement,
        self_param: &SemanticExpression,
        state: &SemanticExpression,
    ) -> Option<SemanticStatement> {
        // 写的是 `[this + 0]`、宽度就是状态字段的宽度。
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        {
            if name.as_ref() == "store.unknown" && (arguments.len() == 2 || arguments.len() == 3) {
                if Self::is_this(&arguments[1], self_param) {
                    let displacement_ok =
                        arguments.len() == 2 || try_int64(&arguments[2]) == Some(0);
                    let width_ok = *access_width == 0
                        || !matches!(&state.ty, TypeConstraint::Integer { width, .. } if *access_width * 8 != *width);
                    if displacement_ok && width_ok {
                        return Some(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(state.clone()),
                                value: Arc::new(arguments[0].clone()),
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                }
            }
        }

        let next = SemanticExpressionRewrite::statement(
            statement,
            &|expression: Arc<SemanticExpression>| {
                Self::fold_state_load(expression, self_param, state)
            },
            true,
        );
        (next != *statement).then_some(next)
    }

    fn fold_state_load(
        expression: Arc<SemanticExpression>,
        self_param: &SemanticExpression,
        state: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        {
            if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() == 1
                && Self::is_this(&arguments[0], self_param)
            {
                return Arc::new(state.clone());
            }
        }
        expression
    }

    fn is_this(expression: &SemanticExpression, self_param: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Parameter { index, name } = &expression.kind else {
            return false;
        };
        let SemanticExpressionKind::Parameter {
            index: self_index,
            name: self_name,
        } = &self_param.kind
        else {
            return false;
        };
        index == self_index || name.as_ref() == self_name.as_ref()
    }

    fn is_move_next_state_machine(
        method: &SemanticMethod,
        self_param: &SemanticExpression,
    ) -> bool {
        let declaring = &method.method.declaring_type;
        if DisplayClassLambdaFolding::is_state_machine_name(Some(&declaring.name))
            || DisplayClassLambdaFolding::is_state_machine_name(Some(&declaring.full_name()))
        {
            return true;
        }
        if let Some(typed) = Self::managed_type(&self_param.ty) {
            return DisplayClassLambdaFolding::is_state_machine_name(Some(&typed.name))
                || DisplayClassLambdaFolding::is_state_machine_name(Some(&typed.full_name()));
        }
        false
    }

    fn bind_field(
        local: &SemanticExpression,
        owner: &TypeKey,
        self_param: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        method: &SemanticMethod,
    ) -> Option<SemanticExpression> {
        if let Some(lookup) = lookup {
            let SemanticExpressionKind::Local { preferred_name, .. } = &local.kind else {
                return None;
            };
            for name in field_names(preferred_name.as_deref()) {
                if is_state_machine_field_name(&name) || contains_protocol_marker(&name) {
                    continue;
                }
                if let Some(binding) = lookup.find_instance_field_by_name(owner, &name, Some(owner))
                {
                    return Some(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: binding.key.clone(),
                            receiver: Some(Arc::new(self_param.clone())),
                            is_static: false,
                        },
                        ty: binding.ty.clone(),
                        evidence: local.evidence.clone(),
                    });
                }
            }
        }
        Self::bind_this_capture(local, owner, self_param, lookup, method)
    }

    /// 直接反编译 MoveNext 时，外层实例常停在从未赋值的 callee-saved 上。
    fn bind_this_capture(
        local: &SemanticExpression,
        owner: &TypeKey,
        self_param: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        method: &SemanticMethod,
    ) -> Option<SemanticExpression> {
        let local_type = Self::capture_type(local, owner, method)?;

        let binding = lookup
            .and_then(|lk| lk.find_this_capture_field(owner, Some(&local_type), Some(owner)))
            .or_else(|| {
                lookup.and_then(|lk| lk.find_this_capture_field(owner, Some(&local_type), None))
            })
            .or_else(|| lookup.and_then(|lk| lk.find_this_capture_field(owner, None, Some(owner))));

        if let Some(found) = &binding {
            let field_type = Self::managed_type(&found.ty);
            if field_type.is_none()
                || field_type.is_some_and(|field_type| {
                    Self::capture_type_compatible(&field_type, &local_type)
                })
            {
                return Some(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: found.key.clone(),
                        receiver: Some(Arc::new(self_param.clone())),
                        is_static: false,
                    },
                    ty: found.ty.clone(),
                    evidence: local.evidence.clone(),
                });
            }
        }

        // 字段表里有 `<>4__this` 但类型对不上，或者局部本身是值类型：那不是外层实例。
        if binding.is_some()
            || !matches!(
                local.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::Unknown { .. }
            )
        {
            return None;
        }

        let ty = if matches!(local.ty, TypeConstraint::Unknown { .. }) {
            TypeConstraint::ManagedReference {
                ty: Some(local_type),
                evidence: local.evidence.clone(),
            }
        } else {
            local.ty.clone()
        };
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: FieldKey::new(owner.clone(), "<>4__this"),
                receiver: Some(Arc::new(self_param.clone())),
                is_static: false,
            },
            ty,
            evidence: local.evidence.clone(),
        })
    }

    fn capture_type(
        local: &SemanticExpression,
        owner: &TypeKey,
        method: &SemanticMethod,
    ) -> Option<TypeKey> {
        if let Some(typed) = Self::managed_type(&local.ty) {
            if !Self::is_owner_type(&typed, owner) {
                return Some(typed);
            }
        }

        let SemanticExpressionKind::Local { id: local_id, .. } = &local.kind else {
            return None;
        };
        let mut found: Option<TypeKey> = None;
        for expression in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            let Some(used) = Self::try_capture_use(&expression, *local_id, owner) else {
                continue;
            };
            if let Some(existing) = &found {
                if !TypeKey::same_definition(existing, &used) {
                    return None;
                }
            }
            found = Some(used);
        }
        found
    }

    /// 宿主实例不只出现在调用接收者上：字段读/写也是。
    fn try_capture_use(
        expression: &SemanticExpression,
        local_id: i32,
        owner: &TypeKey,
    ) -> Option<TypeKey> {
        let used = match &expression.kind {
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                method: Some(callee),
                ..
            } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id) =>
            {
                // NOTE(port): `SharedGenericUseFolding.ConcreteWitness`（F5）跨家族引用。
                SharedGenericUseFolding::concrete_witness(Some(&callee.declaring_type))?
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                key,
                is_static: false,
            } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id) => {
                key.declaring_type.clone()
            }
            _ => return None,
        };
        (!Self::is_owner_type(&used, owner)
            && !DisplayClassLambdaFolding::is_state_machine_name(Some(&used.name)))
        .then_some(used)
    }

    /// 作用域提升写下的 `x = Default()` 不是用户赋值。
    fn is_scope_placeholder(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    fn is_owner_type(ty: &TypeKey, owner: &TypeKey) -> bool {
        TypeKey::same_definition(ty, owner)
            || same_type_name(&ty.name, &owner.name)
            || same_type_name(&ty.full_name(), &owner.full_name())
    }

    fn capture_type_compatible(field_type: &TypeKey, local_type: &TypeKey) -> bool {
        TypeKey::same_definition(field_type, local_type)
            || same_type_name(&field_type.name, &local_type.name)
            || same_type_name(&field_type.full_name(), &local_type.full_name())
    }

    fn reachable_blocks(method: &SemanticMethod) -> HashSet<i32> {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut reachable: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![method.entry_block_id];
        while let Some(current) = pending.pop() {
            if !reachable.insert(current) {
                continue;
            }
            if let Some(block) = blocks.get(&current) {
                pending.extend(successors(block));
            }
        }
        reachable
    }

    fn managed_type(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }

    fn this_parameter(method: &SemanticMethod) -> Option<SemanticExpression> {
        for parameter in method.parameters.iter() {
            if matches!(
                &parameter.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ) {
                return Some(parameter.clone());
            }
        }
        for parameter in method.parameters.iter() {
            if matches!(&parameter.kind, SemanticExpressionKind::Parameter { name, .. } if name.as_ref() == "this")
            {
                return Some(parameter.clone());
            }
        }
        if method.is_static {
            return None;
        }
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Parameter {
                index: -1,
                name: Arc::from("this"),
            },
            ty: TypeConstraint::ManagedReference {
                ty: Some(method.method.declaring_type.clone()),
                evidence: EvidenceSet::empty(),
            },
            evidence: EvidenceSet::empty(),
        })
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        fields: &HashMap<i32, SemanticExpression>,
        folded: &mut i32,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                // 赋值目标是裸局部时不改（C# 的 target 保持原样）。
                let new_target = if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    target.clone()
                } else {
                    Self::rewrite_expression(target, fields, folded)
                };
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: new_target,
                        value: Self::rewrite_expression(value, fields, folded),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite_expression(value, fields, folded),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value
                        .as_ref()
                        .map(|interval| Self::rewrite_expression(interval, fields, folded)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite_expression(value, fields, folded),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::rewrite_expression(condition, fields, folded),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Self::rewrite_all(arguments, fields, folded),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_all(
        expressions: &[SemanticExpression],
        fields: &HashMap<i32, SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        Arc::from(
            expressions
                .iter()
                .map(|expression| {
                    (*Self::rewrite_expression(&Arc::new(expression.clone()), fields, folded))
                        .clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite_expression(
        expression: &Arc<SemanticExpression>,
        fields: &HashMap<i32, SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            if let Some(field) = fields.get(id) {
                *folded += 1;
                return Arc::new(field.clone());
            }
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Call {
                    receiver: slot,
                    arguments: args,
                    ..
                } = &mut rebuilt.kind
                {
                    *slot = receiver
                        .as_ref()
                        .map(|item| Self::rewrite_expression(item, fields, folded));
                    *args = Self::rewrite_all(arguments, fields, folded);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut rebuilt.kind {
                    *slot = receiver
                        .as_ref()
                        .map(|item| Self::rewrite_expression(item, fields, folded));
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = Self::rewrite_all(arguments, fields, folded);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = Self::rewrite_all(arguments, fields, folded);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut rebuilt.kind
                {
                    *l = Self::rewrite_expression(left, fields, folded);
                    *r = Self::rewrite_expression(right, fields, folded);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Unary { operand: slot, .. } = &mut rebuilt.kind {
                    *slot = Self::rewrite_expression(operand, fields, folded);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::ArrayElement { index, second, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::ArrayElement {
                    array,
                    index: idx,
                    second: sec,
                    ..
                } = &mut rebuilt.kind
                {
                    *array = Self::rewrite_expression(array, fields, folded);
                    *idx = Self::rewrite_expression(index, fields, folded);
                    *sec = second
                        .as_ref()
                        .map(|item| Self::rewrite_expression(item, fields, folded));
                }
                Arc::new(rebuilt)
            }
            _ => expression.clone(),
        }
    }
}

fn contains_protocol_marker(name: &str) -> bool {
    name.contains("2__current") || name.contains("1__state")
}

fn by_ref_arguments_in(method: &SemanticMethod, reachable: &HashSet<i32>) -> HashSet<i32> {
    let mut result: HashSet<i32> = HashSet::new();
    for node in method
        .blocks
        .iter()
        .filter(|block| reachable.contains(&block.id))
        .flat_map(|block| block.statements.iter())
        .flat_map(SemanticExpressionWalk::all_statement)
    {
        if let SemanticExpressionKind::Call {
            parameter_types,
            arguments,
            ..
        } = &node.kind
        {
            for (index, argument) in arguments.iter().enumerate() {
                if parameter_types
                    .get(index)
                    .is_some_and(|ty| matches!(ty, TypeConstraint::ManagedByRef { .. }))
                {
                    if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                        result.insert(*id);
                    }
                }
            }
        }
    }
    result
}

// ------------------------------------------------------------------
// 转发到已移植的 `CompilerGeneratedNames`（签名一致，Option 形参经包装）。

fn normalize(name: &str) -> String {
    super::compiler_generated_names::CompilerGeneratedNames::normalize(name)
}

fn same_type_name(left: &str, right: &str) -> bool {
    super::compiler_generated_names::CompilerGeneratedNames::same_type_name(left, right)
}

fn is_state_machine_field_name(name: &str) -> bool {
    super::compiler_generated_names::CompilerGeneratedNames::is_state_machine_field(Some(name))
}

fn field_names(preferred: Option<&str>) -> Vec<String> {
    let Some(preferred) = preferred.filter(|name| !name.is_empty()) else {
        return Vec::new();
    };
    let mut result = vec![preferred.to_string()];
    let normalized = normalize(preferred);
    if normalized != preferred {
        result.push(normalized.clone());
    }
    if let Some(user) = user_capture_name(preferred) {
        if user != preferred && user != normalized {
            result.push(user);
        }
    }
    result
}

/// 状态机 / 显示类字段对应的用户名；协议字段没有用户名。
fn user_capture_name(field_name: &str) -> Option<String> {
    super::compiler_generated_names::CompilerGeneratedNames::user_capture_name(Some(field_name))
}
