//! Port of `Khymics.Decompiler/Structuring/StructuredValueRetypePass.cs`
//! (331 lines): 值类型局部按用法定型。
//!
//! 栈着色共用的栈槽被帧变量恢复按其中一种结构体定型：一个值类型局部若整值只当同一个
//! 值类型 U 的形参用（按值或按引用）；整颗赋给它的只有零值；读写的每个字段按布局
//! （相对值起点的位移、类型）都对得上 U 的一个字段——它就是 U。
//! 字段对应按 metadata 布局（`IInstanceFieldLookup::value_type_instance_fields`），不按名字。
//! 别的用法（返回、赋给别处、当接收者调用 T 的方法、比较……）一处就不动。
//!
//! NOTE(port): C# 以 `ReferenceEqualityComparer` 按出现处对象身份记账（先把每个局部出现处
//! 换成独立对象 `local with { }`）；Rust 侧已按出现处克隆成独立 `Arc`，记账面改以
//! 「已认领出现处的值多重集」逐一消费核对（值相同的出现处可互换，计数等价），
//! 见 `Usage::accounted`。C# `FieldKey.ByDeclaringAndName` 比较器在 Rust 落为
//! 按声明类型 + 名字逐项匹配（`same_field_key`）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ByRefDirection, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, TypeKey};

use crate::semantics::semantic_resolvers::{IInstanceFieldLookup, ValueTypeField};

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredValueRetypePass : IStructuredResugaringPass`。
pub struct StructuredValueRetypePass;

impl Default for StructuredValueRetypePass {
    fn default() -> Self {
        Self
    }
}

struct Usage {
    /// 已认领的出现处（值多重集，见文件头 NOTE）。
    accounted: Vec<SemanticExpression>,
    /// 读写过的字段（按声明类型 + 名字去重）。
    fields: Vec<FieldKey>,
    /// 整值当实参时形参的值类型；对不上同一个时为 None 且 `conflicted`。
    target: Option<TypeKey>,
    conflicted: bool,
    zero_only: bool,
}

impl Usage {
    fn new() -> Self {
        Self {
            accounted: Vec::new(),
            fields: Vec::new(),
            target: None,
            conflicted: false,
            zero_only: true,
        }
    }

    fn account(&mut self, local: &SemanticExpression) {
        self.accounted.push(local.clone());
    }

    fn add_field(&mut self, key: &FieldKey) {
        if !self
            .fields
            .iter()
            .any(|existing| same_field_key(existing, key))
        {
            self.fields.push(key.clone());
        }
    }

    fn argument(&mut self, parameter: Option<TypeKey>) {
        if self.conflicted {
            return;
        }
        match parameter {
            None => {
                self.conflicted = true;
                self.target = None;
                self.zero_only = false;
            }
            Some(key) => {
                if let Some(known) = &self.target {
                    if !same_instantiation(known, &key) {
                        self.conflicted = true;
                        self.target = None;
                        self.zero_only = false;
                        return;
                    }
                } else {
                    self.target = Some(key);
                }
            }
        }
    }

    /// 整棵树里每处出现是否都被认领（按值多重集消费，顺序即 `All` 先序）。
    fn all_accounted(&self, occurrences: &[Arc<SemanticExpression>]) -> bool {
        let mut remaining = self.accounted.clone();
        for occurrence in occurrences {
            let Some(position) = remaining
                .iter()
                .position(|candidate| candidate == &**occurrence)
            else {
                return false;
            };
            remaining.remove(position);
        }
        true
    }
}

fn same_field_key(left: &FieldKey, right: &FieldKey) -> bool {
    left.declaring_type == right.declaring_type && left.name == right.name
}

fn same_instantiation(left: &TypeKey, right: &TypeKey) -> bool {
    if !TypeKey::same_definition(left, right) {
        return false;
    }
    if left.arguments().is_empty() || right.arguments().is_empty() {
        return true;
    }
    if left.arguments().len() != right.arguments().len() {
        return false;
    }
    left.arguments()
        .iter()
        .zip(right.arguments().iter())
        .all(|(a, b)| same_instantiation(a, b))
}

struct Plan {
    ty: TypeConstraint,
    fields: Vec<(FieldKey, ValueTypeField)>,
}

impl StructuredValueRetypePass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_core(
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let Some(lookup) = context.field_lookup.as_deref() else {
            return body;
        };
        let locals = Self::locals(&body);
        if locals.is_empty() {
            return body;
        }

        // 每次出现一个独立对象，才能按出现处核对「这一处是哪种用法」。
        let body = StructuredExpressionMap::map_block(
            &body,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && locals.contains_key(id)
                {
                    Arc::new((*expression).clone())
                } else {
                    expression
                }
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );

        let mut usages: HashMap<i32, Usage> = HashMap::new();
        for id in locals.keys() {
            usages.insert(*id, Usage::new());
        }
        for expression in StructuredExpressionWalk::all(&body) {
            Self::classify(&expression, &mut usages);
        }
        for statement in Self::assignments(&body) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let Some(usage) = usages.get_mut(id)
            {
                usage.account(target);
                usage.zero_only &= matches!(
                    &value.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default"
                );
            }
        }

        let mut plans: HashMap<i32, Plan> = HashMap::new();
        for (id, ty) in locals.iter() {
            let usage = usages.get(id).expect("usage per local");
            let occurrences: Vec<Arc<SemanticExpression>> = StructuredExpressionWalk::all(&body)
                .into_iter()
                .filter(|local| {
                    matches!(&local.kind, SemanticExpressionKind::Local { id: found, .. } if found == id)
                })
                .collect();
            // 用法就是它自己的类型：不用换。
            if !usage.zero_only {
                continue;
            }
            let Some(target) = usage.target.clone() else {
                continue;
            };
            let TypeConstraint::ManagedValue {
                ty: source_ty,
                evidence,
            } = ty
            else {
                continue;
            };
            if same_instantiation(&target, source_ty) {
                continue;
            }
            if !usage.all_accounted(&occurrences) {
                continue;
            }
            let Some(fields) = Self::map_fields(source_ty, &target, &usage.fields, lookup) else {
                continue;
            };
            plans.insert(
                *id,
                Plan {
                    ty: TypeConstraint::ManagedValue {
                        ty: target,
                        evidence: evidence.clone(),
                    },
                    fields,
                },
            );
        }

        if plans.is_empty() {
            Box::new(body)
        } else {
            Box::new(Self::apply(&body, &plans))
        }
    }

    /// 出现处都是同一个 ManagedValue 的局部（不在 foreach / using / catch 的声明里、不被 lambda 捕获）。
    fn locals(body: &StructuredStatement) -> HashMap<i32, TypeConstraint> {
        let mut types: IndexMap<i32, Option<TypeConstraint>> = IndexMap::new();
        for local in StructuredExpressionWalk::all(body) {
            let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                continue;
            };
            let id = *id;
            let ty = if matches!(local.ty, TypeConstraint::ManagedValue { .. }) {
                Some(local.ty.clone())
            } else {
                None
            };
            match types.get(&id) {
                None => {
                    types.insert(id, ty);
                }
                Some(seen) => {
                    let merged = match (seen, &ty) {
                        (
                            Some(TypeConstraint::ManagedValue { ty: seen_ty, .. }),
                            Some(TypeConstraint::ManagedValue { ty: new_ty, .. }),
                        ) if same_instantiation(seen_ty, new_ty) => Some(seen.clone()),
                        _ => None,
                    };
                    types.insert(id, merged.flatten());
                }
            }
        }

        let mut excluded: HashSet<i32> = HashSet::new();
        for lambda in StructuredExpressionWalk::all(body) {
            if matches!(lambda.kind, SemanticExpressionKind::Lambda { .. }) {
                for sub in SemanticExpressionWalk::all(Some(&lambda)) {
                    if let SemanticExpressionKind::Local { id, .. } = &sub.kind {
                        excluded.insert(*id);
                    }
                }
            }
        }
        for statement in Self::statements(body) {
            match &statement {
                StructuredStatement::ForEach {
                    item: Some(item), ..
                } => {
                    if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                        excluded.insert(*id);
                    }
                }
                StructuredStatement::Using { resource, .. } => {
                    if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                        excluded.insert(*id);
                    }
                }
                StructuredStatement::Try {
                    exception: Some(exception),
                    ..
                } => {
                    if let SemanticExpressionKind::Local { id, .. } = &exception.kind {
                        excluded.insert(*id);
                    }
                }
                _ => {}
            }
        }

        types
            .into_iter()
            .filter_map(|(id, ty)| match ty {
                Some(ty) if !excluded.contains(&id) => Some((id, ty)),
                _ => None,
            })
            .collect()
    }

    /// 一处出现的用法：字段的接收者、实参（按形参的值类型）；其余由调用方核对「没被认领」。
    fn classify(expression: &Arc<SemanticExpression>, usages: &mut HashMap<i32, Usage>) {
        match &expression.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } => {
                if let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                    && let Some(usage) = usages.get_mut(id)
                {
                    usage.account(receiver);
                    usage.add_field(key);
                }
            }
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => Self::arguments(arguments, parameter_types, usages),
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => Self::arguments(arguments, parameter_types, usages),
            _ => {}
        }
    }

    fn arguments(
        arguments: &[SemanticExpression],
        parameters: &[TypeConstraint],
        usages: &mut HashMap<i32, Usage>,
    ) {
        for (index, argument) in arguments.iter().enumerate() {
            let SemanticExpressionKind::Local { id, .. } = &argument.kind else {
                continue;
            };
            let Some(usage) = usages.get_mut(id) else {
                continue;
            };
            usage.account(argument);
            let parameter = if !parameters.is_empty() && index < parameters.len() {
                Some(&parameters[index])
            } else {
                None
            };
            let key: Option<TypeKey> = match parameter {
                Some(TypeConstraint::ManagedValue { ty, .. }) => Some(ty.clone()),
                Some(TypeConstraint::ManagedByRef {
                    ty: Some(referenced),
                    direction,
                    ..
                }) if *direction != ByRefDirection::Out => Some(referenced.clone()),
                _ => None,
            };
            usage.argument(key);
        }
    }

    /// T 上读写过的每个字段，在 U 里找相对位移相同、类型相同的那个。
    fn map_fields(
        from: &TypeKey,
        to: &TypeKey,
        used: &[FieldKey],
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Vec<(FieldKey, ValueTypeField)>> {
        let source = lookup.value_type_instance_fields(from, None)?;
        let target = lookup.value_type_instance_fields(to, None)?;
        let mut map: Vec<(FieldKey, ValueTypeField)> = Vec::new();
        for key in used {
            let own = source.iter().find(|field| field.key.name == key.name)?;
            let counterpart = target
                .iter()
                .find(|field| {
                    field.offset == own.offset
                        && TypeConstraintShape::same(Some(&field.ty), Some(&own.ty))
                })
                .cloned()?;
            map.push((key.clone(), counterpart));
        }
        Some(map)
    }

    fn apply(body: &StructuredStatement, plans: &HashMap<i32, Plan>) -> StructuredStatement {
        let mapped = StructuredExpressionMap::map_block(
            body,
            &|expression: Arc<SemanticExpression>| match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if let Some(plan) = plans.get(id) {
                        let mut rewritten = (*expression).clone();
                        rewritten.ty = plan.ty.clone();
                        Arc::new(rewritten)
                    } else {
                        expression
                    }
                }
                SemanticExpressionKind::Field { key, receiver, .. } => {
                    let mut result = expression.clone();
                    if let Some(receiver) = receiver
                        && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                        && let Some(plan) = plans.get(id)
                        && let Some((_, counterpart)) = plan
                            .fields
                            .iter()
                            .find(|(used_key, _)| same_field_key(used_key, key))
                    {
                        let mut rewritten = (*result).clone();
                        if let SemanticExpressionKind::Field { key: slot, .. } = &mut rewritten.kind
                        {
                            *slot = counterpart.key.clone();
                        }
                        rewritten.ty = counterpart.ty.clone();
                        result = Arc::new(rewritten);
                    }
                    result
                }
                _ => expression,
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        // 赋给它的零值跟着换类型。
        Self::zero_retype_block(&mapped, plans)
    }

    fn zero_retype_block(
        block: &StructuredStatement,
        plans: &HashMap<i32, Plan>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return Self::zero_retype_statement(block, plans);
        };
        StructuredStatement::Block {
            statements: Arc::from(
                statements
                    .iter()
                    .map(|statement| Self::zero_retype_statement(statement, plans))
                    .collect::<Vec<_>>(),
            ),
            evidence: evidence.clone(),
        }
    }

    fn zero_retype_statement(
        statement: &StructuredStatement,
        plans: &HashMap<i32, Plan>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: sem,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::zero_retype_assign(sem, plans),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::zero_retype_block(statement, plans),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::zero_retype_block(then, plans)),
                otherwise: otherwise
                    .as_ref()
                    .map(|item| Box::new(Self::zero_retype_block(item, plans))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::zero_retype_block(body, plans)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::zero_retype_block(body, plans)),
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
                initializer: Self::zero_retype_assign(initializer, plans),
                condition: condition.clone(),
                iterator: Self::zero_retype_assign(iterator, plans),
                body: Box::new(Self::zero_retype_block(body, plans)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(Self::zero_retype_block(body, plans)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(Self::zero_retype_block(body, plans)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|item| {
                            if let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = item
                            {
                                StructuredStatement::SwitchCase {
                                    matches: matches.clone(),
                                    body: Box::new(Self::zero_retype_block(body, plans)),
                                    evidence: evidence.clone(),
                                    includes_default: *includes_default,
                                }
                            } else {
                                item.clone()
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::zero_retype_block(default, plans)),
                evidence: evidence.clone(),
            },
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
                body: Box::new(Self::zero_retype_block(body, plans)),
                handler: Box::new(Self::zero_retype_block(handler, plans)),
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

    fn zero_retype_assign(
        assign: &SemanticStatement,
        plans: &HashMap<i32, Plan>,
    ) -> SemanticStatement {
        if let SemanticStatementKind::Assign { target, value } = &assign.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
            && let Some(plan) = plans.get(id)
        {
            let mut rewritten = assign.clone();
            if let SemanticStatementKind::Assign { value: slot, .. } = &mut rewritten.kind {
                let mut zero = (**slot).clone();
                zero.ty = plan.ty.clone();
                *slot = Arc::new(zero);
            }
            return rewritten;
        }
        assign.clone()
    }

    fn assignments(statement: &StructuredStatement) -> Vec<SemanticStatement> {
        let mut output: Vec<SemanticStatement> = Vec::new();
        for item in Self::statements(statement) {
            match &item {
                StructuredStatement::Semantic { statement: sem, .. } => {
                    if matches!(sem.kind, SemanticStatementKind::Assign { .. }) {
                        output.push(sem.clone());
                    }
                }
                StructuredStatement::For {
                    initializer,
                    iterator,
                    ..
                } => {
                    output.push(initializer.clone());
                    output.push(iterator.clone());
                }
                _ => {}
            }
        }
        output
    }

    fn statements(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        let mut output: Vec<StructuredStatement> = vec![statement.clone()];
        let children: Vec<StructuredStatement> = match statement {
            StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let mut children = vec![(**then).clone()];
                if let Some(otherwise) = otherwise {
                    children.push((**otherwise).clone());
                }
                children
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => vec![(**body).clone()],
            StructuredStatement::Switch { cases, default, .. } => {
                let mut children: Vec<StructuredStatement> = cases
                    .iter()
                    .filter_map(|item| {
                        if let StructuredStatement::SwitchCase { body, .. } = item {
                            Some((**body).clone())
                        } else {
                            None
                        }
                    })
                    .collect();
                children.push((**default).clone());
                children
            }
            StructuredStatement::Try { body, handler, .. } => {
                vec![(**body).clone(), (**handler).clone()]
            }
            _ => Vec::new(),
        };
        for child in children.iter() {
            output.extend(Self::statements(child));
        }
        output
    }
}

impl IStructuredResugaringPass for StructuredValueRetypePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Self::rewrite_core(body, context)
    }
}
