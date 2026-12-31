//! Port of `Khymics.Decompiler/Structuring/ValueFunctionTemplates.cs` (273 lines):
//! 纯值函数的模板：被调方自己的体只有一块，单赋值局部代进 return 的值之后，
//! 值只读形参（及其逐层字段）与常量、做浮点算术和纯数学函数（`Mathf.Min`）。
//!
//! NOTE(port): 记录 `ValueFunctionTemplate` 与接口 `IValueFunctionTemplates`
//! 已在 `structuring_options.rs` 声明（参数表为 `Arc<[SemanticExpression]>`，
//! C# 为 `ImmutableArray<SemanticExpression.Parameter>` 的等价面），本文件只加
//! `ValueFunctionTemplates` 类实现：`pub struct ValueFunctionTemplates` +
//! inherent impl + `impl IValueFunctionTemplates`。
//! NOTE(port): C# 构造入参 `IInstanceFieldLookup` / `ITrivialConstructorLookup`
//! 在 Rust 侧 trait 本身没有 `Send + Sync` 超界；为满足
//! `IValueFunctionTemplates: Send + Sync`，本类以
//! `Arc<dyn … + Send + Sync>` 持有后两面（具体适配器以
//! `Arc::new(adapter) as Arc<dyn … + Send + Sync>` 构造）。inherent 面
//! （`extract` / `layout` / `float_fields` / `is_math`）收纯借用面
//! `&dyn IInstanceFieldLookup` / `&dyn ITrivialConstructorLookup`，与 C#
//! 接口入参一致。
//! NOTE(port): C# `ConcurrentDictionary<ulong, ValueFunctionTemplate?>`
//! 收为 `Arc<Mutex<HashMap<u64, Option<ValueFunctionTemplate>>>>`；共享缓存
//! 经 `with_shared_templates` 传入，`new` 自建一份。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use crate::semantics::callee_outlining_facts::ICalleeOutliningFacts;
use crate::semantics::semantic_resolvers::{IInstanceFieldLookup, ITrivialConstructorLookup};

use super::structuring_options::{IValueFunctionTemplates, ValueFunctionTemplate};

/// C# 构造入参的共享缓存面：地址 → 模板（`null` 即抽不出模板）。
pub type SharedValueFunctionTemplates = Arc<Mutex<HashMap<u64, Option<ValueFunctionTemplate>>>>;

/// 由反内联的事实给出模板：候选是 `ICalleeOutliningFacts.StaticFunctions`，
/// 体是同一会话按地址缓存的提升结果，每个方法只抽一次。抽不出模板
/// （多块、有调用 / 存储、读形参以外的东西）的方法不出现。
/// C# `ValueFunctionTemplates`。
pub struct ValueFunctionTemplates {
    facts: Arc<dyn ICalleeOutliningFacts>,
    fields: Arc<dyn IInstanceFieldLookup + Send + Sync>,
    constructors: Arc<dyn ITrivialConstructorLookup + Send + Sync>,
    templates: SharedValueFunctionTemplates,
}

impl ValueFunctionTemplates {
    /// C# `ValueFunctionTemplates(facts, fields, constructors, sharedTemplates = null)`。
    pub fn new(
        facts: Arc<dyn ICalleeOutliningFacts>,
        fields: Arc<dyn IInstanceFieldLookup + Send + Sync>,
        constructors: Arc<dyn ITrivialConstructorLookup + Send + Sync>,
    ) -> Self {
        Self::with_shared_templates(
            facts,
            fields,
            constructors,
            Arc::new(Mutex::new(HashMap::new())),
        )
    }

    /// 带共享缓存构造（C# 的 `sharedTemplates` 面）。
    pub fn with_shared_templates(
        facts: Arc<dyn ICalleeOutliningFacts>,
        fields: Arc<dyn IInstanceFieldLookup + Send + Sync>,
        constructors: Arc<dyn ITrivialConstructorLookup + Send + Sync>,
        shared_templates: SharedValueFunctionTemplates,
    ) -> Self {
        Self {
            facts,
            fields,
            constructors,
            templates: shared_templates,
        }
    }

    /// 从静态方法的提升体抽模板；抽不出时为 `None`。`method` 是写回调用用的方法键。
    /// C# `Extract(body, method, fields, constructors)`。
    pub fn extract(
        body: &SemanticMethod,
        method: &MethodKey,
        fields: &dyn IInstanceFieldLookup,
        constructors: &dyn ITrivialConstructorLookup,
    ) -> Option<ValueFunctionTemplate> {
        if body.blocks.len() != 1 {
            return None;
        }

        let mut definitions: HashMap<i32, SemanticExpression> = HashMap::new();
        let substitute = |expression: Arc<SemanticExpression>,
                          definitions: &HashMap<i32, SemanticExpression>|
         -> Arc<SemanticExpression> {
            SemanticExpressionMap::map(expression, &|node| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && let Some(value) = definitions.get(id)
                {
                    Arc::new(value.clone())
                } else {
                    node
                }
            })
        };

        let mut returned: Option<SemanticExpression> = None;
        // 逐字段写一颗局部再返回（`m.m00 = …; … return m;`：Matrix4x4.Rotate 这种没有逐字段构造器的类型）。
        let mut field_writes: HashMap<i32, HashMap<String, SemanticExpression>> = HashMap::new();
        for statement in body.blocks[0].statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } if matches!(target.kind, SemanticExpressionKind::Local { id, .. } if !definitions.contains_key(&id)) =>
                {
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!("checked above")
                    };
                    let substituted = substitute(value.clone(), &definitions);
                    definitions.insert(*id, (*substituted).clone());
                    continue;
                }
                SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Field { is_static: false, receiver: Some(receiver), .. } if matches!(receiver.kind, SemanticExpressionKind::Local { .. })) =>
                {
                    let SemanticExpressionKind::Field { key: written, .. } = &target.kind else {
                        unreachable!("checked above")
                    };
                    let SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } = &target.kind
                    else {
                        unreachable!("checked above")
                    };
                    let SemanticExpressionKind::Local { id: owner, .. } = &receiver.kind else {
                        unreachable!("checked above")
                    };
                    let substituted = substitute(value.clone(), &definitions);
                    field_writes
                        .entry(*owner)
                        .or_default()
                        .insert(written.name.to_string(), (*substituted).clone());
                    continue;
                }
                SemanticStatementKind::Return {
                    value: Some(return_value),
                } if matches!(&return_value.kind, SemanticExpressionKind::Local { id, .. } if field_writes.contains_key(id)) =>
                {
                    let SemanticExpressionKind::Local { id: result, .. } = &return_value.kind
                    else {
                        unreachable!("checked above")
                    };
                    let members = field_writes.get(result).expect("checked above");
                    return Self::fieldwise_template(body, method, members, fields);
                }
                SemanticStatementKind::Return {
                    value: Some(return_value),
                } => {
                    let substituted = substitute(return_value.clone(), &definitions);
                    returned = Some((*substituted).clone());
                    break;
                }
                _ => return None,
            }
        }

        let returned = returned?;

        // 标量模板要有向量结构才有区分度：根是一次运算、读到向量形参的字段（Vector3.SqrMagnitude 一类）。
        // 恒等（Linear(t) => t）、只对标量做一两次运算的小函数（Square(x) => x * x）会套住调用方里随手写的同形式子，不当模板。
        if matches!(body.return_type, TypeConstraint::Float { .. }) {
            let reads_vector_field = SemanticExpressionWalk::all(Some(&Arc::new(returned.clone())))
                .iter()
                .any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Field { receiver: Some(receiver), .. }
                        if matches!(receiver.kind, SemanticExpressionKind::Parameter { .. })
                            && matches!(receiver.ty, TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedReference { .. }))
                });
            return if Self::arithmetic(&returned)
                && matches!(
                    returned.kind,
                    SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. }
                )
                && reads_vector_field
            {
                Some(ValueFunctionTemplate {
                    method: method.clone(),
                    parameters: Self::parameters_of(body),
                    returns: body.return_type.clone(),
                    names: Arc::from(Vec::<Arc<str>>::new()),
                    components: Arc::from(vec![returned]),
                })
            } else {
                None
            };
        }

        let TypeConstraint::ManagedValue { ty: type_key, .. } = &body.return_type else {
            return None;
        };
        let type_key = type_key.clone();
        let Some((names, scalar)) = Self::layout(&type_key, fields, constructors) else {
            return None;
        };

        // 至少一个分量里有运算：只是搬字段 / 实参的（恒等、工厂、Flatten 一类）会套住调用方里随手写的构造。
        let components: Vec<Option<SemanticExpression>> = names
            .iter()
            .map(|name| Self::component(&returned, &type_key, &names, &scalar, name.as_ref()))
            .collect();
        let has_operation = components.iter().any(|component| {
            matches!(
                component.as_ref().map(|expression| &expression.kind),
                Some(
                    SemanticExpressionKind::Binary { .. }
                        | SemanticExpressionKind::Unary { .. }
                        | SemanticExpressionKind::Call { .. }
                )
            )
        });
        if components
            .iter()
            .all(|component| component.as_ref().is_some_and(Self::arithmetic))
            && has_operation
        {
            Some(ValueFunctionTemplate {
                method: method.clone(),
                parameters: Self::parameters_of(body),
                returns: body.return_type.clone(),
                names: names.clone(),
                components: Arc::from(
                    components
                        .iter()
                        .map(|component| component.as_ref().expect("checked above").clone())
                        .collect::<Vec<_>>(),
                ),
            })
        } else {
            None
        }
    }

    /// 形参表；实例方法的接收者排在最前（序号 -1，写回时是调用的接收者）。
    fn parameters_of(body: &SemanticMethod) -> Arc<[SemanticExpression]> {
        if body.is_static {
            return body.parameters.clone();
        }

        let evidence = body
            .blocks
            .first()
            .and_then(|block| block.statements.first())
            .map(|statement| statement.evidence.clone())
            .unwrap_or_else(khymics_core::evidence::EvidenceSet::empty);
        let this_parameter = SemanticExpression::parameter(
            -1,
            "this",
            TypeConstraint::ManagedValue {
                ty: body.method.declaring_type.clone(),
                evidence: evidence.clone(),
            },
            evidence,
        );
        let mut parameters: Vec<SemanticExpression> = vec![this_parameter];
        parameters.extend(body.parameters.iter().cloned());
        Arc::from(parameters)
    }

    /// 逐字段写出的返回值：字段全是同宽浮点，没写的是 0，至少一个字段是算出来的。
    fn fieldwise_template(
        body: &SemanticMethod,
        method: &MethodKey,
        members: &HashMap<String, SemanticExpression>,
        fields: &dyn IInstanceFieldLookup,
    ) -> Option<ValueFunctionTemplate> {
        let TypeConstraint::ManagedValue { ty: type_key, .. } = &body.return_type else {
            return None;
        };
        let Some((names, scalar)) = Self::float_fields(type_key, fields) else {
            return None;
        };

        let evidence = body
            .blocks
            .first()
            .and_then(|block| block.statements.first())
            .map(|statement| statement.evidence.clone())
            .unwrap_or_else(khymics_core::evidence::EvidenceSet::empty);
        let components: Vec<SemanticExpression> = names
            .iter()
            .map(|name| {
                members
                    .get(name.as_ref())
                    .cloned()
                    .unwrap_or_else(|| SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::F32(0.0),
                            written_to_register: false,
                        },
                        ty: scalar.clone(),
                        evidence: evidence.clone(),
                    })
            })
            .collect();
        let has_operation = components.iter().any(|component| {
            matches!(
                component.kind,
                SemanticExpressionKind::Binary { .. }
                    | SemanticExpressionKind::Unary { .. }
                    | SemanticExpressionKind::Call { .. }
            )
        });
        if components.iter().all(Self::arithmetic) && has_operation {
            Some(ValueFunctionTemplate {
                method: method.clone(),
                parameters: Self::parameters_of(body),
                returns: body.return_type.clone(),
                names,
                components: Arc::from(components),
            })
        } else {
            None
        }
    }

    /// 值类型的实例字段全是同宽浮点时，按偏移排的字段名与分量类型。
    /// C# `FloatFields(type, fields)`。
    pub fn float_fields(
        ty: &TypeKey,
        fields: &dyn IInstanceFieldLookup,
    ) -> Option<(Arc<[Arc<str>]>, TypeConstraint)> {
        let layout = fields.value_type_instance_fields(ty, Some(ty))?;
        if layout.len() < 2
            || !layout
                .iter()
                .all(|field| matches!(field.ty, TypeConstraint::Float { .. }))
        {
            return None;
        }
        let mut widths: Vec<i32> = layout
            .iter()
            .map(|field| match &field.ty {
                TypeConstraint::Float { width, .. } => *width,
                _ => unreachable!("checked above"),
            })
            .collect();
        widths.dedup();
        // C# `Distinct().Count() == 1`：宽度去重后只剩一种。
        let mut distinct_widths = widths.clone();
        distinct_widths.sort_unstable();
        distinct_widths.dedup();
        if distinct_widths.len() != 1 {
            return None;
        }

        let mut ordered: Vec<_> = layout.iter().collect();
        ordered.sort_by_key(|field| field.offset);
        let names: Vec<Arc<str>> = ordered.iter().map(|field| field.key.name.clone()).collect();
        Some((Arc::from(names), layout[0].ty.clone()))
    }

    /// 值类型、实例字段全是同宽浮点、有按布局顺序逐个写它们的平凡构造器时，按偏移排的字段名与分量类型。
    /// C# `Layout(type, fields, constructors)`。
    pub fn layout(
        ty: &TypeKey,
        fields: &dyn IInstanceFieldLookup,
        constructors: &dyn ITrivialConstructorLookup,
    ) -> Option<(Arc<[Arc<str>]>, TypeConstraint)> {
        let layout = fields.value_type_instance_fields(ty, Some(ty))?;
        if layout.len() < 2
            || !layout
                .iter()
                .all(|field| matches!(field.ty, TypeConstraint::Float { .. }))
        {
            return None;
        }
        let mut distinct_widths: Vec<i32> = layout
            .iter()
            .map(|field| match &field.ty {
                TypeConstraint::Float { width, .. } => *width,
                _ => unreachable!("checked above"),
            })
            .collect();
        distinct_widths.sort_unstable();
        distinct_widths.dedup();
        if distinct_widths.len() != 1 {
            return None;
        }

        let mut ordered: Vec<_> = layout.iter().collect();
        ordered.sort_by_key(|field| field.offset);
        let names: Vec<Arc<str>> = ordered.iter().map(|field| field.key.name.clone()).collect();
        let names_arc: Arc<[Arc<str>]> = Arc::from(names);
        let assigned = constructors.trivial_constructor_fields(ty, layout.len() as i32)?;
        if assigned.len() == names_arc.len()
            && assigned
                .iter()
                .zip(names_arc.iter())
                .all(|(field, name)| &field.name == name)
        {
            Some((names_arc, layout[0].ty.clone()))
        } else {
            None
        }
    }

    /// 向量值 `value` 的 `name` 分量；不认得的形状为 `None`。
    fn component(
        value: &SemanticExpression,
        ty: &TypeKey,
        names: &Arc<[Arc<str>]>,
        scalar: &TypeConstraint,
        name: &str,
    ) -> Option<SemanticExpression> {
        fn read(
            owner: &SemanticExpression,
            ty: &TypeKey,
            scalar: &TypeConstraint,
            name: &str,
        ) -> SemanticExpression {
            SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: FieldKey::new(ty.clone(), name),
                    receiver: Some(Arc::new(owner.clone())),
                    is_static: false,
                },
                ty: scalar.clone(),
                evidence: owner.evidence.clone(),
            }
        }

        fn vector(operand: &SemanticExpression, ty: &TypeKey) -> bool {
            matches!(&operand.ty, TypeConstraint::ManagedValue { ty: owner, .. } if TypeKey::same_definition(owner, ty))
        }

        fn member(
            members: &[FieldKey],
            arguments: &[SemanticExpression],
            scalar: &TypeConstraint,
            evidence: &khymics_core::evidence::EvidenceSet,
            name: &str,
        ) -> SemanticExpression {
            for at in 0..members.len() {
                if members[at].name.as_ref() == name {
                    return arguments[at].clone();
                }
            }

            SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F32(0.0),
                    written_to_register: false,
                },
                ty: scalar.clone(),
                evidence: evidence.clone(),
            }
        }

        fn binary(
            op: &str,
            left: Option<SemanticExpression>,
            right: Option<SemanticExpression>,
            evidence: &khymics_core::evidence::EvidenceSet,
        ) -> Option<SemanticExpression> {
            let (left, right) = (left?, right?);
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(op),
                    left: Arc::new(left.clone()),
                    right: Arc::new(right),
                },
                ty: left.ty.clone(),
                evidence: evidence.clone(),
            })
        }

        match &value.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } if members.is_empty()
                && TypeKey::same_definition(object_type, ty)
                && arguments.len() == names.len() =>
            {
                let index = names
                    .iter()
                    .position(|candidate| candidate.as_ref() == name)
                    .expect("name in names");
                Some(arguments[index].clone())
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } if !members.is_empty() && TypeKey::same_definition(object_type, ty) => {
                Some(member(members, arguments, scalar, &value.evidence, name))
            }
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Field { .. }
                if vector(value, ty) =>
            {
                Some(read(value, ty, scalar, name))
            }
            SemanticExpressionKind::Call {
                method: Some(method_key),
                arguments,
                ..
            } if method_key.name.as_ref() == "op_Addition"
                && arguments.len() == 2
                && vector(value, ty) =>
            {
                binary(
                    "+f",
                    Self::component(&arguments[0], ty, names, scalar, name),
                    Self::component(&arguments[1], ty, names, scalar, name),
                    &value.evidence,
                )
            }
            SemanticExpressionKind::Call {
                method: Some(method_key),
                arguments,
                ..
            } if method_key.name.as_ref() == "op_Subtraction"
                && arguments.len() == 2
                && vector(value, ty) =>
            {
                binary(
                    "-f",
                    Self::component(&arguments[0], ty, names, scalar, name),
                    Self::component(&arguments[1], ty, names, scalar, name),
                    &value.evidence,
                )
            }
            SemanticExpressionKind::Call {
                method: Some(method_key),
                arguments,
                ..
            } if method_key.name.as_ref() == "op_UnaryNegation"
                && arguments.len() == 1
                && vector(value, ty) =>
            {
                Self::component(&arguments[0], ty, names, scalar, name).map(|negated| {
                    SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("-"),
                            operand: Arc::new(negated.clone()),
                        },
                        ty: negated.ty.clone(),
                        evidence: value.evidence.clone(),
                    }
                })
            }
            SemanticExpressionKind::Call {
                method: Some(method_key),
                arguments,
                ..
            } if method_key.name.as_ref() == "op_Multiply"
                && arguments.len() == 2
                && vector(value, ty) =>
            {
                if vector(&arguments[0], ty) {
                    binary(
                        "*f",
                        Self::component(&arguments[0], ty, names, scalar, name),
                        Some(arguments[1].clone()),
                        &value.evidence,
                    )
                } else {
                    binary(
                        "*f",
                        Some(arguments[0].clone()),
                        Self::component(&arguments[1], ty, names, scalar, name),
                        &value.evidence,
                    )
                }
            }
            SemanticExpressionKind::Call {
                method: Some(method_key),
                arguments,
                ..
            } if method_key.name.as_ref() == "op_Division"
                && arguments.len() == 2
                && vector(value, ty)
                && vector(&arguments[0], ty) =>
            {
                binary(
                    "/f",
                    Self::component(&arguments[0], ty, names, scalar, name),
                    Some(arguments[1].clone()),
                    &value.evidence,
                )
            }
            _ => None,
        }
    }

    /// 只读形参（逐层字段）与常量、做浮点四则与取负。
    fn arithmetic(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } => {
                matches!(receiver.kind, SemanticExpressionKind::Parameter { .. })
                    || (matches!(receiver.kind, SemanticExpressionKind::Field { .. })
                        && Self::arithmetic(receiver.as_ref()))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") => {
                Self::arithmetic(left.as_ref()) && Self::arithmetic(right.as_ref())
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                Self::arithmetic(operand.as_ref())
            }
            SemanticExpressionKind::Call { .. } if Self::is_math(expression) => {
                let SemanticExpressionKind::Call { arguments, .. } = &expression.kind else {
                    unreachable!("checked above")
                };
                arguments.iter().all(Self::arithmetic)
            }
            _ => false,
        }
    }

    /// 纯数学函数（`Vector3.Min` 的体就是三次 `Mathf.Min`）：只看实参、没有副作用。
    /// C# `IsMath(call)` internal 面。
    pub fn is_math(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            receiver: None,
            method: Some(method_key),
            ..
        } = &expression.kind
        else {
            return false;
        };

        matches!(
            method_key.declaring_type.name.as_ref(),
            "Mathf" | "Math" | "MathF"
        ) && matches!(
            method_key.name.as_ref(),
            "Min" | "Max" | "Abs" | "Sqrt" | "Sign" | "Clamp" | "Clamp01"
        ) && matches!(
            method_key.declaring_type.namespace.as_ref(),
            "UnityEngine" | "System"
        )
    }
}

impl IValueFunctionTemplates for ValueFunctionTemplates {
    /// 调用方可以写回的纯值函数模板：声明在 `owner` 上的静态方法（按元数据界定，不按名字）。
    /// C# `Functions(caller, owner)`。
    fn functions(&self, caller: &MethodKey, owner: &TypeKey) -> Vec<ValueFunctionTemplate> {
        let mut result: Vec<ValueFunctionTemplate> = Vec::new();
        let candidates: Vec<_> = self
            .facts
            .static_functions(caller, owner)
            .into_iter()
            .chain(self.facts.value_methods(caller, owner).into_iter())
            .collect();
        for candidate in candidates.iter() {
            let cached = {
                let templates = self
                    .templates
                    .lock()
                    .expect("value function templates poisoned");
                templates.get(&candidate.address).cloned()
            };
            let template = match cached {
                Some(template) => template,
                None => {
                    let extracted = if self.facts.may_be_value_function_template(candidate) {
                        self.facts.body(candidate).and_then(|body| {
                            Self::extract(
                                &body,
                                &candidate.method,
                                &*self.fields,
                                &*self.constructors,
                            )
                        })
                    } else {
                        None
                    };
                    self.templates
                        .lock()
                        .expect("value function templates poisoned")
                        .insert(candidate.address, extracted.clone());
                    extracted
                }
            };

            if let Some(template) = template {
                result.push(template);
            }
        }

        result
    }
}
