//! Port of `Khymics.Decompiler/Semantics/GenericReceiverSignatureTyping.cs`.
//!
//! 调用在泛型实例上时，按接收者的静态类型重新代换被调方法的签名。
//! il2cpp 让同形的实例化共享一份代码：`Dictionary<MESSAGE_LANGUAGE, string>` 走的是枚举键擦成 int、
//! 引用值擦成 object 的那份，调用点带来的形参类型也就是擦过的 `int` / `object`。发射层照它给实参补
//! `(int)lang`，而源码里那张表的 TKey 是枚举——编译不过（CS1503）。接收者（字段、局部）的静态类型带着
//! 真实实参，被调方法声明在这个泛型定义上时，把形参 / 返回类型里的 VAR 换成这些实参，就是源码看到的签名。
//! 判据只用 metadata 的签名与类型实参；被调方法不是声明在接收者类型定义上（继承来的）时不动。
//! 返回类型只在调用自己的类型是擦过的弱类型（未知 / object / 无键引用）时才换。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::semantic_resolvers::{IInstanceFieldLookup, IMethodReturnTypeLookup};
use super::shared_generic_placeholders;
use super::shared_generic_use_folding::SharedGenericUseFolding;

pub struct GenericReceiverSignatureTyping;

type RetypedMap = HashMap<usize, TypeConstraint>;

impl GenericReceiverSignatureTyping {
    /// 帧分析之前那一次：只纠正记错了实例的返回类型（相同代码折叠）。帧引擎按它算字段，错了就全错。
    pub fn correct_recorded_instances(
        method: SemanticMethod,
        lookup: Option<&dyn IMethodReturnTypeLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        // 接结果的局部换了类型，以它为接收者的下一次调用才纠得到：一轮纠一层，到不动点为止（封顶 8 防意外）。
        let mut current = method;
        for _round in 0..8 {
            let next = Self::correct_recorded_instances_once(&current, lookup);
            if Self::same_method(&next, &current) {
                break;
            }
            current = next;
        }
        current
    }

    fn correct_recorded_instances_once(
        method: &SemanticMethod,
        lookup: &dyn IMethodReturnTypeLookup,
    ) -> SemanticMethod {
        let changed = RefCell::new(false);
        let retyped: RefCell<RetypedMap> = RefCell::new(HashMap::new());
        let result = SemanticExpressionMap::map_method(method, &|expression| {
            let SemanticExpressionKind::Call {
                method: Some(callee),
                receiver: Some(receiver),
                ..
            } = &expression.kind
            else {
                return expression;
            };
            let Some(receiver_type) = Self::constructed_type(&receiver.ty) else {
                return expression;
            };
            if !TypeKey::same_definition(&callee.declaring_type, &receiver_type) {
                return expression;
            }
            let mut exact_callee = callee.clone();
            exact_callee.declaring_type = receiver_type.clone();
            if let Some(returned) = lookup.method_return_type(&exact_callee)
                && Self::is_other_instance_of(&expression.ty, &returned)
                // 两边只差共享占位：那是共享实现的擦除，不是记错了实例，留到后面定型。
                && !Self::is_shared_instance_of(&expression.ty, &returned)
            {
                let rewritten = Self::with_call_type(&expression, returned.clone());
                retyped
                    .borrow_mut()
                    .insert(Arc::as_ptr(&rewritten) as usize, expression.ty.clone());
                *changed.borrow_mut() = true;
                return rewritten;
            }
            expression
        });
        if !*changed.borrow() {
            return method.clone();
        }
        Self::holders(&result, &retyped.borrow())
    }

    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IMethodReturnTypeLookup>,
    ) -> SemanticMethod {
        Self::apply_inner(method, lookup, None)
    }

    /// 双 trait 版本：fields 承担 C# `lookup as IInstanceFieldLookup` 的字段重算与值类型判定。
    pub fn apply_with_fields(
        method: SemanticMethod,
        lookup: Option<&dyn IMethodReturnTypeLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        Self::apply_inner(method, lookup, fields)
    }

    fn apply_inner(
        method: SemanticMethod,
        lookup: Option<&dyn IMethodReturnTypeLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        // 接结果的局部换了类型，下一次以它为接收者的调用才看得见实参：一轮换一层，到不动点为止（封顶 8）。
        let mut current = method;
        for _round in 0..8 {
            let next = Self::placeholder_merges(&Self::apply_once(&current, lookup, fields));
            if Self::same_method(&next, &current) {
                break;
            }
            current = next;
        }
        current
    }

    /// 接收者自己不是泛型，方法声明在别的类型上（`class BloomComponent : PostProcessingComponent<BloomModel>` 上调基类的 `Init(context, T model)`）：
    /// 实参要在它的超类型闭包里找。声明就在它自己身上的没有可代换的。
    fn ordinary_subclass(receiver: &TypeConstraint, callee: &MethodKey) -> Option<TypeKey> {
        let key = match receiver {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => key,
            TypeConstraint::ManagedValue { ty: key, .. } => key,
            _ => return None,
        };
        if key.is_constructed() {
            return None;
        }
        if TypeKey::same_definition(&callee.declaring_type, key) {
            return None;
        }
        Some(key.clone())
    }

    /// 汇合处的局部：调用换成真实类型之后（`Next<GuideId>`），几处赋值都是 GuideId，局部自己还按共享签名定成 `Int32Enum`，
    /// 发射端就两头补转换。赋进来的值里真实类型只有一种时就是它。
    fn placeholder_merges(method: &SemanticMethod) -> SemanticMethod {
        let mut current = method.clone();
        for _round in 0..6 {
            let mut values: HashMap<i32, Vec<TypeConstraint>> = HashMap::new();
            let mut still_shared: HashSet<i32> = HashSet::new();
            for block in &current.blocks {
                for statement in block.statements.iter() {
                    // 还有一路赋进来的就是这份共享实例：真实实参只是其中一路的，不能算成整个局部的。
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && Self::constructed_type(&target.ty).is_some()
                        && TypeConstraintShape::same(Some(&target.ty), Some(&value.ty))
                    {
                        still_shared.insert(*id);
                    }

                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && ((matches!(&target.ty, TypeConstraint::ManagedValue { .. })
                            && Self::is_placeholder_type(&target.ty)
                            && matches!(
                                value.ty,
                                TypeConstraint::ManagedValue { .. } | TypeConstraint::Enum { .. }
                            )
                            && !Self::is_placeholder_type(&value.ty))
                            || Self::is_shared_instance_of(&target.ty, &value.ty))
                    {
                        values.entry(*id).or_default().push(value.ty.clone());
                    }
                }
            }

            let chosen: HashMap<i32, TypeConstraint> = values
                .into_iter()
                .filter(|(id, list)| {
                    !still_shared.contains(id)
                        && list
                            .iter()
                            .all(|ty| TypeConstraintShape::same(Some(ty), list.first()))
                })
                .map(|(id, list)| (id, list[0].clone()))
                .collect();
            if chosen.is_empty() {
                return current;
            }

            current = SemanticExpressionMap::map_method(&current, &|expression| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && let Some(ty) = chosen.get(id)
                {
                    return Arc::new(SemanticExpression {
                        kind: expression.kind.clone(),
                        ty: ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
                expression
            });
        }
        current
    }

    fn apply_once(
        method: &SemanticMethod,
        lookup: &dyn IMethodReturnTypeLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let changed = RefCell::new(false);
        let retyped: RefCell<RetypedMap> = RefCell::new(HashMap::new());
        let exact_results: RefCell<HashSet<usize>> = RefCell::new(HashSet::new());
        let out_locals: RefCell<HashMap<i32, TypeConstraint>> = RefCell::new(HashMap::new());
        let context = method.method.declaring_type.clone();

        let result = SemanticExpressionMap::map_method(method, &|expression| {
            // 数组接收者被细化成具体元素类型后，元素访问仍保留旧的开放 T / FGS 占位时同步细化元素类型。
            if let SemanticExpressionKind::ArrayElement { array, .. } = &expression.kind
                && let TypeConstraint::ManagedReference {
                    ty: Some(arr_key), ..
                } = &array.ty
                && ManagedArrayType::rank_of_name(&arr_key.name) >= 1
                && (Self::is_erased(&expression.ty)
                    || Self::is_placeholder_type(&expression.ty)
                    || SharedGenericUseFolding::is_open_type(&expression.ty)
                    || SharedGenericUseFolding::may_hold_shared_argument(&expression.ty))
            {
                let rank = ManagedArrayType::rank_of_name(&arr_key.name);
                let suffix = ManagedArrayType::rank_suffix(rank);
                let elem_key = TypeKey::with_generic_arguments(
                    arr_key.assembly.clone(),
                    arr_key.namespace.clone(),
                    Arc::from(&arr_key.name[..arr_key.name.len() - suffix.len()]),
                    arr_key.generic_arguments.clone(),
                );
                let closed_elem = if fields
                    .is_some_and(|f| f.is_value_type(&elem_key, Some(&context)) == Some(true))
                {
                    ManagedArrayType::value_constraint_of(&elem_key, &expression.evidence)
                } else {
                    TypeConstraint::ManagedReference {
                        ty: Some(elem_key),
                        evidence: expression.evidence.clone(),
                    }
                };
                if !SharedGenericUseFolding::may_hold_shared_argument(&closed_elem)
                    && !TypeConstraintShape::same(Some(&closed_elem), Some(&expression.ty))
                {
                    *changed.borrow_mut() = true;
                    let typed = Arc::new(SemanticExpression {
                        kind: expression.kind.clone(),
                        ty: closed_elem,
                        evidence: expression.evidence.clone(),
                    });
                    retyped
                        .borrow_mut()
                        .insert(Arc::as_ptr(&typed) as usize, expression.ty.clone());
                    return typed;
                }
            }

            // 泛型实例上的字段，类型按接收者的闭合实例从声明重算。
            if let SemanticExpressionKind::Field {
                key,
                receiver: Some(field_receiver),
                ..
            } = &expression.kind
                && let Some(fields) = fields
                && let Some(field_owner) = Self::constructed_type(&field_receiver.ty)
                && TypeKey::same_definition(&key.declaring_type, &field_owner)
                && let Some(closed_field) =
                    fields.find_instance_field_by_name(&field_owner, &key.name, Some(&context))
                && FieldKey::same_definition(&closed_field.key, key)
                && !TypeConstraintShape::same(Some(&closed_field.ty), Some(&expression.ty))
            {
                *changed.borrow_mut() = true;
                let typed = Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: closed_field.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
                retyped
                    .borrow_mut()
                    .insert(Arc::as_ptr(&typed) as usize, expression.ty.clone());
                return typed;
            }

            if matches!(expression.kind, SemanticExpressionKind::Call { .. })
                && let Some(closed) = Self::with_usage_instance(&expression, lookup)
                    .or_else(|| Self::with_method_arguments(&expression, lookup))
                    .or_else(|| Self::with_inferred_method_arguments(&expression, lookup))
            {
                *changed.borrow_mut() = true;
                if !TypeConstraintShape::same(Some(&closed.ty), Some(&expression.ty)) {
                    retyped
                        .borrow_mut()
                        .insert(Arc::as_ptr(&closed) as usize, expression.ty.clone());
                }
                return closed;
            }

            // 闭合实例的构造：被调的是共享实现的构造，形参按这个实例代换。
            if let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                ..
            } = &expression.kind
                && object_type.is_constructed()
                && members.is_empty()
                && (!parameter_types.is_empty()
                    || arguments.iter().any(|argument| {
                        matches!(argument.kind, SemanticExpressionKind::Constant { .. })
                            && Self::is_placeholder_type(&argument.ty)
                    }))
            {
                let ctor_key = MethodKey::new(object_type.clone(), ".ctor");
                if let Some(constructor) = Self::parameters_on(&ctor_key, object_type, lookup)
                    && constructor.len() == arguments.len()
                    && !Self::same_types(parameter_types, &constructor)
                {
                    *changed.borrow_mut() = true;
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: arguments.clone(),
                            parameter_types: Arc::from(constructor),
                            members: members.clone(),
                            collection_items: Arc::from(Vec::new()),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
            }

            let SemanticExpressionKind::Call {
                method: Some(callee),
                receiver: Some(receiver),
                arguments: call_arguments,
                parameter_types: call_parameter_types,
                ..
            } = &expression.kind
            else {
                return expression;
            };
            let Some(receiver_type) = Self::constructed_type(&receiver.ty)
                .or_else(|| Self::ordinary_subclass(&receiver.ty, callee))
            else {
                return expression;
            };

            // 方法声明在接收者的某个超类型上：按超类型闭包里那个定义的闭合实例代换。
            let instance: Option<TypeKey> =
                if TypeKey::same_definition(&callee.declaring_type, &receiver_type) {
                    Some(receiver_type.clone())
                } else {
                    lookup
                        .closed_supertype(&receiver_type, &callee.declaring_type)
                        .filter(|inherited| {
                            TypeKey::same_definition(&callee.declaring_type, inherited)
                        })
                };
            let Some(closed_instance) = instance else {
                return expression;
            };

            let mut exact = callee.clone();
            exact.declaring_type = closed_instance.clone();

            let mut rewritten = expression.clone();
            // 接收者的实参里有本方法自己的类型形参：量不出体积也照样代换。
            if let Some(parameters) = Self::parameters_on(&exact, &closed_instance, lookup)
                && parameters.len() == call_arguments.len()
                && (call_parameter_types.is_empty()
                    || call_parameter_types.len() == parameters.len())
                && !Self::same_types(call_parameter_types, &parameters)
            {
                rewritten = Self::with_call_parameter_types(&rewritten, Arc::from(parameters));
            }

            let resolved_return = Self::return_on(&exact, &closed_instance, lookup);
            if let Some(returned) = &resolved_return
                && (Self::is_erased(&expression.ty)
                    || Self::is_placeholder_type(&expression.ty)
                    || Self::is_shared_instance_of(&expression.ty, returned)
                    || Self::is_open_definition_of(&expression.ty, returned)
                    || Self::is_other_instance_of(&expression.ty, returned)
                    || Self::from_other_instance(
                        &expression.ty,
                        returned,
                        &closed_instance,
                        &exact,
                        lookup,
                    ))
                && !Self::is_erased(returned)
                && !matches!(returned, TypeConstraint::ManagedValue { ty, .. }
                    if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void")
            {
                rewritten = Self::with_call_type(&rewritten, returned.clone());
            }

            if let Some(closed_result) = &resolved_return
                && TypeConstraintShape::same(Some(&rewritten.ty), Some(closed_result))
            {
                exact_results
                    .borrow_mut()
                    .insert(Arc::as_ptr(&rewritten) as usize);
            }

            if Arc::ptr_eq(&rewritten, &expression) {
                return expression;
            }

            *changed.borrow_mut() = true;
            if rewritten.ty != expression.ty {
                retyped
                    .borrow_mut()
                    .insert(Arc::as_ptr(&rewritten) as usize, expression.ty.clone());
            }

            // out / ref 形参代换出了真实类型（`out Int32Enum` 是 `out GuideId`）：只在这里被写的局部跟着换。
            if let SemanticExpressionKind::Call {
                arguments: rewritten_arguments,
                parameter_types: rewritten_parameters,
                ..
            } = &rewritten.kind
                && !rewritten_parameters.is_empty()
            {
                for index in 0..rewritten_parameters.len().min(rewritten_arguments.len()) {
                    let argument = &rewritten_arguments[index];
                    let param_type = &rewritten_parameters[index];
                    if let SemanticExpressionKind::Local { id: out_id, .. } = &argument.kind
                        && let TypeConstraint::ManagedByRef {
                            ty: Some(referent),
                            evidence: by_ref_evidence,
                            ..
                        } = param_type
                    {
                        let was_placeholder = call_parameter_types.is_empty()
                            || index >= call_parameter_types.len()
                            || matches!(
                                &call_parameter_types[index],
                                TypeConstraint::ManagedByRef { ty: None, .. }
                            )
                            || matches!(&call_parameter_types[index], TypeConstraint::ManagedByRef { ty: Some(was), .. } if Self::is_placeholder(was));
                        if was_placeholder {
                            let closed_ty = if fields.is_some_and(|f| {
                                f.is_value_type(referent, Some(&context)) == Some(true)
                            }) {
                                TypeConstraint::ManagedValue {
                                    ty: referent.clone(),
                                    evidence: by_ref_evidence.clone(),
                                }
                            } else {
                                TypeConstraint::ManagedReference {
                                    ty: Some(referent.clone()),
                                    evidence: by_ref_evidence.clone(),
                                }
                            };
                            out_locals.borrow_mut().insert(*out_id, closed_ty);
                        }
                    }
                }
            }

            rewritten
        });

        if !*changed.borrow() {
            let followed = Self::follow_exact_results(&result, &exact_results.borrow());
            return if Self::same_method(&followed, &result) {
                method.clone()
            } else {
                followed
            };
        }

        let held = Self::holders(
            &Self::follow_exact_results(&result, &exact_results.borrow()),
            &retyped.borrow(),
        );
        if out_locals.borrow().is_empty() {
            return held;
        }
        SemanticExpressionMap::map_method(&held, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(closed) = out_locals.borrow().get(id)
                && Self::is_placeholder_type(&expression.ty)
            {
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: closed.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        })
    }

    /// 声明在闭合实例 `closed_instance` 上的方法的形参。实例的实参里有本方法自己的类型形参时量不出体积，按在作用域里的形参代换。
    fn parameters_on(
        exact: &MethodKey,
        closed_instance: &TypeKey,
        lookup: &dyn IMethodReturnTypeLookup,
    ) -> Option<Arc<[TypeConstraint]>> {
        lookup.method_parameter_types(exact).or_else(|| {
            if closed_instance
                .arguments()
                .iter()
                .any(Self::mentions_type_parameter_key)
            {
                lookup.method_parameter_types_in_scope(exact)
            } else {
                None
            }
        })
    }

    fn return_on(
        exact: &MethodKey,
        closed_instance: &TypeKey,
        lookup: &dyn IMethodReturnTypeLookup,
    ) -> Option<TypeConstraint> {
        lookup.method_return_type(exact).or_else(|| {
            if closed_instance
                .arguments()
                .iter()
                .any(Self::mentions_type_parameter_key)
            {
                lookup.method_return_type_in_scope(exact)
            } else {
                None
            }
        })
    }

    /// 方法级类型实参已知的泛型方法（MethodInfo 证出的 `Array.IndexOf<KeyCode>`）：按它代换声明的形参。
    /// 只换擦过的那几位，声明的类型本身也是擦除时不动。返回值一样。
    fn with_method_arguments(
        call: &Arc<SemanticExpression>,
        lookup: &dyn IMethodReturnTypeLookup,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method: Some(callee),
            arguments: _,
            parameter_types,
            ..
        } = &call.kind
        else {
            return None;
        };
        if !callee.is_constructed() {
            return None;
        }

        let declared_return = lookup
            .method_return_type(callee)
            .or_else(|| lookup.method_return_type_in_scope(callee));
        let returned = match &declared_return {
            Some(declared)
                if (Self::erased_slot(&call.ty) || Self::mentions_type_parameter(&call.ty))
                    && !Self::erased_slot(declared) =>
            {
                declared.clone()
            }
            _ => call.ty.clone(),
        };
        let declared = lookup
            .method_parameter_types(callee)
            .or_else(|| lookup.method_parameter_types_in_scope(callee));
        let closed: Arc<[TypeConstraint]> = if !parameter_types.is_empty()
            && let Some(parameters) = &declared
            && parameters.len() == parameter_types.len()
        {
            Arc::from(
                parameter_types
                    .iter()
                    .enumerate()
                    .map(|(index, current)| {
                        if (Self::erased_slot(current) || Self::mentions_type_parameter(current))
                            && !Self::erased_slot(&parameters[index])
                        {
                            parameters[index].clone()
                        } else {
                            current.clone()
                        }
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            parameter_types.clone()
        };

        if returned == call.ty && (closed.is_empty() || Self::same_types(parameter_types, &closed))
        {
            return None;
        }
        Some(Self::with_call_signature(
            call,
            callee.clone(),
            closed,
            returned,
        ))
    }

    /// 调用带着 usage 说的方法实例（`Call.UsageInstance`：RGCTX 表项里的 MethodSpec）：形参和返回值按它代换。
    fn with_usage_instance(
        call: &Arc<SemanticExpression>,
        lookup: &dyn IMethodReturnTypeLookup,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method: Some(callee),
            receiver,
            arguments,
            parameter_types,
            usage_instance: Some(spec),
            ..
        } = &call.kind
        else {
            return None;
        };

        let parameters: Arc<[TypeConstraint]> = match lookup.method_parameter_types_in_scope(spec) {
            Some(closed) if closed.len() == arguments.len() => closed,
            _ => parameter_types.clone(),
        };
        let returned = match lookup.method_return_type_in_scope(spec) {
            Some(declared)
                if Self::erased_slot(&call.ty) || Self::mentions_type_parameter(&call.ty) =>
            {
                declared
            }
            _ => call.ty.clone(),
        };

        // 静态方法写出来要带声明类型：泛型类的静态方法按 usage 说的那个实例写。
        let mut named = callee.clone();
        if receiver.is_none()
            && spec.declaring_type.is_constructed()
            && TypeKey::same_definition(&callee.declaring_type, &spec.declaring_type)
        {
            named.declaring_type = spec.declaring_type.clone();
        }

        // 能不能推断要对着定义的形参看：只在这一次真把签名换掉（或根本没有实参可供推断）时定。
        let replacing = arguments.is_empty()
            || !Self::same_types(parameter_types, &parameters)
            || !TypeConstraintShape::same(Some(&returned), Some(&call.ty));
        let explicit_arguments = spec.is_constructed()
            && !callee.is_constructed()
            && replacing
            && !Self::inferable_type_arguments(spec, parameter_types);
        if explicit_arguments {
            named.generic_arguments = spec.generic_arguments.clone();
        }

        if TypeConstraintShape::same(Some(&returned), Some(&call.ty))
            && (parameters.is_empty() || Self::same_types(parameter_types, &parameters))
            && named == *callee
        {
            return None;
        }

        let mut changed = Self::with_call_signature(call, named, parameters, returned);
        if explicit_arguments {
            changed = Self::with_call_generic_arguments_proven(&changed);
        }
        Some(changed)
    }

    /// 共享泛型方法调用在 LLVM 死实参消除后丢失了隐藏 `MethodInfo*`（方法键仍停留在 `Mount<object>`），
    /// 形参表里留着被调方自己的未代换方法类型形参：按 ECMA-334 §12.6.3 泛型方法类型推断推出闭合的方法类型实参并重代换。
    fn with_inferred_method_arguments(
        call: &Arc<SemanticExpression>,
        lookup: &dyn IMethodReturnTypeLookup,
    ) -> Option<Arc<SemanticExpression>> {
        // 已持有元数据 UsageInstance（MethodSpec）的调用已由 WithUsageInstance 按精确实例闭合，不再做位置推断。
        let SemanticExpressionKind::Call {
            method: Some(callee),
            display_name,
            arguments,
            parameter_types,
            usage_instance,
            ..
        } = &call.kind
        else {
            return None;
        };
        if usage_instance.is_some()
            || parameter_types.is_empty()
            || parameter_types.len() != arguments.len()
            || !parameter_types.iter().any(Self::mentions_type_parameter)
        {
            return None;
        }

        // 只在方法实参缺失或仍停在共享占位时做泛型方法类型推断；
        // 且当方法实参为空且未带共享后缀时，仅在声明类型本身非泛型且该方法确为泛型定义时触发。
        let has_shared_suffix =
            SharedGenericUseFolding::strip_shared_suffix(&callee.name) != callee.name.as_ref();
        let has_placeholder_args =
            !callee.arguments().is_empty() && callee.arguments().iter().any(Self::is_placeholder);
        let uninstantiated_on_non_generic_owner = callee.arguments().is_empty()
            && callee.declaring_type.arguments().is_empty()
            && (callee.generic_arity > 0 || callee.token.is_none());
        if !has_shared_suffix && !has_placeholder_args && !uninstantiated_on_non_generic_owner {
            return None;
        }

        let mut inferred: HashMap<i32, TypeKey> = HashMap::new();
        for index in 0..parameter_types.len() {
            let param_type = &parameter_types[index];
            if !Self::mentions_type_parameter(param_type) {
                continue;
            }
            if !Self::unify_type_constraint(param_type, &arguments[index].ty, lookup, &mut inferred)
            {
                return None;
            }
        }

        if inferred.is_empty() {
            return None;
        }
        let count = (*inferred.keys().max().unwrap() + 1) as usize;
        if callee.generic_arity > 0 && count as i32 != callee.generic_arity {
            return None;
        }

        let mut args: Vec<TypeKey> = Vec::with_capacity(count);
        for slot in 0..count {
            let bound = inferred.get(&(slot as i32))?;
            if Self::is_placeholder(bound) {
                return None;
            }
            args.push(bound.clone());
        }

        let clean_name = SharedGenericUseFolding::strip_shared_suffix(&callee.name);
        let mut closed_method = callee.clone();
        closed_method.name = Arc::from(clean_name.as_str());
        closed_method.generic_arguments = Arc::from(args);
        let parameters = lookup
            .method_parameter_types(&closed_method)
            .or_else(|| lookup.method_parameter_types_in_scope(&closed_method))?;
        if parameters.len() != parameter_types.len() {
            return None;
        }

        let declared_return = lookup
            .method_return_type(&closed_method)
            .or_else(|| lookup.method_return_type_in_scope(&closed_method));
        let returned = match &declared_return {
            Some(declared)
                if (Self::erased_slot(&call.ty) || Self::mentions_type_parameter(&call.ty))
                    && !Self::erased_slot(declared) =>
            {
                declared.clone()
            }
            _ => call.ty.clone(),
        };

        let mut changed = Self::with_call_signature(call, closed_method, parameters, returned);
        changed = Self::with_call_display_name(
            &changed,
            Arc::from(SharedGenericUseFolding::strip_shared_suffix(display_name).as_str()),
        );
        Some(changed)
    }

    fn unify_type_constraint(
        pattern: &TypeConstraint,
        actual: &TypeConstraint,
        lookup: &dyn IMethodReturnTypeLookup,
        bindings: &mut HashMap<i32, TypeKey>,
    ) -> bool {
        let (Some(pat_key), Some(act_key)) = (Self::unwrap_key(pattern), Self::unwrap_key(actual))
        else {
            return true;
        };
        Self::unify_key(&pat_key, &act_key, lookup, bindings)
    }

    fn unwrap_key(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedByRef { ty, .. } => ty.clone(),
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            TypeConstraint::Integer { .. } | TypeConstraint::Float { .. } => {
                ManagedArrayType::key_of(ty)
            }
            _ => None,
        }
    }

    fn unify_key(
        pattern: &TypeKey,
        actual: &TypeKey,
        lookup: &dyn IMethodReturnTypeLookup,
        bindings: &mut HashMap<i32, TypeKey>,
    ) -> bool {
        if let Some(slot) = Self::positional_slot(pattern) {
            if let Some(existing) = bindings.get(&slot) {
                return existing == actual;
            }
            bindings.insert(slot, actual.clone());
            return true;
        }

        let pattern_rank = ManagedArrayType::rank_of_name(&pattern.name);
        if pattern_rank >= 1 && ManagedArrayType::rank_of_name(&actual.name) == pattern_rank {
            let suffix_len = ManagedArrayType::rank_suffix(pattern_rank).len();
            let pat = TypeKey::with_generic_arguments(
                pattern.assembly.clone(),
                pattern.namespace.clone(),
                Arc::from(&pattern.name[..pattern.name.len() - suffix_len]),
                pattern.generic_arguments.clone(),
            );
            let act = TypeKey::with_generic_arguments(
                actual.assembly.clone(),
                actual.namespace.clone(),
                Arc::from(&actual.name[..actual.name.len() - suffix_len]),
                actual.generic_arguments.clone(),
            );
            return Self::unify_key(&pat, &act, lookup, bindings);
        }

        let norm_pat =
            super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(pattern.clone());
        let mut norm_act =
            super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(actual.clone());
        if !TypeKey::same_definition(&norm_pat, &norm_act) {
            match lookup.closed_supertype(&norm_act, &norm_pat) {
                Some(sup) if TypeKey::same_definition(&norm_pat, &sup) => {
                    norm_act =
                        super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(sup);
                }
                _ => return false,
            }
        }

        if norm_pat.arguments().len() != norm_act.arguments().len() {
            return false;
        }
        norm_pat
            .arguments()
            .iter()
            .zip(norm_act.arguments().iter())
            .all(|(p, a)| Self::unify_key(p, a, lookup, bindings))
    }

    fn positional_slot(key: &TypeKey) -> Option<i32> {
        if let Some(slot) = Self::positional_method_type_parameter(key) {
            return Some(slot);
        }
        if !SemanticMethodContext::is_bare_type_parameter(key) {
            return None;
        }
        if key.name.as_ref() == "T" {
            return Some(0);
        }
        if key.name.len() > 1
            && key.name.starts_with('T')
            && let Ok(parsed) = key.name[1..].parse::<i32>()
            && parsed >= 1
        {
            Some(parsed)
        } else {
            None
        }
    }

    /// `FactDbSemanticAdapters.PositionalMethodTypeParameter` 的本地镜像：
    /// `C<T>.M<U>` 的方法级形参独立命名空间 `TM` / `TM1`…。
    fn positional_method_type_parameter(key: &TypeKey) -> Option<i32> {
        if key.assembly.is_empty() && key.namespace.is_empty() && !key.is_constructed() {
            Self::positional_method_type_parameter_name(&key.name)
        } else {
            None
        }
    }

    fn positional_method_type_parameter_name(name: &str) -> Option<i32> {
        if name == "TM" {
            return Some(0);
        }
        if name.starts_with("TM")
            && name.len() > 2
            && let Ok(position) = name[2..].parse::<i32>()
            && position > 0
        {
            Some(position)
        } else {
            None
        }
    }

    /// 方法类型实参都能从实参推断：声明类型不是泛型实例（否则类的 T 与方法的 T 在键上同名，分不清），
    /// 第 k 个方法类型形参（按位置叫 T / T1…）在定义的某个形参类型里出现过。
    fn inferable_type_arguments(spec: &MethodKey, defined: &[TypeConstraint]) -> bool {
        if defined.is_empty() {
            return false;
        }

        if spec.declaring_type.is_constructed() {
            // 双泛型 C<T>.M<U> 的方法级形参使用独立命名空间 TM / TM1…，不与类级 T / T1… 碰撞。
            return (0..spec.arguments().len()).all(|position| {
                let name = if position == 0 {
                    "TM".to_string()
                } else {
                    format!("TM{}", position)
                };
                defined.iter().any(|ty| Self::mentions(ty, &name))
            });
        }

        if (0..spec.arguments().len()).all(|position| {
            let name = if position == 0 {
                "T".to_string()
            } else {
                format!("T{}", position)
            };
            defined.iter().any(|ty| Self::mentions(ty, &name))
        }) {
            return true;
        }

        // 真实元数据名或 1-based T1/T2：收集形参中出现的全部不重复裸类型形参名。
        let mut distinct_bare: HashSet<String> = HashSet::new();
        for ty in defined {
            Self::collect_bare_type_parameters_constraint(ty, &mut distinct_bare);
        }
        distinct_bare.len() == spec.arguments().len()
    }

    fn collect_bare_type_parameters_constraint(ty: &TypeConstraint, names: &mut HashSet<String>) {
        let key = match ty {
            TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedByRef { ty, .. } => ty.clone(),
            _ => None,
        };
        if let Some(key) = key {
            Self::collect_bare_type_parameters(&key, names);
        }
    }

    fn collect_bare_type_parameters(key: &TypeKey, names: &mut HashSet<String>) {
        let rank = ManagedArrayType::rank_of_name(&key.name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            let stripped = TypeKey::with_generic_arguments(
                key.assembly.clone(),
                key.namespace.clone(),
                Arc::from(&key.name[..key.name.len() - suffix.len()]),
                key.generic_arguments.clone(),
            );
            Self::collect_bare_type_parameters(&stripped, names);
            return;
        }

        if SemanticMethodContext::is_bare_type_parameter(key) {
            names.insert(key.name.to_string());
        }
        for arg in key.arguments() {
            Self::collect_bare_type_parameters(arg, names);
        }
    }

    fn mentions(ty: &TypeConstraint, parameter: &str) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::mentions_key(key, parameter)
            }
            TypeConstraint::ManagedValue { ty: key, .. } => Self::mentions_key(key, parameter),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => {
                Self::mentions_key(key, parameter)
            }
            _ => false,
        }
    }

    fn mentions_key(key: &TypeKey, parameter: &str) -> bool {
        let rank = ManagedArrayType::rank_of_name(&key.name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            let stripped = TypeKey::with_generic_arguments(
                key.assembly.clone(),
                key.namespace.clone(),
                Arc::from(&key.name[..key.name.len() - suffix.len()]),
                key.generic_arguments.clone(),
            );
            return Self::mentions_key(&stripped, parameter);
        }

        (SemanticMethodContext::is_bare_type_parameter(key) && key.name.as_ref() == parameter)
            || key
                .arguments()
                .iter()
                .any(|argument| Self::mentions_key(argument, parameter))
    }

    fn mentions_type_parameter(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::mentions_type_parameter_key(key)
            }
            TypeConstraint::ManagedValue { ty: key, .. } => Self::mentions_type_parameter_key(key),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => {
                Self::mentions_type_parameter_key(key)
            }
            _ => false,
        }
    }

    fn mentions_type_parameter_key(key: &TypeKey) -> bool {
        SharedGenericUseFolding::is_type_parameter(key)
            || key
                .arguments()
                .iter()
                .any(Self::mentions_type_parameter_key)
    }

    /// 形参位上共享代码留下的擦除：未知、整数（枚举的底层）、没有类型键的引用、共享占位（object / Int32Enum 一族）或它们的数组。
    fn erased_slot(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Unknown { .. }
            | TypeConstraint::Integer { .. }
            | TypeConstraint::ManagedReference { ty: None, .. } => true,
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                let stripped = TypeKey::with_generic_arguments(
                    key.assembly.clone(),
                    key.namespace.clone(),
                    Arc::from(key.name.replace("[]", "")),
                    key.generic_arguments.clone(),
                );
                Self::is_placeholder(&stripped)
            }
            TypeConstraint::ManagedValue { ty: key, .. } => Self::is_placeholder(key),
            // 枚举占位认出了底层整数时定成枚举约束（`Int32Enum` + i32）：照样是占位。
            TypeConstraint::Enum { ty: key, .. } => Self::is_placeholder(key),
            _ => false,
        }
    }

    /// 只由按接收者代换出来的调用结果定义的局部，自己还是同一泛型定义的另一份实例：局部跟调用走。
    fn follow_exact_results(
        method: &SemanticMethod,
        exact_results: &HashSet<usize>,
    ) -> SemanticMethod {
        if exact_results.is_empty() {
            return method.clone();
        }

        let mut definitions: HashMap<i32, i32> = HashMap::new();
        let mut exact: HashMap<i32, Vec<TypeConstraint>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                *definitions.entry(*id).or_insert(0) += 1;
                if exact_results.contains(&(Arc::as_ptr(value) as usize))
                    && Self::is_other_instance_of(&target.ty, &value.ty)
                {
                    exact.entry(*id).or_default().push(value.ty.clone());
                }
            }
        }

        let chosen: HashMap<i32, TypeConstraint> = exact
            .into_iter()
            .filter(|(id, list)| {
                list.len() as i32 == definitions.get(id).copied().unwrap_or(0)
                    && list
                        .iter()
                        .all(|ty| TypeConstraintShape::same(Some(ty), list.first()))
            })
            .map(|(id, list)| (id, list[0].clone()))
            .collect();
        if chosen.is_empty() {
            return method.clone();
        }
        SemanticExpressionMap::map_method(method, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(ty) = chosen.get(id)
            {
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        })
    }

    /// 只由这一次调用定义、每次出现都还是调用原来那个擦过的类型的局部，跟着调用换成代换出来的类型。
    fn holders(method: &SemanticMethod, retyped: &RetypedMap) -> SemanticMethod {
        if retyped.is_empty() {
            return method.clone();
        }

        let mut definitions: HashMap<i32, i32> = HashMap::new();
        let mut holders: HashMap<i32, (TypeConstraint, TypeConstraint)> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                *definitions.entry(*id).or_insert(0) += 1;
                if let Some(old) = retyped.get(&(Arc::as_ptr(value) as usize)) {
                    holders.insert(*id, (old.clone(), value.ty.clone()));
                }
            }
        }

        let chosen: HashMap<i32, TypeConstraint> = holders
            .into_iter()
            .filter(|(id, (old, _new))| {
                definitions.get(id).copied().unwrap_or(0) == 1
                    && method
                        .blocks
                        .iter()
                        .flat_map(|block| block.statements.iter())
                        .flat_map(SemanticExpressionWalk::all_statement)
                        .filter(|node| {
                            matches!(&node.kind, SemanticExpressionKind::Local { id: nid, .. } if nid == id)
                        })
                        .all(|local| {
                            TypeConstraintShape::same(Some(&local.ty), Some(old))
                                || Self::is_erased(&local.ty)
                                || Self::is_placeholder_type(&local.ty)
                        })
            })
            .map(|(id, (_old, new))| (id, new))
            .collect();
        if chosen.is_empty() {
            return method.clone();
        }
        SemanticExpressionMap::map_method(method, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(ty) = chosen.get(id)
            {
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        })
    }

    fn constructed_type(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } if key.is_constructed() => {
                Some(key.clone())
            }
            TypeConstraint::ManagedValue { ty: key, .. } if key.is_constructed() => {
                Some(key.clone())
            }
            _ => None,
        }
    }

    /// 去掉 `` `N `` 或 `<…>` 写法的类型实参部分，顺便给出写在名字里的元数（没写时为空）。
    fn stem(name: &str) -> (String, Option<i32>) {
        if let Some(angle) = name.find('<')
            && angle > 0
            && name.ends_with('>')
        {
            let inner = &name[angle + 1..name.len() - 1];
            let mut depth = 0i32;
            let mut count = 1i32;
            for ch in inner.chars() {
                match ch {
                    '<' => depth += 1,
                    '>' => depth -= 1,
                    ',' if depth == 0 => count += 1,
                    _ => {}
                }
            }
            return (name[..angle].to_string(), Some(count));
        }
        if let Some(tick) = name.rfind('`')
            && tick > 0
            && let Ok(written) = name[tick + 1..].parse::<i32>()
        {
            return (name[..tick].to_string(), Some(written));
        }
        (name.to_string(), None)
    }

    /// 调用自己的返回类型是同一个泛型定义的共享实例化：类型实参里留着共享占位。
    fn is_shared_instance_of(have: &TypeConstraint, exact: &TypeConstraint) -> bool {
        if std::mem::discriminant(have) != std::mem::discriminant(exact) {
            return false;
        }
        let shared = match have {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => key.clone(),
            TypeConstraint::ManagedValue { ty: key, .. } => key.clone(),
            _ => return false,
        };
        let Some(real) = Self::constructed_type(exact) else {
            return false;
        };
        TypeKey::same_definition(&shared, &real) && Self::erased_from(&shared, &real)
    }

    fn erased_from(shared: &TypeKey, real: &TypeKey) -> bool {
        if !shared.is_constructed() {
            let (_stem, arity) = Self::stem(&shared.name);
            return arity == Some(real.arguments().len() as i32)
                && Self::written_arguments(&shared.name)
                    .iter()
                    .any(|arg| Self::is_placeholder_name(arg));
        }

        if shared.arguments().len() != real.arguments().len()
            || shared.arguments() == real.arguments()
        {
            return false;
        }

        shared
            .arguments()
            .iter()
            .zip(real.arguments().iter())
            .all(|(first, second)| {
                first == second
                    || (Self::is_placeholder(first)
                        && !Self::is_placeholder(second)
                        && !Self::is_primitive(second))
                    || (first.is_constructed()
                        && TypeKey::same_definition(first, second)
                        && Self::erased_from(first, second))
            })
    }

    /// 基元不会被擦成共享占位（占位只顶引用和枚举）。
    fn is_primitive(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "System"
            && matches!(
                key.name.as_ref(),
                "Boolean"
                    | "Char"
                    | "SByte"
                    | "Byte"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "Single"
                    | "Double"
            )
    }

    fn is_placeholder_type(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedValue { ty: value, .. } => Self::is_placeholder(value),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Self::is_placeholder(reference),
            TypeConstraint::Enum {
                ty: enumeration, ..
            } => Self::is_placeholder(enumeration),
            _ => false,
        }
    }

    fn is_placeholder(key: &TypeKey) -> bool {
        FullySharedGenericAbi::is_fully_shared_generic_type(key)
            || ((key.namespace.is_empty() || key.namespace.as_ref() == "System")
                && Self::is_placeholder_name(&key.name))
            || (ManagedArrayType::rank_of_name(&key.name) >= 1 && {
                let rank = ManagedArrayType::rank_of_name(&key.name);
                let suffix = ManagedArrayType::rank_suffix(rank);
                key.name.len() > suffix.len()
                    && Self::is_placeholder(&TypeKey::with_generic_arguments(
                        key.assembly.clone(),
                        key.namespace.clone(),
                        Arc::from(&key.name[..key.name.len() - suffix.len()]),
                        key.generic_arguments.clone(),
                    ))
            })
    }

    fn is_placeholder_name(name: &str) -> bool {
        let mut simple = name.trim();
        if let Some(rest) = simple.strip_prefix("System.") {
            simple = rest;
        }
        if simple.contains('<') {
            Self::written_arguments(simple)
                .iter()
                .any(|arg| Self::is_placeholder_name(arg))
        } else {
            matches!(
                simple,
                "object"
                    | "Object"
                    | "SByteEnum"
                    | "Int16Enum"
                    | "Int32Enum"
                    | "Int64Enum"
                    | "ByteEnum"
                    | "UInt16Enum"
                    | "UInt32Enum"
                    | "UInt64Enum"
            ) || simple == super::fully_shared_generic_abi::ANY_TYPE_NAME
                || simple == super::fully_shared_generic_abi::STRUCT_TYPE_NAME
                || simple == super::fully_shared_generic_abi::ANY_TYPEDEF_NAME
        }
    }

    /// 名字里 `<…>` 写着的顶层类型实参。
    fn written_arguments(name: &str) -> Vec<String> {
        let Some(angle) = name.find('<') else {
            return Vec::new();
        };
        if angle == 0 || !name.ends_with('>') {
            return Vec::new();
        }
        let mut result = Vec::new();
        let mut depth = 0i32;
        let mut start = angle + 1;
        let bytes = name.as_bytes();
        for index in start..bytes.len() - 1 {
            match bytes[index] {
                b'<' => depth += 1,
                b'>' => depth -= 1,
                b',' if depth == 0 => {
                    result.push(name[start..index].to_string());
                    start = index + 1;
                }
                _ => {}
            }
        }
        result.push(name[start..name.len() - 1].to_string());
        result
    }

    /// 调用自己的返回类型是同一个泛型定义的另一份闭合实例：相同代码折叠后这段机器码记在别的实例名下。
    fn is_other_instance_of(have: &TypeConstraint, exact: &TypeConstraint) -> bool {
        std::mem::discriminant(have) == std::mem::discriminant(exact)
            && Self::constructed_type(have).is_some_and(|other| {
                Self::constructed_type(exact).is_some_and(|real| {
                    TypeKey::same_definition(&other, &real) && other.arguments() != real.arguments()
                })
            })
    }

    /// 返回类型随实例变（`TValue get_Current()`），接收者又是逐层没有共享占位的闭合实例：按它代换出来的就是答案。
    fn from_other_instance(
        had: &TypeConstraint,
        returned: &TypeConstraint,
        instance: &TypeKey,
        exact: &MethodKey,
        lookup: &dyn IMethodReturnTypeLookup,
    ) -> bool {
        Self::concrete(instance)
            && match returned {
                TypeConstraint::ManagedReference { ty: Some(key), .. } => Self::concrete(key),
                TypeConstraint::ManagedValue { ty: key, .. } => Self::concrete(key),
                TypeConstraint::Enum { ty: key, .. } => Self::concrete(key),
                TypeConstraint::Integer { .. } | TypeConstraint::Float { .. } => true,
                _ => false,
            }
            && !TypeConstraintShape::same(Some(had), Some(returned))
            && !Self::same_type_spelled_differently(had, returned)
            && !(Self::primitive_class(had).is_some_and(|left| {
                Self::primitive_class(returned).as_deref() == Some(left.as_str())
            }))
            && lookup.return_type_varies_with_instance(exact)
    }

    /// 同一个类型的两种拼法：定义相同、实参逐个相同就是同一个，不是别的实例。
    fn same_type_spelled_differently(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::ManagedReference { ty: Some(a), .. },
                TypeConstraint::ManagedReference { ty: Some(b), .. },
            ) => Self::same_key_loosely(a, b),
            (
                TypeConstraint::ManagedValue { ty: a, .. },
                TypeConstraint::ManagedValue { ty: b, .. },
            ) => Self::same_key_loosely(a, b),
            _ => false,
        }
    }

    fn same_key_loosely(left: &TypeKey, right: &TypeKey) -> bool {
        TypeKey::same_definition(left, right)
            && left.arguments().len() == right.arguments().len()
            && left
                .arguments()
                .iter()
                .zip(right.arguments().iter())
                .all(|(a, b)| Self::same_key_loosely(a, b))
    }

    /// 逐层没有共享占位（object、Int32Enum 一族都可能是擦出来的），名字里写着的实参也算。
    fn concrete(key: &TypeKey) -> bool {
        !Self::is_placeholder(key)
            && !Self::written_arguments(&key.name)
                .iter()
                .any(|arg| Self::is_placeholder_name(arg))
            && (key.arguments().is_empty() || key.arguments().iter().all(Self::concrete))
    }

    fn primitive_class(ty: &TypeConstraint) -> Option<String> {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => Some("Boolean".to_string()),
            TypeConstraint::Integer {
                is_character: true, ..
            } => Some("Char".to_string()),
            TypeConstraint::Integer { width, .. } => Some(format!("Int{}", width)),
            TypeConstraint::Float { width, .. } => Some(format!("Float{}", width)),
            TypeConstraint::ManagedValue { ty: key, .. } if key.namespace.as_ref() == "System" => {
                match key.name.as_ref() {
                    "Boolean" => Some("Boolean".to_string()),
                    "Char" => Some("Char".to_string()),
                    "SByte" | "Byte" => Some("Int8".to_string()),
                    "Int16" | "UInt16" => Some("Int16".to_string()),
                    "Int32" | "UInt32" => Some("Int32".to_string()),
                    "Int64" | "UInt64" => Some("Int64".to_string()),
                    "Single" => Some("Float32".to_string()),
                    "Double" => Some("Float64".to_string()),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// 调用自己的返回类型是同一个泛型定义的开放形（`IEnumerator`1`，没有实参）：换上闭合的那个。两边种类（引用 / 值）要一致。
    fn is_open_definition_of(have: &TypeConstraint, exact: &TypeConstraint) -> bool {
        match (have, exact) {
            (
                TypeConstraint::ManagedReference { ty: Some(open), .. },
                TypeConstraint::ManagedReference {
                    ty: Some(closed), ..
                },
            ) => {
                !open.is_constructed()
                    && closed.is_constructed()
                    && Self::is_generic_definition_name(&open.name)
                    && TypeKey::same_definition(open, closed)
            }
            (
                TypeConstraint::ManagedValue { ty: open, .. },
                TypeConstraint::ManagedValue { ty: closed, .. },
            ) => {
                !open.is_constructed()
                    && closed.is_constructed()
                    && Self::is_generic_definition_name(&open.name)
                    && TypeKey::same_definition(open, closed)
            }
            _ => false,
        }
    }

    fn is_generic_definition_name(name: &str) -> bool {
        let (_stem, arity) = Self::stem(name);
        arity.is_some_and(|a| a > 0) && !name.contains('<')
    }

    /// 共享代码擦出来的弱类型：未知、object、没有类型键的引用。
    fn is_erased(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Unknown { .. })
            || matches!(ty, TypeConstraint::ManagedReference { ty: None, .. })
            || matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object")
    }

    fn same_types(left: &[TypeConstraint], right: &[TypeConstraint]) -> bool {
        !left.is_empty()
            && left.len() == right.len()
            && left
                .iter()
                .zip(right.iter())
                .all(|(a, b)| TypeConstraintShape::same(Some(a), Some(b)))
    }

    /// 泛型方法声明返回类型本身就是 object（`object GetData<T>(string)`）时，结果按 T 使用处需要显式转换，
    /// 避免 CS0266/CS0019。metadata 代换类型实参后仍为 object 且实参非 object 即证明声明返回 object。
    pub fn restore_declared_object_returns(
        method: SemanticMethod,
        returns: Option<&dyn IMethodReturnTypeLookup>,
    ) -> SemanticMethod {
        let Some(returns) = returns else {
            return method;
        };
        let changed = Cell::new(false);
        let changed_cell = &changed;
        let blocks: Vec<khymics_core::ir::SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        SemanticExpressionMap::map_statement(statement, &|expression| {
                            if let SemanticExpressionKind::Call {
                                method: Some(key), ..
                            } = &expression.kind
                                && !key.arguments().is_empty()
                                && !matches!(expression.ty, TypeConstraint::Unknown { .. })
                                && !Self::is_system_object_constraint(&expression.ty)
                                && !key
                                    .arguments()
                                    .iter()
                                    .any(SharedGenericUseFolding::is_system_object)
                                && let Some(declared) = returns.method_return_type(key)
                                && Self::is_system_object_constraint(&declared)
                            {
                                changed_cell.set(true);
                                let with_declared =
                                    Self::with_call_type(&expression, declared.clone());
                                return Arc::new(SemanticExpression::new(
                                    SemanticExpressionKind::Unary {
                                        operator: Arc::from("cast"),
                                        operand: with_declared,
                                    },
                                    expression.ty.clone(),
                                    expression.evidence.clone(),
                                ));
                            }
                            expression
                        })
                    })
                    .collect();
                khymics_core::ir::SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                )
            })
            .collect();

        if changed.get() {
            super::access_path_folding::AccessPathFolding::with_blocks(&method, blocks)
        } else {
            method
        }
    }

    fn is_system_object_constraint(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if SharedGenericUseFolding::is_system_object(key))
    }

    // --- Call 节点重建助手 ---

    fn with_call_type(
        call: &Arc<SemanticExpression>,
        ty: TypeConstraint,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: call.kind.clone(),
            ty,
            evidence: call.evidence.clone(),
        })
    }

    fn with_call_parameter_types(
        call: &Arc<SemanticExpression>,
        parameter_types: Arc<[TypeConstraint]>,
    ) -> Arc<SemanticExpression> {
        Self::rebuild_call(call, |kind| {
            let SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
                dispatch,
                structure_return,
                inlined_accessor,
                inlined_field,
                hidden_method_info,
                runtime_method_stack_offset,
                generic_arguments_proven,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
                ..
            } = &kind
            else {
                unreachable!()
            };
            SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments: arguments.clone(),
                dispatch: *dispatch,
                parameter_types,
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            }
        })
    }

    fn with_call_signature(
        call: &Arc<SemanticExpression>,
        method: MethodKey,
        parameter_types: Arc<[TypeConstraint]>,
        ty: TypeConstraint,
    ) -> Arc<SemanticExpression> {
        let rebuilt = Self::rebuild_call(call, |kind| {
            let SemanticExpressionKind::Call {
                display_name,
                receiver,
                arguments,
                dispatch,
                structure_return,
                inlined_accessor,
                inlined_field,
                hidden_method_info,
                runtime_method_stack_offset,
                generic_arguments_proven,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
                ..
            } = &kind
            else {
                unreachable!()
            };
            SemanticExpressionKind::Call {
                method: Some(method.clone()),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments: arguments.clone(),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            }
        });
        Arc::new(SemanticExpression {
            kind: rebuilt.kind.clone(),
            ty,
            evidence: rebuilt.evidence.clone(),
        })
    }

    fn with_call_display_name(
        call: &Arc<SemanticExpression>,
        display_name: Arc<str>,
    ) -> Arc<SemanticExpression> {
        Self::rebuild_call(call, |kind| {
            let SemanticExpressionKind::Call {
                method,
                receiver,
                arguments,
                dispatch,
                parameter_types,
                structure_return,
                inlined_accessor,
                inlined_field,
                hidden_method_info,
                runtime_method_stack_offset,
                generic_arguments_proven,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
                ..
            } = &kind
            else {
                unreachable!()
            };
            SemanticExpressionKind::Call {
                method: method.clone(),
                display_name,
                receiver: receiver.clone(),
                arguments: arguments.clone(),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            }
        })
    }

    fn with_call_generic_arguments_proven(
        call: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        Self::rebuild_call(call, |kind| {
            let SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
                dispatch,
                parameter_types,
                structure_return,
                inlined_accessor,
                inlined_field,
                hidden_method_info,
                runtime_method_stack_offset,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
                ..
            } = &kind
            else {
                unreachable!()
            };
            SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments: arguments.clone(),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: true,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            }
        })
    }

    fn rebuild_call<F>(call: &Arc<SemanticExpression>, rebuild: F) -> Arc<SemanticExpression>
    where
        F: FnOnce(&SemanticExpressionKind) -> SemanticExpressionKind,
    {
        Arc::new(SemanticExpression {
            kind: rebuild(&call.kind),
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        })
    }

    fn same_method(left: &SemanticMethod, right: &SemanticMethod) -> bool {
        // 块里的表达式是 Arc：没改写时指针不变，按指针比不用逐棵表达式树深比。
        left.blocks.len() == right.blocks.len()
            && left
                .blocks
                .iter()
                .zip(right.blocks.iter())
                .all(|(a, b)| {
                    a.id == b.id
                        && a.exception_successors == b.exception_successors
                        && SemanticStatement::slice_ptr_eq(
                            &a.statements,
                            &b.statements,
                        )
                })
            && left.parameters == right.parameters
            && left.return_type == right.return_type
            && left.entry_block_id == right.entry_block_id
    }

    #[allow(dead_code)]
    fn _type_name_marker(ty: &TypeConstraint) -> String {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. }
            | TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                if key.is_constructed() {
                    format!(
                        "{}<{}>",
                        key.name,
                        key.arguments()
                            .iter()
                            .map(|arg| arg.name.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    )
                } else {
                    key.name.to_string()
                }
            }
            TypeConstraint::Enum { ty: key, .. } => format!("enum {}", key.name),
            other => other.variant_name().to_string(),
        }
    }

    #[allow(dead_code)]
    fn _placeholder_erased_from_marker(shared: &[TypeKey], closed: &[TypeKey]) -> bool {
        shared_generic_placeholders::erased_from(shared, closed)
    }
}
