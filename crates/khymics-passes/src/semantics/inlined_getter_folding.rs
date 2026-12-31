//! Port of `Khymics.Decompiler/Semantics/InlinedGetterFolding.cs`.
//!
//! NOTE(port): C# passes one adapter object typed as `IInlinedGetterLookup`
//! and casts it to `IInlinedAccessorPolicy` / `IInstanceFieldLookup` /
//! `IMethodReturnTypeLookup` inside. Rust trait objects cannot be cast that
//! way, so `apply` takes the three trait objects separately (the same
//! adapter, viewed through each trait).

use std::cell::{Cell, RefCell};
use rustc_hash::FxHashMap as HashMap;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey, WellKnownBclMembers};

use super::inlined_accessors::{IInlinedAccessorPolicy, InlinedAccessorGate};
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInlinedGetterLookup, IInstanceFieldLookup};
use super::shared_generic_use_folding::SharedGenericUseFolding;
use super::wide_access_evidence::WideAccessEvidence;

#[derive(Clone, Debug)]
pub struct InlinedGetterFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把 il2cpp 内联掉的 getter 调用折回字段读。
pub struct InlinedGetterFolding;

type ExprRef = Arc<SemanticExpression>;

struct Ctx<'a> {
    current: MethodKey,
    return_type: Option<TypeConstraint>,
    lookup: Option<&'a dyn IInlinedGetterLookup>,
    policy: Option<&'a dyn IInlinedAccessorPolicy>,
    fields: Option<&'a dyn IInstanceFieldLookup>,
    folded: Cell<i32>,
    map_getter_cache: RefCell<HashMap<(TypeKey, Arc<str>), Option<MethodKey>>>,
    curated_cache: RefCell<HashMap<(TypeKey, Arc<str>), bool>>,
    wrapping_cache: RefCell<HashMap<(TypeKey, TypeKey), Option<MethodKey>>>,
    value_type_cache: RefCell<HashMap<TypeKey, Option<bool>>>,
    getter_cache: RefCell<HashMap<GetterCacheKey, Option<MethodKey>>>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct GetterCacheKey {
    field: FieldKey,
    is_static: bool,
    receiver_type: Option<TypeConstraint>,
    receiver_is_this: bool,
}

impl<'a> Ctx<'a> {
    fn is_value_type(&self, reference: &TypeKey) -> bool {
        if let Some(cached) = self.value_type_cache.borrow().get(reference) {
            return *cached == Some(true);
        }
        let computed = self
            .fields
            .and_then(|fields| fields.is_value_type(reference, None));
        self.value_type_cache
            .borrow_mut()
            .insert(reference.clone(), computed);
        computed == Some(true)
    }

    fn find_wrapping_getter(&self, owner: &TypeKey, wrapped: &TypeKey) -> Option<MethodKey> {
        let cache_key = (owner.clone(), wrapped.clone());
        if let Some(cached) = self.wrapping_cache.borrow().get(&cache_key) {
            return cached.clone();
        }
        let found = self
            .lookup
            .and_then(|lookup| lookup.find_wrapping_getter(owner, wrapped));
        self.wrapping_cache
            .borrow_mut()
            .insert(cache_key, found.clone());
        found
    }

    fn map_getter(&self, key: &FieldKey) -> Option<MethodKey> {
        let cache_key = (key.declaring_type.clone(), key.name.clone());
        if let Some(cached) = self.map_getter_cache.borrow().get(&cache_key) {
            return cached.clone();
        }
        let found = match self
            .lookup
            .and_then(|lookup| lookup.find_getter(&key.declaring_type, &key.name))
        {
            Some(found) => Some(found),
            None => WellKnownBclMembers::property_getter(key),
        };
        self.map_getter_cache
            .borrow_mut()
            .insert(cache_key, found.clone());
        found
    }

    fn map_getter_curated(&self, key: &FieldKey, found: &MethodKey) -> bool {
        let cache_key = (key.declaring_type.clone(), key.name.clone());
        if let Some(cached) = self.curated_cache.borrow().get(&cache_key) {
            return *cached;
        }
        let known = WellKnownBclMembers::property_getter(key);
        let value = if self
            .lookup
            .is_some_and(|lookup| lookup.find_getter(&key.declaring_type, &key.name).is_some())
        {
            known.is_some_and(|listed| listed.name == found.name)
        } else {
            known.is_some()
        };
        self.curated_cache.borrow_mut().insert(cache_key, value);
        value
    }
}

impl InlinedGetterFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInlinedGetterLookup>,
        policy: Option<&dyn IInlinedAccessorPolicy>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> InlinedGetterFoldingResult {
        let mut candidate = false;
        'scan: for block in &method.blocks {
            for statement in block.statements.iter() {
                if SemanticExpressionWalk::any_statement(statement, &mut |expression| {
                    matches!(&expression.kind, SemanticExpressionKind::Field { .. })
                        || matches!(
                            &expression.ty,
                            TypeConstraint::ManagedReference { .. }
                                | TypeConstraint::ManagedValue { .. }
                        )
                }) {
                    candidate = true;
                    break 'scan;
                }
            }
        }
        if !candidate {
            return InlinedGetterFoldingResult { method, folded: 0 };
        }
        let raw_memory_locals =
            Self::collect_raw_memory_locals(method.blocks.iter().flat_map(|b| b.statements.iter()));
        let ctx = Ctx {
            current: method.method.clone(),
            return_type: Some(method.return_type.clone()),
            lookup,
            policy,
            fields,
            folded: Cell::new(0),
            map_getter_cache: RefCell::new(HashMap::default()),
            curated_cache: RefCell::new(HashMap::default()),
            wrapping_cache: RefCell::new(HashMap::default()),
            value_type_cache: RefCell::new(HashMap::default()),
            getter_cache: RefCell::new(HashMap::default()),
        };
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| Self::rewrite_statement(statement, &ctx, &raw_memory_locals))
                .collect();
            if !SemanticStatement::slice_ptr_eq(&statements, &block.statements) {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        let folded = ctx.folded.get();
        if folded == 0 {
            InlinedGetterFoldingResult { method, folded: 0 }
        } else {
            InlinedGetterFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn raw_store_payload_count(name: &str, value_count: i32, arguments_len: usize) -> usize {
        if value_count > 0 {
            std::cmp::min(value_count as usize, arguments_len)
        } else if name == "store.compound" && arguments_len >= 4 {
            2
        } else {
            std::cmp::min(1, arguments_len)
        }
    }

    fn collect_raw_memory_locals<'a>(
        statements: impl Iterator<Item = &'a SemanticStatement>,
    ) -> IndexSet<i32> {
        let mut locals: IndexSet<i32> = IndexSet::new();
        for statement in statements {
            if let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                value_count,
                ..
            } = &statement.kind
                && matches!(name.as_ref(), "store.compound" | "store.unknown")
            {
                let count = Self::raw_store_payload_count(name, *value_count, arguments.len());
                for argument in arguments.iter().take(count) {
                    if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                        locals.insert(*id);
                    }
                }
                if count < arguments.len()
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[count].kind
                {
                    locals.insert(*id);
                }
            }
            SemanticExpressionWalk::for_each_statement(statement, &mut |expr| {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expr.kind
                    && matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && !arguments.is_empty()
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                {
                    locals.insert(*id);
                }
            });
        }
        locals
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        ctx: &Ctx,
        raw_store_payloads: &IndexSet<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if raw_store_payloads.contains(id)) => {
                statement.clone()
            }
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::wrapped(&target.ty, Self::rewrite(value, ctx), ctx),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite(value, ctx),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(match &ctx.return_type {
                        None => Self::rewrite(value, ctx),
                        Some(return_type) => {
                            Self::wrapped(return_type, Self::rewrite(value, ctx), ctx)
                        }
                    }),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite(value, ctx),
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
                    condition: Self::rewrite(condition, ctx),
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
            } if matches!(name.as_ref(), "store.compound" | "store.unknown") => {
                let payload_count =
                    Self::raw_store_payload_count(name, *value_count, arguments.len());
                if payload_count >= arguments.len() {
                    return statement.clone();
                }
                let new_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .enumerate()
                    .map(|(i, argument)| {
                        if i >= payload_count {
                            (*Self::rewrite(&Arc::new(argument.clone()), ctx)).clone()
                        } else {
                            argument.clone()
                        }
                    })
                    .collect();
                SemanticStatement {
                    kind: SemanticStatementKind::StoreIntrinsic {
                        name: name.clone(),
                        arguments: Arc::from(new_arguments),
                        access_width: *access_width,
                        value_count: *value_count,
                        zero_from: *zero_from,
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Self::rewrite_arguments(arguments, ctx),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    /// 期望值类型、给的却是引用：那是内联掉的包装取值器。
    fn wrapped(expected: &TypeConstraint, value: ExprRef, ctx: &Ctx) -> ExprRef {
        let wrapper: Option<TypeKey> = match expected {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } if ctx.is_value_type(reference) => Some(reference.clone()),
            _ => None,
        };
        let (
            Some(wrapped),
            TypeConstraint::ManagedReference {
                ty: Some(owner), ..
            },
        ) = (wrapper, &value.ty)
        else {
            return value;
        };
        let Some(getter) = ctx.find_wrapping_getter(owner, &wrapped) else {
            return value;
        };
        if InlinedAccessorGate::calls_itself(&getter, &ctx.current, Some(&value)) {
            return value;
        }
        ctx.folded.set(ctx.folded.get() + 1);
        Self::make_call(
            &getter,
            Some(value.clone()),
            Arc::from(Vec::<SemanticExpression>::new()),
            TypeConstraint::ManagedValue {
                ty: wrapped,
                evidence: value.evidence.clone(),
            },
            &value,
            InlinedAccessorKind::Getter,
            None,
            None,
        )
    }

    /// 取值器声明的返回类型；说不出、或带着类型形参 / 共享占位时为空。
    fn declared_return(getter: &MethodKey, ctx: &Ctx) -> Option<TypeConstraint> {
        let declared = ctx
            .fields
            .and_then(|fields| fields.method_return_type(getter))?;
        if matches!(declared, TypeConstraint::Unknown { .. })
            || SharedGenericUseFolding::may_hold_shared_argument(&declared)
            || SharedGenericUseFolding::is_open_type(&declared)
        {
            None
        } else {
            Some(declared)
        }
    }

    fn rewrite_arguments(
        expressions: &Arc<[SemanticExpression]>,
        ctx: &Ctx,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, expression) in expressions.iter().enumerate() {
            if matches!(
                expression.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Parameter { .. }
            ) {
                continue;
            }
            let argument_arc = Arc::new(expression.clone());
            let next = Self::rewrite(&argument_arc, ctx);
            if !Arc::ptr_eq(&next, &argument_arc) {
                let builder = builder.get_or_insert_with(|| expressions.to_vec());
                builder[index] = (*next).clone();
            }
        }
        builder.map(Arc::from).unwrap_or_else(|| expressions.clone())
    }

    fn rewrite(expression: &ExprRef, ctx: &Ctx) -> ExprRef {
        // 带有宽读证据的字段读仍承载跨字段布局信息，不能改写成 getter 调用。
        if let SemanticExpressionKind::Field { .. } = &expression.kind
            && WideAccessEvidence::read(&expression.evidence).is_some_and(|(width, _)| width >= 8)
        {
            return expression.clone();
        }

        if let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &expression.kind
            && (*is_static && receiver.is_none() || (!*is_static && receiver.is_some()))
            && let Some(getter) = Self::getter(key, receiver.as_deref(), *is_static, ctx)
        {
            ctx.folded.set(ctx.folded.get() + 1);
            // 机器码里仍是一次字段读：打标记，按纯加载处理。
            let declaring_instance = key.declaring_type.is_constructed()
                && TypeKey::same_definition(&key.declaring_type, &getter.declaring_type);
            let instantiated_getter =
                if declaring_instance && !getter.declaring_type.is_constructed() {
                    let mut instantiated = getter.clone();
                    instantiated.declaring_type = key.declaring_type.clone();
                    instantiated
                } else {
                    getter.clone()
                };
            let receiver_arc = receiver
                .as_ref()
                .map(|receiver| Self::rewrite(receiver, ctx));
            return Self::make_call(
                &instantiated_getter,
                receiver_arc,
                Arc::from(Vec::<SemanticExpression>::new()),
                Self::declared_return(&instantiated_getter, ctx)
                    .unwrap_or_else(|| expression.ty.clone()),
                expression,
                InlinedAccessorKind::Getter,
                Some(key.clone()),
                if declaring_instance {
                    Some(instantiated_getter.clone())
                } else {
                    None
                },
            );
        }

        // 实例访问器没有、只有静态的形参取值器（读 x.f 就是 M(x)）。
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(owner),
            is_static: false,
        } = &expression.kind
            && let Some(parameter_getter) = InlinedAccessorGate::find_parameter_accessor(
                key,
                Some(owner),
                &ctx.current,
                ctx.policy,
                false,
            )
        {
            ctx.folded.set(ctx.folded.get() + 1);
            return Self::make_call(
                &parameter_getter,
                None,
                Arc::from(vec![(*Self::rewrite(owner, ctx)).clone()]),
                Self::declared_return(&parameter_getter, ctx)
                    .unwrap_or_else(|| expression.ty.clone()),
                expression,
                InlinedAccessorKind::None,
                None,
                None,
            );
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                ..
            } => {
                let next_receiver = receiver.as_ref().map(|r| Self::rewrite(r, ctx));
                let next_arguments = Self::rewrite_arguments(arguments, ctx);
                let wrapped_arguments =
                    Self::wrapped_arguments(parameter_types, &next_arguments, ctx);
                Self::with_call_children(expression, next_receiver, wrapped_arguments)
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let next_receiver = receiver.as_ref().map(|r| Self::rewrite(r, ctx));
                let unchanged = match (&next_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if unchanged {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: next_receiver,
                            is_static: *is_static,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let next_left = Self::rewrite(left, ctx);
                let next_right = Self::rewrite(right, ctx);
                if Arc::ptr_eq(&next_left, left) && Arc::ptr_eq(&next_right, right) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: next_left,
                            right: next_right,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let next_operand = Self::rewrite(operand, ctx);
                if Arc::ptr_eq(&next_operand, operand) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: next_operand,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let next_arguments = Self::rewrite_arguments(arguments, ctx);
                if Arc::ptr_eq(&next_arguments, arguments) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: next_arguments,
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name,
                arguments,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
            } => {
                let next_arguments = Self::rewrite_arguments(arguments, ctx);
                if Arc::ptr_eq(&next_arguments, arguments) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: next_arguments,
                            access: access.clone(),
                            is_slot_address: *is_slot_address,
                            access_width: *access_width,
                            structure_return: structure_return.clone(),
                            calls_resolved_method: *calls_resolved_method,
                            float_registers: float_registers.clone(),
                            argument_registers: argument_registers.clone(),
                            usage_method: usage_method.clone(),
                            usage_field: usage_field.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let next_array = Self::rewrite(array, ctx);
                let next_index = Self::rewrite(index, ctx);
                let next_second = second.as_ref().map(|s| Self::rewrite(s, ctx));
                let second_unchanged = match (&next_second, second) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if Arc::ptr_eq(&next_array, array)
                    && Arc::ptr_eq(&next_index, index)
                    && second_unchanged
                {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: next_array,
                            index: next_index,
                            second: next_second,
                            extra_indices: extra_indices.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                type_parameters,
                structured_body,
            } => {
                let next_body = Self::rewrite_lambda(body, ctx);
                if Arc::ptr_eq(&next_body, body) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Lambda {
                            delegate_type: delegate_type.clone(),
                            parameters: parameters.clone(),
                            body: next_body,
                            graph: graph.clone(),
                            type_parameters: type_parameters.clone(),
                            structured_body: structured_body.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            _ => expression.clone(),
        }
    }

    fn wrapped_arguments(
        parameter_types: &Arc<[TypeConstraint]>,
        arguments: &Arc<[SemanticExpression]>,
        ctx: &Ctx,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() || parameter_types.is_empty() {
            return arguments.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (i, argument) in arguments.iter().enumerate() {
            if i < parameter_types.len() {
                let needs_wrapper = match &parameter_types[i] {
                    TypeConstraint::ManagedValue { .. } => true,
                    TypeConstraint::ManagedReference {
                        ty: Some(reference),
                        ..
                    } => ctx.is_value_type(reference),
                    _ => false,
                };
                if !needs_wrapper {
                    continue;
                }
                let argument_arc = Arc::new(argument.clone());
                let wrapped = Self::wrapped(&parameter_types[i], argument_arc.clone(), ctx);
                if !Arc::ptr_eq(&wrapped, &argument_arc) {
                    let builder = builder.get_or_insert_with(|| arguments.to_vec());
                    builder[i] = (*wrapped).clone();
                }
            }
        }
        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    fn rewrite_lambda(body: &Arc<[SemanticStatement]>, ctx: &Ctx) -> Arc<[SemanticStatement]> {
        if body.is_empty() {
            return body.clone();
        }
        let raw_memory_locals = Self::collect_raw_memory_locals(body.iter());
        let lambda_ctx = Ctx {
            current: ctx.current.clone(),
            return_type: None,
            lookup: ctx.lookup,
            policy: ctx.policy,
            fields: ctx.fields,
            folded: Cell::new(0),
            map_getter_cache: RefCell::new(HashMap::default()),
            curated_cache: RefCell::new(HashMap::default()),
            wrapping_cache: RefCell::new(HashMap::default()),
            value_type_cache: RefCell::new(HashMap::default()),
            getter_cache: RefCell::new(HashMap::default()),
        };
        let mut changed = false;
        let mut rewritten: Vec<SemanticStatement> = Vec::with_capacity(body.len());
        for statement in body.iter() {
            let next = Self::rewrite_statement(statement, &lambda_ctx, &raw_memory_locals);
            if !next.ptr_eq(statement) {
                changed = true;
            }
            rewritten.push(next);
        }
        ctx.folded.set(ctx.folded.get() + lambda_ctx.folded.get());
        if changed {
            Arc::from(rewritten)
        } else {
            body.clone()
        }
    }

    /// 先按名字 / 唯一同型配对；配不上就按本体找（静态字段只走这一路）。
    fn getter(
        field_key: &FieldKey,
        receiver: Option<&SemanticExpression>,
        is_static: bool,
        ctx: &Ctx,
    ) -> Option<MethodKey> {
        let cache_key = GetterCacheKey {
            field: field_key.clone(),
            is_static,
            receiver_type: receiver.map(|receiver| receiver.ty.clone()),
            receiver_is_this: matches!(
                receiver.map(|receiver| &receiver.kind),
                Some(SemanticExpressionKind::Parameter { index, .. }) if *index < 0
            ),
        };
        if let Some(cached) = ctx.getter_cache.borrow().get(&cache_key) {
            return cached.clone();
        }
        let computed = Self::getter_uncached(field_key, receiver, is_static, ctx);
        ctx.getter_cache
            .borrow_mut()
            .insert(cache_key, computed.clone());
        computed
    }

    fn getter_uncached(
        field_key: &FieldKey,
        receiver: Option<&SemanticExpression>,
        is_static: bool,
        ctx: &Ctx,
    ) -> Option<MethodKey> {
        if !is_static
            && let Some(paired) = ctx.map_getter(field_key)
            && !InlinedAccessorGate::calls_itself(&paired, &ctx.current, receiver)
            && InlinedAccessorGate::should_resugar(
                field_key,
                receiver,
                &paired,
                &ctx.current,
                ctx.policy,
                false,
                ctx.map_getter_curated(field_key, &paired),
            )
        {
            return Some(paired);
        }
        InlinedAccessorGate::find_verified(
            field_key,
            receiver,
            &ctx.current,
            ctx.policy,
            is_static,
            false,
        )
    }

    fn make_call(
        method: &MethodKey,
        receiver: Option<ExprRef>,
        arguments: Arc<[SemanticExpression]>,
        ty: TypeConstraint,
        origin: &SemanticExpression,
        inlined_accessor: InlinedAccessorKind,
        inlined_field: Option<FieldKey>,
        usage_instance: Option<MethodKey>,
    ) -> ExprRef {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(method.clone()),
                display_name: method.name.clone(),
                receiver,
                arguments,
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                structure_return: None,
                inlined_accessor,
                inlined_field,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: false,
                instance_value_return: None,
                usage_instance,
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            },
            ty,
            evidence: origin.evidence.clone(),
        })
    }

    fn with_call_children(
        expression: &ExprRef,
        receiver: Option<ExprRef>,
        arguments: Arc<[SemanticExpression]>,
    ) -> ExprRef {
        let SemanticExpressionKind::Call {
            method,
            display_name,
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
        } = &expression.kind
        else {
            return expression.clone();
        };
        let old_receiver = match &expression.kind {
            SemanticExpressionKind::Call { receiver, .. } => receiver,
            _ => unreachable!(),
        };
        let old_arguments = match &expression.kind {
            SemanticExpressionKind::Call { arguments, .. } => arguments,
            _ => unreachable!(),
        };
        let receiver_unchanged = match (&receiver, old_receiver) {
            (None, None) => true,
            (Some(next), Some(old)) => Arc::ptr_eq(next, old),
            _ => false,
        };
        if receiver_unchanged && Arc::ptr_eq(&arguments, old_arguments) {
            return expression.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver,
                arguments,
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
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }
}
