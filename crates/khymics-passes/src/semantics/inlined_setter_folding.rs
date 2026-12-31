//! Port of `Khymics.Decompiler/Semantics/InlinedSetterFolding.cs`.
//!
//! NOTE(port): as in the getter, the C# single adapter object cast to
//! several interfaces becomes three trait-object parameters here.

use std::cell::{Cell, RefCell};
use rustc_hash::FxHashMap as HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::inlined_accessors::{
    IInlinedAccessorPolicy, InlinedAccessorBodies, InlinedAccessorGate,
};
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInlinedGetterLookup, IInstanceFieldLookup};
use super::semantic_substitution::SemanticSubstitution;
use super::semantic_value_stability::SemanticValueStability;

#[derive(Clone, Debug)]
pub struct InlinedSetterFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把 il2cpp 内联掉的 setter 调用折回字段写。
pub struct InlinedSetterFolding;

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;

struct Ctx<'a> {
    current: MethodKey,
    lookup: &'a dyn IInlinedGetterLookup,
    policy: Option<&'a dyn IInlinedAccessorPolicy>,
    fields: Option<&'a dyn IInstanceFieldLookup>,
    definitions: &'a Definitions,
    uses: &'a IndexMap<i32, i32>,
    method: Option<&'a SemanticMethod>,
    stability: RefCell<Option<SemanticValueStability>>,
    folded: Cell<i32>,
    setter_cache: RefCell<HashMap<(TypeKey, Arc<str>), Option<MethodKey>>>,
    setter_result_cache: RefCell<HashMap<SetterCacheKey, (Option<MethodKey>, bool)>>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct SetterCacheKey {
    field: FieldKey,
    is_static: bool,
    receiver_type: Option<TypeConstraint>,
    receiver_is_this: bool,
}

const VOID_TYPE_ASSEMBLY: &str = "mscorlib.dll";

impl<'a> Ctx<'a> {
    fn find_setter(&self, key: &khymics_core::model::FieldKey) -> Option<MethodKey> {
        let cache_key = (key.declaring_type.clone(), key.name.clone());
        if let Some(cached) = self.setter_cache.borrow().get(&cache_key) {
            return cached.clone();
        }
        let found = self.lookup.find_setter(&key.declaring_type, &key.name);
        self.setter_cache
            .borrow_mut()
            .insert(cache_key, found.clone());
        found
    }
}

impl InlinedSetterFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInlinedGetterLookup>,
        policy: Option<&dyn IInlinedAccessorPolicy>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> InlinedSetterFoldingResult {
        let Some(lookup) = lookup else {
            return InlinedSetterFoldingResult { method, folded: 0 };
        };
        let mut candidate = false;
        'scan: for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && (matches!(&target.kind, SemanticExpressionKind::Field { .. })
                        || (Self::is_boolean(&target.ty)
                            && matches!(&value.kind, SemanticExpressionKind::Constant { .. })))
                {
                    candidate = true;
                    break 'scan;
                }
            }
        }
        if !candidate {
            return InlinedSetterFoldingResult { method, folded: 0 };
        }
        let definitions = SemanticDefinitions::collect(&method);
        let mut uses: IndexMap<i32, i32> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            SemanticSubstitution::count_uses_statement(statement, &mut uses);
        }
        let ctx = Ctx {
            current: method.method.clone(),
            lookup,
            policy,
            fields,
            definitions: &definitions,
            uses: &uses,
            method: Some(&method),
            stability: RefCell::new(None),
            folded: Cell::new(0),
            setter_cache: RefCell::new(HashMap::default()),
            setter_result_cache: RefCell::new(HashMap::default()),
        };
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .map(|(index, statement)| {
                    Self::rewrite_statement(statement, block.id, index as i32, &ctx)
                })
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
            InlinedSetterFoldingResult { method, folded: 0 }
        } else {
            InlinedSetterFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn bump(ctx: &Ctx) {
        ctx.folded.set(ctx.folded.get() + 1);
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        block_id: i32,
        statement_index: i32,
        ctx: &Ctx,
    ) -> SemanticStatement {
        // Assign to a field: try the paired/verified setter, then transforming templates.
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
                ..
            } = &target.kind
            && (*is_static && receiver.is_none() || (!*is_static && receiver.is_some()))
            && !Self::is_partial_aggregate_store(value, &target.ty, ctx)
        {
            let (setter, paired) = Self::setter(key, receiver.as_deref(), *is_static, ctx);
            if setter.is_some() || paired {
                if let Some(setter) = setter {
                    Self::bump(ctx);
                    let mut folded_value = Self::rewrite(value, ctx);
                    if Self::is_boolean(&target.ty)
                        && let Some(truth) = Self::as_boolean_literal(&folded_value)
                    {
                        folded_value = truth;
                    }
                    let declaring_instance = key.declaring_type.is_constructed()
                        && TypeKey::same_definition(&key.declaring_type, &setter.declaring_type);
                    let instantiated =
                        if declaring_instance && !setter.declaring_type.is_constructed() {
                            let mut instantiated = setter.clone();
                            instantiated.declaring_type = key.declaring_type.clone();
                            instantiated
                        } else {
                            setter.clone()
                        };
                    let call = Self::make_setter_call(
                        &instantiated,
                        receiver.as_ref().map(|r| Self::rewrite(r, ctx)),
                        folded_value,
                        &target.ty,
                        statement,
                        declaring_instance.then(|| instantiated.clone()),
                        key.clone(),
                    );
                    return SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: call },
                        evidence: statement.evidence.clone(),
                    };
                }
                // 配上了但闸门没放行（或名字配上但本体非平凡）：先试纯变换模板。
                if let Some(transformed) = Self::try_fold_transforming_setter(
                    statement,
                    key,
                    receiver.as_deref(),
                    *is_static,
                    block_id,
                    statement_index,
                    ctx,
                ) {
                    return transformed;
                }
                // 留成字段写时，bool 字段的 true/false 也得补上。
                if Self::is_boolean(&target.ty)
                    && matches!(
                        &value.kind,
                        SemanticExpressionKind::Constant {
                            value: ConstValue::Bool(_),
                            ..
                        }
                    ) == false
                    && Self::as_boolean_literal(value).is_some()
                {
                    Self::bump(ctx);
                    return SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Self::rewrite(target, ctx),
                            value: Self::as_boolean_literal(value).unwrap(),
                        },
                        evidence: statement.evidence.clone(),
                    };
                }
                return SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Self::rewrite(target, ctx),
                        value: Self::rewrite(value, ctx),
                    },
                    evidence: statement.evidence.clone(),
                };
            }
        }

        // 未按名字配出 setter 的不可访问字段同样尝试纯变换 setter 模板。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
                ..
            } = &target.kind
            && (*is_static && receiver.is_none() || (!*is_static && receiver.is_some()))
            && !Self::is_partial_aggregate_store(value, &target.ty, ctx)
            && let Some(transformed) = Self::try_fold_transforming_setter(
                statement,
                key,
                receiver.as_deref(),
                *is_static,
                block_id,
                statement_index,
                ctx,
            )
        {
            return transformed;
        }

        // 单字段结构体唯一的字段被写就是整颗被写：静态工厂收成 `x = M(v)`。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
                ..
            } = &target.kind
            && matches!(
                receiver.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
                    | SemanticExpressionKind::Parameter { .. }
            )
            && !Self::is_partial_aggregate_store(value, &target.ty, ctx)
            && let Some(factory) = InlinedAccessorGate::find_parameter_accessor(
                key,
                Some(receiver),
                &ctx.current,
                ctx.policy,
                true,
            )
        {
            Self::bump(ctx);
            let call = Self::make_call_plain(
                &factory,
                None,
                vec![(*Self::rewrite(value, ctx)).clone()],
                receiver.ty.clone(),
                statement,
                InlinedAccessorKind::None,
                None,
                None,
                Arc::from(vec![target.ty.clone()]),
            );
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::rewrite(receiver, ctx),
                    value: call,
                },
                evidence: statement.evidence.clone(),
            };
        }

        // 配不上 setter 的 bool 字段：整数常量写进去就是 true / false。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && Self::is_boolean(&target.ty)
            && Self::as_boolean_literal(value).is_some()
        {
            Self::bump(ctx);
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::rewrite(target, ctx),
                    value: Self::as_boolean_literal(value).unwrap(),
                },
                evidence: statement.evidence.clone(),
            };
        }

        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::rewrite(target, ctx),
                    value: Self::rewrite(value, ctx),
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
                    value: Some(Self::rewrite(value, ctx)),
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

    #[allow(clippy::too_many_arguments)]
    fn try_fold_transforming_setter(
        statement: &SemanticStatement,
        key: &khymics_core::model::FieldKey,
        receiver: Option<&SemanticExpression>,
        is_static: bool,
        block_id: i32,
        statement_index: i32,
        ctx: &Ctx,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
            return None;
        };
        let mut resolved_local_id: Option<i32> = None;
        let mut rhs_for_match = value.clone();
        if let SemanticExpressionKind::Local { id, .. } = &value.kind
            && let Some(rhs_def) = ctx.definitions.get(id)
        {
            resolved_local_id = Some(*id);
            rhs_for_match = rhs_def.clone();
        }
        for candidate in InlinedAccessorGate::find_transforming_setters(
            key,
            receiver,
            &ctx.current,
            ctx.policy,
            is_static,
        ) {
            let Some(mut matched_arg) = InlinedAccessorBodies::try_unify_parameter_template(
                &candidate.value_template,
                &rhs_for_match,
            ) else {
                continue;
            };
            // 经局部定义展开 rhs 时，必须验证副作用与稳定性。
            if let Some(source_id) = resolved_local_id {
                let Some(method) = ctx.method else {
                    continue;
                };
                if ctx.uses.get(&source_id).copied().unwrap_or(0) > 1
                    && SemanticSubstitution::writes(&matched_arg, false)
                {
                    continue;
                }
                let mut stability = ctx.stability.borrow_mut();
                let stability =
                    stability.get_or_insert_with(|| SemanticValueStability::new(method));
                if !stability.is_unchanged_since_assigned(
                    source_id,
                    &matched_arg,
                    block_id,
                    statement_index,
                ) {
                    continue;
                }
            }
            Self::bump(ctx);
            matched_arg = Self::rewrite(&matched_arg, ctx);
            if Self::is_boolean(&candidate.parameter_type)
                && let Some(truth) = Self::as_boolean_literal(&matched_arg)
            {
                matched_arg = truth;
            }
            let declaring_instance = key.declaring_type.is_constructed()
                && TypeKey::same_definition(&key.declaring_type, &candidate.method.declaring_type);
            let instantiated =
                if declaring_instance && !candidate.method.declaring_type.is_constructed() {
                    let mut instantiated = candidate.method.clone();
                    instantiated.declaring_type = key.declaring_type.clone();
                    instantiated
                } else {
                    candidate.method.clone()
                };
            let call = Self::make_setter_call_typed(
                &instantiated,
                receiver.map(|r| Self::rewrite(&Arc::new(r.clone()), ctx)),
                matched_arg,
                candidate.parameter_type.clone(),
                statement,
                declaring_instance.then(|| instantiated.clone()),
                key.clone(),
            );
            return Some(SemanticStatement {
                kind: SemanticStatementKind::Expression { value: call },
                evidence: statement.evidence.clone(),
            });
        }
        None
    }

    /// 返回 (setter, paired)：paired 表示按名字配上了、只是闸门没放行。
    fn setter(
        key: &khymics_core::model::FieldKey,
        receiver: Option<&SemanticExpression>,
        is_static: bool,
        ctx: &Ctx,
    ) -> (Option<MethodKey>, bool) {
        let cache_key = SetterCacheKey {
            field: key.clone(),
            is_static,
            receiver_type: receiver.map(|receiver| receiver.ty.clone()),
            receiver_is_this: matches!(
                receiver.map(|receiver| &receiver.kind),
                Some(SemanticExpressionKind::Parameter { index, .. }) if *index < 0
            ),
        };
        if let Some(cached) = ctx.setter_result_cache.borrow().get(&cache_key) {
            return cached.clone();
        }
        let computed = Self::setter_uncached(key, receiver, is_static, ctx);
        ctx.setter_result_cache
            .borrow_mut()
            .insert(cache_key, computed.clone());
        computed
    }

    fn setter_uncached(
        key: &khymics_core::model::FieldKey,
        receiver: Option<&SemanticExpression>,
        is_static: bool,
        ctx: &Ctx,
    ) -> (Option<MethodKey>, bool) {
        let mut paired = false;
        if !is_static
            && let Some(candidate) = ctx.find_setter(key)
            && !InlinedAccessorGate::calls_itself(&candidate, &ctx.current, receiver)
        {
            paired = true;
            if InlinedAccessorGate::should_resugar(
                key,
                receiver,
                &candidate,
                &ctx.current,
                ctx.policy,
                true,
                false,
            ) {
                return (Some(candidate), paired);
            }
        }
        (
            InlinedAccessorGate::find_verified(
                key,
                receiver,
                &ctx.current,
                ctx.policy,
                is_static,
                true,
            ),
            paired,
        )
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
        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => Self::with_call_children(
                expression,
                receiver.as_ref().map(|r| Self::rewrite(r, ctx)),
                Self::rewrite_arguments(arguments, ctx),
            ),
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

    fn rewrite_lambda(body: &Arc<[SemanticStatement]>, ctx: &Ctx) -> Arc<[SemanticStatement]> {
        if body.is_empty() {
            return body.clone();
        }
        let empty_definitions: Definitions = IndexMap::new();
        let empty_uses: IndexMap<i32, i32> = IndexMap::new();
        let lambda_ctx = Ctx {
            current: ctx.current.clone(),
            lookup: ctx.lookup,
            policy: ctx.policy,
            fields: ctx.fields,
            definitions: &empty_definitions,
            uses: &empty_uses,
            method: None,
            stability: RefCell::new(None),
            folded: Cell::new(0),
            setter_cache: RefCell::new(HashMap::default()),
            setter_result_cache: RefCell::new(HashMap::default()),
        };
        let mut changed = false;
        let mut rewritten: Vec<SemanticStatement> = Vec::with_capacity(body.len());
        for (index, statement) in body.iter().enumerate() {
            let next = Self::rewrite_statement(statement, -1, index as i32, &lambda_ctx);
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

    /// 8 字节（或更短的一个字）写进一颗至少 16 字节结构体、只覆盖开头，不是整颗赋值。
    fn is_partial_aggregate_store(
        value: &SemanticExpression,
        field_type: &TypeConstraint,
        ctx: &Ctx,
    ) -> bool {
        let (Some(value_bytes), Some(field_bytes)) = (
            Self::known_prefix_bytes(value),
            Self::field_storage_bytes(field_type, ctx),
        ) else {
            return false;
        };
        if !(4..=8).contains(&value_bytes) {
            return false;
        }
        field_bytes >= 16 && value_bytes < field_bytes
    }

    fn field_storage_bytes(ty: &TypeConstraint, ctx: &Ctx) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                Some(width / 8)
            }
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64 | 128) => {
                Some(width / 8)
            }
            TypeConstraint::ManagedValue { ty: key, .. } => ctx.fields.and_then(|fields| {
                fields.unboxed_instance_size(key, Some(&ctx.current.declaring_type))
            }),
            _ => None,
        }
    }

    /// 标量、两格 `insert`、`new Vector2` 这种能数清的前缀。整颗结构体局部返回 null。
    fn known_prefix_bytes(value: &SemanticExpression) -> Option<i32> {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "insert.compound_part" => Self::insert_prefix_bytes(arguments),
            SemanticExpressionKind::Constant { .. } => Self::word_bytes(&value.ty),
            SemanticExpressionKind::Local { .. } => Self::word_bytes(&value.ty),
            SemanticExpressionKind::NewObject { arguments, .. }
                if (1..=2).contains(&arguments.len()) =>
            {
                let mut sum = 0;
                for argument in arguments.iter() {
                    sum += Self::word_bytes(&argument.ty)?;
                }
                if (4..=8).contains(&sum) {
                    Some(sum)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn insert_prefix_bytes(arguments: &[SemanticExpression]) -> Option<i32> {
        if arguments.len() < 3 {
            return None;
        }
        let index = SemanticConstants::try_int64(&arguments[1])?;
        if !(0..=4).contains(&index) {
            return None;
        }
        let lane = Self::word_bytes(&arguments[2].ty)?;
        if lane < 4 {
            return None;
        }
        let covered = (index as i32 + 1) * lane;
        let base_bytes = Self::known_prefix_bytes(&arguments[0]).unwrap_or(0);
        let bytes = std::cmp::max(covered, base_bytes);
        if (4..=16).contains(&bytes) {
            Some(bytes)
        } else {
            None
        }
    }

    fn word_bytes(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if matches!(width, 32 | 64) => Some(width / 8),
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(width / 8),
            _ => None,
        }
    }

    fn is_boolean(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Boolean")
    }

    fn truth(value: &ConstValue) -> Option<bool> {
        match value {
            ConstValue::Bool(b) => Some(*b),
            ConstValue::U8(v) => Some(*v != 0),
            ConstValue::I8(v) => Some(*v != 0),
            ConstValue::U16(v) => Some(*v != 0),
            ConstValue::I16(v) => Some(*v != 0),
            ConstValue::I32(v) => Some(*v != 0),
            ConstValue::U32(v) => Some(*v != 0),
            ConstValue::I64(v) => Some(*v != 0),
            ConstValue::U64(v) => Some(*v != 0),
            _ => None,
        }
    }

    fn as_boolean_literal(value: &SemanticExpression) -> Option<ExprRef> {
        let SemanticExpressionKind::Constant { value: raw, .. } = &value.kind else {
            return None;
        };
        let truth = Self::truth(raw)?;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::Bool(truth),
                written_to_register: false,
            },
            ty: TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: value.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: value.evidence.clone(),
        }))
    }

    fn void_type(evidence: &khymics_core::evidence::EvidenceSet) -> TypeConstraint {
        TypeConstraint::ManagedValue {
            ty: TypeKey::new(VOID_TYPE_ASSEMBLY, "System", "Void"),
            evidence: evidence.clone(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_setter_call(
        setter: &MethodKey,
        receiver: Option<ExprRef>,
        value: ExprRef,
        field_type: &TypeConstraint,
        origin: &SemanticStatement,
        usage_instance: Option<MethodKey>,
        inlined_field: khymics_core::model::FieldKey,
    ) -> ExprRef {
        Self::make_call_plain(
            setter,
            receiver,
            vec![(*value).clone()],
            Self::void_type(&origin.evidence),
            origin,
            InlinedAccessorKind::Setter,
            usage_instance,
            Some(inlined_field),
            Arc::from(vec![field_type.clone()]),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn make_setter_call_typed(
        method: &MethodKey,
        receiver: Option<ExprRef>,
        value: ExprRef,
        parameter_type: TypeConstraint,
        origin: &SemanticStatement,
        usage_instance: Option<MethodKey>,
        inlined_field: khymics_core::model::FieldKey,
    ) -> ExprRef {
        Self::make_call_plain(
            method,
            receiver,
            vec![(*value).clone()],
            Self::void_type(&origin.evidence),
            origin,
            InlinedAccessorKind::Setter,
            usage_instance,
            Some(inlined_field),
            Arc::from(vec![parameter_type]),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn make_call_plain(
        method: &MethodKey,
        receiver: Option<ExprRef>,
        arguments: Vec<SemanticExpression>,
        ty: TypeConstraint,
        origin: &SemanticStatement,
        inlined_accessor: InlinedAccessorKind,
        usage_instance: Option<MethodKey>,
        inlined_field: Option<khymics_core::model::FieldKey>,
        parameter_types: Arc<[TypeConstraint]>,
    ) -> ExprRef {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(method.clone()),
                display_name: method.name.clone(),
                receiver,
                arguments: Arc::from(arguments),
                dispatch: CallDispatch::Direct,
                parameter_types,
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
        let (old_receiver, old_arguments) = match &expression.kind {
            SemanticExpressionKind::Call {
                receiver, arguments, ..
            } => (receiver, arguments),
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
