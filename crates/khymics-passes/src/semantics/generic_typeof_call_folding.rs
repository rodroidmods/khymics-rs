//! Port of `Khymics.Decompiler/Semantics/GenericTypeofCallFolding.cs`.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::allocation_ctor_folding::{try_parse_type_usage_name, type_key_from_full_name};
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::{DispatchMethodInfo, INamedMethodResolver};
use super::semantic_substitution::SemanticSubstitution;

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;

/// `recv.M(typeof(T), args…) as T` → `recv.M<T>(args…)`。
pub struct GenericTypeofCallFolding;

struct Cache {
    overloads: IndexMap<MethodKey, Vec<DispatchMethodInfo>>,
}

impl GenericTypeofCallFolding {
    pub fn apply(
        method: SemanticMethod,
        resolver: Option<&dyn INamedMethodResolver>,
    ) -> (SemanticMethod, i32) {
        let Some(resolver) = resolver else {
            return (method, 0);
        };
        let definitions = SemanticDefinitions::collect(&method);
        let mut uses: IndexMap<i32, i32> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            SemanticSubstitution::count_uses_statement(statement, &mut uses);
        }
        let cache = RefCell::new(Cache {
            overloads: IndexMap::new(),
        });

        // 第一遍：找候选。调用结果多半先落在一个局部，`as` 再读它；该局部的每一次读都得是同一个 `as`。
        let mut via_local: IndexMap<i32, (ExprRef, TypeConstraint, i32)> = IndexMap::new();
        let mut rejected: IndexSet<i32> = IndexSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            for node in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::Unary {
                    operator, operand, ..
                } = &node.kind
                else {
                    continue;
                };
                if !matches!(operator.as_ref(), "as" | "cast") {
                    continue;
                }
                let SemanticExpressionKind::Local { id, .. } = &operand.kind else {
                    continue;
                };
                let TypeConstraint::ManagedReference { ty: Some(_), .. } = &node.ty else {
                    continue;
                };
                let as_type = node.ty.clone();
                if rejected.contains(id) {
                    continue;
                }
                let Some(definition) = definitions.get(id) else {
                    continue;
                };
                if !matches!(definition.kind, SemanticExpressionKind::Call { .. }) {
                    continue;
                }
                if let Some(known) = via_local.get(id).cloned() {
                    if Self::types_agree(&known.1, &as_type) {
                        via_local.insert(*id, (known.0, known.1, known.2 + 1));
                    } else {
                        via_local.shift_remove(id);
                        rejected.insert(*id);
                    }
                } else if let Some(generic) = Self::try_fold_call(
                    definition,
                    &as_type,
                    &method.method,
                    &definitions,
                    resolver,
                    &cache,
                ) {
                    via_local.insert(*id, (generic, as_type, 1));
                } else {
                    rejected.insert(*id);
                }
            }
        }
        let via_local_ids: Vec<i32> = via_local.keys().copied().collect();
        for id in via_local_ids {
            if via_local[&id].2 != uses.get(&id).copied().unwrap_or(0) {
                via_local.shift_remove(&id);
            }
        }

        // 第二遍：改写。直接 `M(typeof(T)) as T` 就地换；经局部的把定义换成泛型调用、局部定成 T、`as` 去掉。
        let folded = Cell::new(0i32);
        let mut rebuilt = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local {
                        id,
                        preferred_name,
                        ssa_identity,
                    } = &target.kind
                    && matches!(value.kind, SemanticExpressionKind::Call { .. })
                    && let Some(chosen) = via_local.get(id)
                {
                    folded.set(folded.get() + 1);
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Local {
                                    id: *id,
                                    preferred_name: preferred_name.clone(),
                                    ssa_identity: *ssa_identity,
                                },
                                ty: chosen.1.clone(),
                                evidence: target.evidence.clone(),
                            }),
                            value: chosen.0.clone(),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    continue;
                }
                statements.push(SemanticExpressionMap::map_statement(
                    statement,
                    &|expression: ExprRef| match &expression.kind {
                        SemanticExpressionKind::Unary {
                            operator, operand, ..
                        } if matches!(operator.as_ref(), "as" | "cast")
                            && matches!(
                                &operand.kind,
                                SemanticExpressionKind::Local { id: _, .. }
                            )
                            && via_local.contains_key(match &operand.kind {
                                SemanticExpressionKind::Local { id, .. } => id,
                                _ => unreachable!(),
                            }) =>
                        {
                            let SemanticExpressionKind::Local {
                                id,
                                preferred_name,
                                ssa_identity,
                            } = &operand.kind
                            else {
                                unreachable!()
                            };
                            Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Local {
                                    id: *id,
                                    preferred_name: preferred_name.clone(),
                                    ssa_identity: *ssa_identity,
                                },
                                ty: via_local[id].1.clone(),
                                evidence: operand.evidence.clone(),
                            })
                        }
                        SemanticExpressionKind::Local {
                            id,
                            preferred_name,
                            ssa_identity,
                        } if via_local.contains_key(id) => Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Local {
                                id: *id,
                                preferred_name: preferred_name.clone(),
                                ssa_identity: *ssa_identity,
                            },
                            ty: via_local[id].1.clone(),
                            evidence: expression.evidence.clone(),
                        }),
                        SemanticExpressionKind::Unary {
                            operator,
                            operand: call,
                            ..
                        } if matches!(operator.as_ref(), "as" | "cast")
                            && matches!(call.kind, SemanticExpressionKind::Call { .. })
                            && matches!(
                                &expression.ty,
                                TypeConstraint::ManagedReference { ty: Some(_), .. }
                            ) =>
                        {
                            match Self::try_fold_call(
                                call,
                                &expression.ty,
                                &method.method,
                                &definitions,
                                resolver,
                                &cache,
                            ) {
                                Some(generic) => {
                                    folded.set(folded.get() + 1);
                                    generic
                                }
                                None => expression.clone(),
                            }
                        }
                        _ => expression.clone(),
                    },
                ));
            }
            rebuilt.add_block(SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ));
        }

        if folded.get() == 0 {
            return (method, 0);
        }
        rebuilt.entry_block_id = method.entry_block_id;
        rebuilt.diagnostics.extend_from(&method.diagnostics);
        (rebuilt, folded.get())
    }

    fn types_agree(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (Self::key_of(left), Self::key_of(right)) {
            (Some(l), Some(r)) => Self::same_type(&l, &r),
            _ => false,
        }
    }

    fn try_fold_call(
        call: &ExprRef,
        as_type: &TypeConstraint,
        current: &MethodKey,
        definitions: &Definitions,
        resolver: &dyn INamedMethodResolver,
        cache: &RefCell<Cache>,
    ) -> Option<ExprRef> {
        let SemanticExpressionKind::Call {
            method: Some(key),
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return,
            ..
        } = &call.kind
        else {
            return None;
        };
        let TypeConstraint::ManagedReference {
            ty: Some(target), ..
        } = as_type
        else {
            return None;
        };
        if key.generic_arity != 0
            || !key.generic_arguments.is_empty()
            || *dispatch == CallDispatch::LocalFunction
            || structure_return.is_some()
        {
            return None;
        }

        // 实参里恰好一个 typeof(T)，且 T 就是 as 的目标。
        let mut type_argument: Option<usize> = None;
        for (index, argument) in arguments.iter().enumerate() {
            let Some(argument_type) = Self::try_typeof(argument, definitions) else {
                continue;
            };
            if type_argument.is_some() || !Self::same_type(&argument_type, target) {
                return None;
            }
            type_argument = Some(index);
        }
        let type_argument = type_argument?;

        let mut cache = cache.borrow_mut();
        if !cache.overloads.contains_key(key) {
            let declaring = &key.declaring_type;
            let full_name = if declaring.namespace.is_empty() {
                declaring.name.to_string()
            } else {
                format!("{}.{}", declaring.namespace, declaring.name)
            };
            let overloads = resolver.resolve_named_methods(&format!(
                "metadata.method:{}:{}::{}",
                declaring.assembly, full_name, key.name
            ));
            cache.overloads.insert(key.clone(), overloads);
        }
        let overloads: Vec<DispatchMethodInfo> = cache.overloads[key].clone();
        drop(cache);

        let mut candidate: Option<DispatchMethodInfo> = None;
        for overload in &overloads {
            if overload.method.generic_arity != 1
                || overload.parameter_count != arguments.len() as i32 - 1
                || overload
                    .is_static
                    .is_some_and(|is_static| is_static != receiver.is_none())
                || !Self::parameters_line_up(
                    parameter_types,
                    arguments.len(),
                    type_argument,
                    overload,
                )
            {
                continue;
            }
            if candidate.is_some() {
                Self::trace(key, target, &overloads, "多个候选");
                return None;
            }
            candidate = Some(overload.clone());
        }
        let candidate = candidate?;
        if Self::is_current_method(current, &candidate.method) {
            Self::trace(key, target, &overloads, "当前方法自身");
            return None;
        }

        let arguments_ok = !parameter_types.is_empty() && parameter_types.len() == arguments.len();
        let mut remaining: Vec<SemanticExpression> = Vec::new();
        let mut new_parameter_types: Vec<TypeConstraint> = Vec::new();
        for (index, argument) in arguments.iter().enumerate() {
            if index == type_argument {
                continue;
            }
            remaining.push(argument.clone());
            if arguments_ok {
                new_parameter_types.push(parameter_types[index].clone());
            }
        }
        let mut new_method = candidate.method.clone();
        new_method.generic_arguments = Arc::from(vec![target.clone()]);
        Some(Self::with_call(
            call,
            new_method,
            Arc::from(remaining),
            if arguments_ok {
                Arc::from(new_parameter_types)
            } else {
                Arc::from(Vec::<TypeConstraint>::new())
            },
            as_type.clone(),
        ))
    }

    fn trace(key: &MethodKey, target: &TypeKey, overloads: &[DispatchMethodInfo], reason: &str) {
        if crate::cached_env!("IL2CPP_TRACE_GENERIC_TYPEOF") != Some("1") {
            return;
        }
        let listed = overloads
            .iter()
            .map(|overload| {
                format!(
                    "{}\u{60}{}({}) static={}",
                    overload.name,
                    overload.method.generic_arity,
                    overload.parameter_count,
                    overload
                        .is_static
                        .map(|v| v.to_string())
                        .unwrap_or_default()
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        eprintln!(
            "[generic-typeof] {} typeof({}.{}): {}; 重载: [{}]",
            key.name, target.namespace, target.name, reason, listed
        );
    }

    /// 非泛型那份去掉 typeof 位之后，其余形参逐位同型；泛型形参接受任何实参。
    fn parameters_line_up(
        parameter_types: &Arc<[TypeConstraint]>,
        arguments_len: usize,
        type_argument: usize,
        overload: &DispatchMethodInfo,
    ) -> bool {
        if overload.parameter_types.is_empty()
            || parameter_types.is_empty()
            || parameter_types.len() != arguments_len
        {
            return true;
        }
        let mut position = 0usize;
        for (index, declared_at_call) in parameter_types.iter().enumerate() {
            if index == type_argument {
                continue;
            }
            let declared = &overload.parameter_types[position];
            position += 1;
            if Self::is_generic_parameter(declared) {
                continue;
            }
            if !Self::same_constraint(declared, declared_at_call) {
                return false;
            }
        }
        true
    }

    fn is_generic_parameter(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => key.assembly.is_empty(),
            TypeConstraint::ManagedValue { ty: key, .. } => key.assembly.is_empty(),
            _ => false,
        }
    }

    fn same_constraint(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (Self::key_of(left), Self::key_of(right)) {
            (Some(l), Some(r)) => Self::same_type(&l, &r),
            (None, None) => std::mem::discriminant(left) == std::mem::discriminant(right),
            _ => false,
        }
    }

    fn key_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            _ => None,
        }
    }

    fn try_typeof(expression: &SemanticExpression, definitions: &Definitions) -> Option<TypeKey> {
        let mut current = Arc::new(expression.clone());
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(definition) = definitions.get(id)
        {
            current = definition.clone();
        }
        if let SemanticExpressionKind::Unary { operand, .. } = &current.kind {
            current = operand.clone();
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(inner) = definitions.get(id)
            {
                current = inner.clone();
            }
        }
        // usage 槽读出来的 typeof 常包着一层，实参不为空也照认。
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind else {
            return None;
        };
        let (assembly, full_name) = try_parse_type_usage_name(name)?;
        type_key_from_full_name(&assembly, &full_name)
    }

    /// 只比命名空间 + 名字（程序集名可能带不带 .dll）。
    fn same_type(left: &TypeKey, right: &TypeKey) -> bool {
        left.namespace == right.namespace && left.name == right.name
    }

    /// 当前方法就是候选泛型重载：token 对得上，或同类型同名且当前已是泛型/膨胀。
    fn is_current_method(current: &MethodKey, candidate: &MethodKey) -> bool {
        if !TypeKey::same_definition(&current.declaring_type, &candidate.declaring_type) {
            return false;
        }
        if let (Some(left), Some(right)) = (current.token, candidate.token) {
            return left == right;
        }
        Self::names_match(current, candidate)
            && (current.generic_arity == candidate.generic_arity
                || !current.generic_arguments.is_empty()
                || current.generic_arity == 1)
    }

    fn names_match(current: &MethodKey, candidate: &MethodKey) -> bool {
        current.name == candidate.name
            || current.name.starts_with(&format!("{}<", candidate.name))
            || candidate.name.starts_with(&format!("{}<", current.name))
    }

    fn with_call(
        call: &ExprRef,
        method: MethodKey,
        arguments: Arc<[SemanticExpression]>,
        parameter_types: Arc<[TypeConstraint]>,
        ty: TypeConstraint,
    ) -> ExprRef {
        let SemanticExpressionKind::Call {
            receiver,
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
        } = &call.kind
        else {
            return call.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(method.clone()),
                display_name: method.name.clone(),
                receiver: receiver.clone(),
                arguments,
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
            },
            ty,
            evidence: call.evidence.clone(),
        })
    }
}
