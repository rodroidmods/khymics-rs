//! Port of `Khymics.Decompiler/Semantics/OriginStackArgumentLanding.cs`.
//!
//! 入口栈上的读落到栈传形参上（docs/ORIGIN_ENGINE.md ③，帧模型 M4 的入参区一段）。
//! 地址的线性形是 `入口 sp + c`（c ≥ 0）的读，读的是位移 c 上那个栈传形参的字节：整颗读就是形参本身。
//!
//! `Part`（值类型形参里的一段字段）经 F1 `AccessPathResolver::resolve` +
//! `LinearAddress` 落地（resolver 主体在 F1 侧，落地结果随其完成生效）。
//! `SemanticExpressionMap.Map(method, …)` 改为逐句 `map_statement`（Rust core 无整方法版）。

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticMethod, TypeConstraint,
};

use super::access_path_resolver::AccessPathResolver;
use super::linear_address::{LinearAddress, ScaledTerm};
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::{IInstanceFieldLookup, SemanticParameterModel};
use crate::analysis::origins::origin_analysis::AddressKind;
use crate::analysis::origins::origin_scope::OriginScope;

pub struct OriginStackArgumentLanding;

impl OriginStackArgumentLanding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    ) -> (SemanticMethod, i32) {
        let Some(lookup) = lookup else {
            return (method, 0);
        };
        let (Some(facts), Some(types)) = (OriginScope::current(), OriginScope::current_types())
        else {
            return (method, 0);
        };

        let landed = Cell::new(0);
        let mut blocks = method.blocks.clone();
        for block in blocks.iter_mut() {
            let mut statements: Vec<khymics_core::ir::SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                let landed_ref = &landed;
                let facts_ref = &facts;
                let types_ref = &types;
                let lookup_dyn: &dyn IInstanceFieldLookup = lookup.as_ref();
                let lookup_arc_ref = &lookup;
                statements.push(SemanticExpressionMap::map_statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::land_expression(
                            expression,
                            facts_ref,
                            types_ref,
                            lookup_dyn,
                            lookup_arc_ref,
                            &method,
                            landed_ref,
                        )
                    },
                ));
            }
            block.statements = Arc::from(statements);
        }

        if landed.get() > 0 && crate::cached_env!("IL2CPP_TRACE_ORIGINS") == Some("1") {
            eprintln!(
                "[origin-stack-argument] {} landed={}",
                method.method,
                landed.get()
            );
        }

        if landed.get() == 0 {
            (method, 0)
        } else {
            let mut result = SemanticMethod::new(
                method.method.clone(),
                method.is_static,
                method.return_type.clone(),
                method.parameters.clone(),
            );
            result.entry_block_id = method.entry_block_id;
            result.blocks = blocks;
            result.copy_metadata_from(&method, true);
            (result, landed.get())
        }
    }

    fn land_expression(
        expression: Arc<SemanticExpression>,
        facts: &crate::analysis::origins::origin_analysis::OriginFacts,
        types: &crate::analysis::origins::origin_types::OriginTypes,
        lookup: &dyn IInstanceFieldLookup,
        lookup_arc: &Arc<dyn IInstanceFieldLookup>,
        method: &SemanticMethod,
        landed: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if matches!(expression.kind, SemanticExpressionKind::Call { .. }) {
            return Self::land_by_ref_call_operands(
                &expression,
                facts,
                types,
                lookup,
                lookup_arc,
                method,
                landed,
            );
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if name.as_ref() != "load.unknown" || arguments.is_empty() || arguments.len() > 2 {
            return expression;
        }
        let Some(mut form) = OriginScope::form_of(&arguments[0]) else {
            return expression;
        };
        if arguments.len() == 2 {
            let Some(displacement) = SemanticConstants::try_int64(&arguments[1]) else {
                return expression;
            };
            form = form.offset(displacement);
        }

        let size = if *access_width > 0 {
            *access_width
        } else {
            Self::bytes(&expression.ty)
        };
        if size <= 0 {
            return expression;
        }
        let classified = facts.classify(&form);
        if classified.kind != AddressKind::Frame || classified.offset < 0 {
            return expression;
        }
        let Some((parameter, inner, _, indirect)) =
            types.stack_home_covering(classified.offset, size)
        else {
            return expression;
        };
        if indirect {
            return expression;
        }

        let value = Self::whole(
            &parameter,
            inner,
            size,
            lookup,
            method,
            &expression.evidence,
        )
        .or_else(|| {
            Self::part(
                &parameter,
                inner,
                size,
                lookup_arc,
                method,
                &expression.evidence,
            )
        });
        match value {
            Some(value) => {
                landed.set(landed.get() + 1);
                value
            }
            None => expression,
        }
    }

    /// 栈传形参按 `ref` / `out` 或值类型实例接收者传给下游调用时落回对应的形参存储或其字段。
    fn land_by_ref_call_operands(
        call: &Arc<SemanticExpression>,
        facts: &crate::analysis::origins::origin_analysis::OriginFacts,
        types: &crate::analysis::origins::origin_types::OriginTypes,
        lookup: &dyn IInstanceFieldLookup,
        lookup_arc: &Arc<dyn IInstanceFieldLookup>,
        method: &SemanticMethod,
        landed: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method: call_method,
            receiver,
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return call.clone();
        };
        let mut changed = false;
        let mut new_receiver = receiver.clone();
        if let (Some(receiver_expr), Some(owner)) = (
            receiver.as_ref(),
            call_method.as_ref().map(|m| m.declaring_type.clone()),
        ) && lookup.is_value_type(&owner, Some(&method.method.declaring_type)) == Some(true)
            && let Some(landed_receiver) = Self::try_land_by_ref_address(
                receiver_expr,
                &TypeConstraint::ManagedValue {
                    ty: owner,
                    evidence: receiver_expr.evidence.clone(),
                },
                facts,
                types,
                lookup,
                lookup_arc,
                method,
            )
        {
            new_receiver = Some(landed_receiver);
            landed.set(landed.get() + 1);
            changed = true;
        }

        let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
        if !parameter_types.is_empty() && !arguments.is_empty() {
            let count = new_arguments.len().min(parameter_types.len());
            for index in 0..count {
                if let TypeConstraint::ManagedByRef { .. } = &parameter_types[index] {
                    let target = Self::target_type_of(
                        &parameter_types[index],
                        lookup,
                        &method.method.declaring_type,
                    );
                    let landed_arg = Self::try_land_by_ref_address(
                        &new_arguments[index],
                        &target,
                        facts,
                        types,
                        lookup,
                        lookup_arc,
                        method,
                    );
                    if let Some(landed_arg) = landed_arg {
                        new_arguments[index] = (*landed_arg).clone();
                        landed.set(landed.get() + 1);
                        changed = true;
                    }
                }
            }
        }

        if !changed {
            return call.clone();
        }
        let SemanticExpressionKind::Call {
            method,
            display_name,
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
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: new_receiver,
                arguments: Arc::from(new_arguments),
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
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        })
    }

    fn try_land_by_ref_address(
        address: &SemanticExpression,
        target: &TypeConstraint,
        facts: &crate::analysis::origins::origin_analysis::OriginFacts,
        types: &crate::analysis::origins::origin_types::OriginTypes,
        lookup: &dyn IInstanceFieldLookup,
        lookup_arc: &Arc<dyn IInstanceFieldLookup>,
        method: &SemanticMethod,
    ) -> Option<Arc<SemanticExpression>> {
        if matches!(
            address.kind,
            SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return None;
        }
        let form = OriginScope::form_of(address)?;
        let size = match target {
            TypeConstraint::ManagedValue { ty: value_type, .. } => lookup
                .unboxed_instance_size(value_type, Some(&method.method.declaring_type))
                .unwrap_or(0),
            other => Self::bytes(other),
        };
        if size <= 0 {
            return None;
        }
        let classified = facts.classify(&form);
        if classified.kind != AddressKind::Frame || classified.offset < 0 {
            return None;
        }
        let (parameter, inner, _, indirect) = types.stack_home_covering(classified.offset, size)?;
        if indirect || matches!(parameter.ty, TypeConstraint::ManagedByRef { .. }) {
            return None;
        }
        let value = Self::whole(&parameter, inner, size, lookup, method, &address.evidence)
            .or_else(|| {
                Self::part(
                    &parameter,
                    inner,
                    size,
                    lookup_arc,
                    method,
                    &address.evidence,
                )
            })?;
        if Self::by_ref_target_matches(&value.ty, target) {
            Some(value)
        } else {
            None
        }
    }

    fn target_type_of(
        by_ref: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &khymics_core::model::TypeKey,
    ) -> TypeConstraint {
        let (key, evidence, erased_reference) = match by_ref {
            TypeConstraint::ManagedByRef {
                ty,
                evidence,
                erased_reference,
                ..
            } => (ty.clone(), evidence.clone(), *erased_reference),
            _ => return TypeConstraint::unknown(EvidenceSet::empty()),
        };
        if let Some(key) = key {
            if lookup.is_value_type(&key, Some(context)) == Some(true) {
                TypeConstraint::ManagedValue { ty: key, evidence }
            } else {
                TypeConstraint::ManagedReference {
                    ty: Some(key),
                    evidence,
                }
            }
        } else if erased_reference {
            TypeConstraint::ManagedReference { ty: None, evidence }
        } else {
            TypeConstraint::Unknown { evidence }
        }
    }

    fn by_ref_target_matches(actual: &TypeConstraint, target: &TypeConstraint) -> bool {
        match (actual, target) {
            (_, TypeConstraint::Unknown { .. }) => true,
            (
                TypeConstraint::ManagedValue { ty: left, .. },
                TypeConstraint::ManagedValue { ty: right, .. },
            ) => khymics_core::model::TypeKey::same_definition(left, right),
            (TypeConstraint::ManagedReference { .. }, TypeConstraint::ManagedReference { .. }) => {
                true
            }
            (
                TypeConstraint::Integer { width: left, .. },
                TypeConstraint::Integer { width: right, .. },
            ) => left == right,
            (
                TypeConstraint::Float { width: left, .. },
                TypeConstraint::Float { width: right, .. },
            ) => left == right,
            (
                TypeConstraint::Enum {
                    underlying: left, ..
                },
                TypeConstraint::Enum {
                    underlying: right, ..
                },
            ) => {
                Self::underlying_width(left) == Self::underlying_width(right)
                    && Self::underlying_width(left).is_some()
            }
            (
                TypeConstraint::Enum {
                    underlying: left, ..
                },
                TypeConstraint::Integer { width: right, .. },
            ) => Self::underlying_width(left) == Some(*right),
            (
                TypeConstraint::Integer { width: left, .. },
                TypeConstraint::Enum {
                    underlying: right, ..
                },
            ) => Self::underlying_width(right) == Some(*left),
            _ => false,
        }
    }

    fn underlying_width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } => Some(*width),
            _ => None,
        }
    }

    /// 这段读正好是形参整颗：标量按它自己的宽度（栈格里多出来的字节没有定义），值类型按未装箱的大小。
    fn whole(
        parameter: &SemanticParameterModel,
        inner: i64,
        size: i32,
        lookup: &dyn IInstanceFieldLookup,
        method: &SemanticMethod,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if inner != 0 {
            return None;
        }
        let natural = match &parameter.ty {
            TypeConstraint::ManagedValue { ty: owner, .. } => {
                lookup.unboxed_instance_size(owner, Some(&method.method.declaring_type))
            }
            other => Some(Self::bytes(other)),
        };
        if natural != Some(size) {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Parameter {
                index: parameter.index,
                name: parameter.name.clone(),
            },
            ty: parameter.ty.clone(),
            evidence: evidence.clone(),
        }))
    }

    /// 值类型形参里的一段：那个位移上正好这么宽的字段（往里走到叶子）。
    fn part(
        parameter: &SemanticParameterModel,
        inner: i64,
        size: i32,
        lookup_arc: &Arc<dyn IInstanceFieldLookup>,
        method: &SemanticMethod,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let TypeConstraint::ManagedValue { ty: owner, .. } = &parameter.ty else {
            return None;
        };
        let storage = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Parameter {
                index: parameter.index,
                name: parameter.name.clone(),
            },
            ty: TypeConstraint::ManagedByRef {
                ty: Some(owner.clone()),
                evidence: evidence.clone(),
                direction: ByRefDirection::Ref,
                erased_reference: false,
            },
            evidence: evidence.clone(),
        });
        let mut resolver = AccessPathResolver::new(
            Arc::clone(lookup_arc),
            Some(method.method.declaring_type.clone()),
        );
        resolver.access_bytes = size;
        let address = LinearAddress {
            base: Some(storage),
            terms: Arc::from(Vec::<ScaledTerm>::new()),
            offset: inner,
            runtime_descriptor_only: false,
        };
        let resolved = resolver.resolve(
            &address,
            &TypeConstraint::unknown(evidence.clone()),
            evidence,
        );
        resolver.access_bytes = 0;
        resolved.filter(|field| Self::bytes(&field.ty) == size)
    }

    /// 标量 / 引用的值宽（字节）；值类型、说不清的为 0。
    fn bytes(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => 8,
            TypeConstraint::Integer { width, .. } if *width >= 8 => width / 8,
            TypeConstraint::Integer { width: 1, .. } => 1,
            TypeConstraint::Float { width, .. } => width / 8,
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width >= 8 => width / 8,
                _ => 0,
            },
            _ => 0,
        }
    }
}
