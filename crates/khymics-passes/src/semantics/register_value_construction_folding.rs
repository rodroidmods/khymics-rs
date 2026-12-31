//! Port of `Khymics.Decompiler/Semantics/RegisterValueConstructionFolding.cs`.
//!
//! 9–16 字节非 HFA 值类型按 AAPCS64 占两个通用寄存器。降层拼不成按字段构造时两格留成
//! `insert.register_lane(insert.register_lane(Default(T), 0, 低), 1, 高)`：两格正好是
//! 同一颗值的第 0、1 格时还原为那颗值（`whole_of_lane_pair`），窄低格的定义收窄为头字段
//! （`NarrowLowLaneWords`），语句里的成对 lane 链认回整颗（`apply` 的 TryConstructPair 步）。
//!
//! 位拆解引擎（`Atoms`/`Decompose`/`Assemble`/`TailOf`/`WholeAsLowLane`/
//! `MeaningfulHighLane`）与 `TryConstruct`/`ConstructArguments`/
//! `LiftPackedStructInductionVariables`/`TryCovariantMultiBranchPair` 已移植
//! （`try_construct_pair` 在直认失败后走 `Decompose`+`Assemble`，不足 16 字节时
//! 高格先按算数的那几位认回整颗）。C# `lookup is IConstructorSignatureLookup` 经
//! `IInstanceFieldLookup::constructor_signatures_lookup` 借用面取回。C# `TryConstructPair`
//! 的 `SemanticLoweringSession.IsSpanLike` 无 Rust 镜像，用 `is_by_ref_like` 近似
//! （见 `try_construct_pair` 内 NOTE）。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::register_lanes::{INSERT, LANE_BYTES, RegisterLanes};
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::semantic_value_stability::SemanticValueStability;
use khymics_core::ir::TypeConstraintShape;

#[derive(Debug)]
pub struct RegisterValueConstructionFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct RegisterValueConstructionFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

impl RegisterValueConstructionFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> RegisterValueConstructionFoldingResult {
        // C# `lookup is IConstructorSignatureLookup constructors`：经借用面取回同一对象。
        let constructors = lookup
            .and_then(|lookup| lookup.constructor_signatures_lookup())
            .map(|constructors| constructors as &dyn super::semantic_resolvers::IConstructorSignatureLookup);
        if constructors.is_none() {
            return RegisterValueConstructionFoldingResult { method, folded: 0 };
        }
        Self::apply_core(method, lookup, constructors)
    }

    /// 带构造签名的入口（C# `lookup is IConstructorSignatureLookup constructors` 的 Rust 形态）。
    pub fn apply_with_constructors(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        constructors: Option<&dyn super::semantic_resolvers::IConstructorSignatureLookup>,
    ) -> RegisterValueConstructionFoldingResult {
        if constructors.is_none() {
            return RegisterValueConstructionFoldingResult { method, folded: 0 };
        }
        Self::apply_core(method, lookup, constructors)
    }

    fn apply_core(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        constructors: Option<&dyn super::semantic_resolvers::IConstructorSignatureLookup>,
    ) -> RegisterValueConstructionFoldingResult {
        let Some(lookup) = lookup else {
            return RegisterValueConstructionFoldingResult { method, folded: 0 };
        };
        let context = method.method.declaring_type.clone();
        let folded = Cell::new(0i32);

        let method = Self::narrow_low_lane_words(method, lookup, &context);
        // 打包 64 位结构体归纳变量提升（C# Apply 第 2 步；构造签名缺席时跳过）。
        let method = if let Some(constructors) = constructors {
            Self::lift_packed_struct_induction_variables(
                method,
                lookup,
                constructors,
                &context,
                &folded,
            )
        } else {
            method
        };

        let float_bit_locals = Self::collect_float_bit_pattern_locals(&method);
        let retyped_float_locals: std::cell::RefCell<HashSet<i32>> =
            std::cell::RefCell::new(HashSet::new());
        let definitions = SemanticDefinitions::collect(&method);
        let multi_defs = Self::collect_multi_block_defs(&method);
        let local_read_counts = Self::count_local_reads(&method);
        let stability = SemanticValueStability::new(&method);
        let expandable_at =
            |block_id: i32, position: i32, definitions: &Definitions| -> Definitions {
                let stable = stability.copyable_definitions_at(definitions, block_id, position);
                stable
                    .keys()
                    .iter()
                    .filter_map(|id| stable.get(*id).map(|value| (*id, value)))
                    .collect()
            };

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let dead_statements: std::cell::RefCell<HashSet<usize>> =
                std::cell::RefCell::new(HashSet::new());
            let mut changed = false;
            for index in 0..statements.len() {
                if dead_statements.borrow().contains(&index) {
                    continue;
                }
                let snapshot = expandable_at(block.id, index as i32, &definitions);

                // 两格 lane 链按位拆回字段（或认整颗）。
                let paired =
                    SemanticExpressionMap::map_statement(&statements[index], &|expression| {
                        match Self::try_construct_pair(
                            &expression,
                            &definitions,
                            &snapshot,
                            lookup,
                            constructors,
                            &context,
                            Some(&multi_defs),
                        ) {
                            Some(pair) => {
                                folded.set(folded.get() + 1);
                                pair
                            }
                            None => expression.clone(),
                        }
                    });
                if paired != statements[index] {
                    statements[index] = paired;
                    changed = true;
                }

                // 按值交出的小结构体实参写成构造。
                let passed =
                    SemanticExpressionMap::map_statement(&statements[index], &|expression| {
                        let construct =
                            |arguments: &[SemanticExpression],
                             parameter_types: &[TypeConstraint]| {
                                Self::construct_arguments(
                                    arguments,
                                    parameter_types,
                                    &definitions,
                                    &snapshot,
                                    lookup,
                                    constructors,
                                    &context,
                                    &folded,
                                    Some(&multi_defs),
                                    Some(&statements),
                                    index as i32,
                                    Some(&local_read_counts),
                                    Some(&dead_statements),
                                )
                            };
                        match &expression.kind {
                            SemanticExpressionKind::Call {
                                parameter_types,
                                arguments,
                                ..
                            } if !parameter_types.is_empty()
                                && parameter_types.len() == arguments.len() =>
                            {
                                match construct(arguments, parameter_types) {
                                    Some(new_arguments) => {
                                        let mut kind = expression.kind.clone();
                                        if let SemanticExpressionKind::Call {
                                            arguments: args,
                                            ..
                                        } = &mut kind
                                        {
                                            *args = new_arguments;
                                        }
                                        Arc::new(SemanticExpression {
                                            kind,
                                            ty: expression.ty.clone(),
                                            evidence: expression.evidence.clone(),
                                        })
                                    }
                                    None => expression.clone(),
                                }
                            }
                            SemanticExpressionKind::NewObject {
                                parameter_types,
                                arguments,
                                collection_items,
                                ..
                            } if !parameter_types.is_empty()
                                && collection_items.is_empty()
                                && parameter_types.len() == arguments.len() =>
                            {
                                match construct(arguments, parameter_types) {
                                    Some(new_arguments) => {
                                        let mut kind = expression.kind.clone();
                                        if let SemanticExpressionKind::NewObject {
                                            arguments: args,
                                            ..
                                        } = &mut kind
                                        {
                                            *args = new_arguments;
                                        }
                                        Arc::new(SemanticExpression {
                                            kind,
                                            ty: expression.ty.clone(),
                                            evidence: expression.evidence.clone(),
                                        })
                                    }
                                    None => expression.clone(),
                                }
                            }
                            _ => expression.clone(),
                        }
                    });
                if passed != statements[index] {
                    statements[index] = passed;
                    changed = true;
                }

                // 装箱载荷同样按位拼字段构造（只认真在拼位的载荷）。
                let boxed =
                    SemanticExpressionMap::map_statement(&statements[index], &|expression| {
                        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                            &expression.kind
                        else {
                            return expression.clone();
                        };
                        if expression.runtime_operation()
                            != Some(super::runtime_operations::RuntimeOperation::Box)
                            || arguments.len() < 2
                            || !matches!(
                                &arguments[1].ty,
                                TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                            )
                        {
                            return expression.clone();
                        }
                        let payload = Arc::new(arguments[1].clone());
                        if !Self::is_bit_packing_or_defined(&payload, &snapshot) {
                            return expression.clone();
                        }
                        let Some(boxed_type) =
                            Self::boxed_value_type(&Arc::new(arguments[0].clone()))
                        else {
                            return expression.clone();
                        };
                        if lookup.is_value_type(&boxed_type, Some(&context)) != Some(true) {
                            return expression.clone();
                        }
                        let Some(built) = Self::try_construct(
                            &boxed_type,
                            &payload,
                            &snapshot,
                            lookup,
                            constructors,
                            &context,
                            &expression.evidence,
                            false,
                            Some(&float_bit_locals),
                            Some(&retyped_float_locals),
                            0,
                            None,
                        ) else {
                            return expression.clone();
                        };
                        folded.set(folded.get() + 1);
                        let mut kind = expression.kind.clone();
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            arguments: args, ..
                        } = &mut kind
                        {
                            let mut new_args: Vec<SemanticExpression> = args.to_vec();
                            new_args[1] = (*built).clone();
                            *args = Arc::from(new_args);
                        }
                        Arc::new(SemanticExpression {
                            kind,
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        })
                    });
                if boxed != statements[index] {
                    statements[index] = boxed;
                    changed = true;
                }

                // 返回值按位构造（带同块下沉）。
                if let SemanticStatementKind::Return {
                    value: Some(returned),
                } = &statements[index].kind
                    && let TypeConstraint::ManagedValue {
                        ty: return_type, ..
                    } = &method.return_type
                    && lookup.is_value_type(return_type, Some(&context)) == Some(true)
                {
                    let packed_return =
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &returned.kind
                            && name.as_ref() == "abi.return_cast"
                            && arguments.len() == 1
                        {
                            Arc::new(arguments[0].clone())
                        } else {
                            returned.clone()
                        };
                    if Self::is_constructible_candidate(&packed_return)
                        && let Some(built) = Self::try_construct_with_same_block_sink(
                            return_type,
                            &packed_return,
                            &snapshot,
                            lookup,
                            constructors,
                            &context,
                            &statements[index].evidence,
                            false,
                            Some(&float_bit_locals),
                            Some(&retyped_float_locals),
                            &definitions,
                            &statements,
                            index as i32,
                            &local_read_counts,
                            &dead_statements,
                        )
                    {
                        statements[index] = SemanticStatement {
                            kind: SemanticStatementKind::Return { value: Some(built) },
                            evidence: statements[index].evidence.clone(),
                        };
                        changed = true;
                        folded.set(folded.get() + 1);
                        continue;
                    }
                }

                // 赋值目标是值类型时按位构造（外层 cast 剥开）。
                let SemanticStatementKind::Assign { target, value } = &statements[index].kind
                else {
                    continue;
                };
                let Some(target_type) = Self::target_value_type(target) else {
                    continue;
                };
                if lookup.is_value_type(&target_type, Some(&context)) != Some(true) {
                    continue;
                }
                let assign_value = if let SemanticExpressionKind::Unary { operator, operand } =
                    &value.kind
                    && operator.as_ref() == "cast"
                    && matches!(
                        &operand.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                    ) {
                    operand.clone()
                } else {
                    value.clone()
                };
                if !Self::is_constructible_candidate(&assign_value) {
                    continue;
                }
                let Some(constructed) = Self::try_construct_with_same_block_sink(
                    &target_type,
                    &assign_value,
                    &snapshot,
                    lookup,
                    constructors,
                    &context,
                    &statements[index].evidence,
                    true,
                    Some(&float_bit_locals),
                    Some(&retyped_float_locals),
                    &definitions,
                    &statements,
                    index as i32,
                    &local_read_counts,
                    &dead_statements,
                ) else {
                    continue;
                };
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: constructed,
                    },
                    evidence: statements[index].evidence.clone(),
                };
                changed = true;
                folded.set(folded.get() + 1);
            }

            if changed {
                let dead = dead_statements.borrow();
                let final_statements: Vec<SemanticStatement> = statements
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| !dead.contains(idx))
                    .map(|(_, stmt)| stmt.clone())
                    .collect();
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(final_statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if folded.get() == 0 {
            RegisterValueConstructionFoldingResult { method, folded: 0 }
        } else {
            let mut updated = if rewritten.is_empty() {
                method.clone()
            } else {
                SemanticReachability::keep_reachable(&method, &rewritten)
            };
            if !retyped_float_locals.borrow().is_empty() {
                updated = Self::rewrite_float_bit_pattern_locals(
                    &updated,
                    &retyped_float_locals.borrow(),
                );
            }
            RegisterValueConstructionFoldingResult {
                method: updated,
                folded: folded.get(),
            }
        }
    }

    /// 两格的值按字面就是同一颗 `type` 值的第 0、1 格时给出那颗值（不看穿局部的定义）。
    pub fn whole_of_lane_pair(
        low: &SemanticExpression,
        high: &SemanticExpression,
        type_key: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let empty: Definitions = IndexMap::new();
        Self::whole_of_lanes(
            &Arc::new(low.clone()),
            &Arc::new(high.clone()),
            type_key,
            &empty,
            lookup,
            context,
            0,
        )
    }

    /// 同上，经局部时按 `definitions` 看穿；不足 16 字节时高格按算数的那几位认。
    pub fn whole_of_lane_pair_with_definitions(
        low: &SemanticExpression,
        high: &SemanticExpression,
        type_key: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let low_arc = Arc::new(low.clone());
        let high_arc = Arc::new(high.clone());
        if let Some(whole) = Self::whole_of_lanes(
            &low_arc,
            &high_arc,
            type_key,
            definitions,
            lookup,
            context,
            0,
        ) {
            return Some(whole);
        }
        let mut atoms = Atoms::new(definitions);
        let bits = Self::decompose(&high_arc, definitions, &mut atoms, 0, None, None, None)?;
        let carried = Self::meaningful_high_lane(&bits, &atoms, type_key, lookup, context)?;
        Self::whole_of_lanes(
            &low_arc,
            &carried,
            type_key,
            definitions,
            lookup,
            context,
            0,
        )
    }

    /// `WholeOfLanes` 的直认部分（同条件选择、双零、连续字段读、两格同源）。
    /// 直认失败后的位拆解（`Decompose`/`Assemble`）由调用方 `try_construct_pair` 接力。
    fn whole_of_lanes(
        low: &Arc<SemanticExpression>,
        high: &Arc<SemanticExpression>,
        type_key: &TypeKey,
        copied: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let low_value = Self::defined(low, copied);
        let high_value = Self::defined(high, copied);

        // 两格各是一次选择、条件相同：整颗就是在两臂的整颗里选。
        if depth < 4
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name: low_name,
                arguments: low_args,
                ..
            } = &low_value.kind
            && matches!(low_name.as_ref(), "ssa.select" | "cselect")
            && low_args.len() == 3
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name: high_name,
                arguments: high_args,
                ..
            } = &high_value.kind
            && matches!(high_name.as_ref(), "ssa.select" | "cselect")
            && high_args.len() == 3
            && SemanticDefinitions::structurally_equal(
                &Arc::new(low_args[0].clone()),
                &Arc::new(high_args[0].clone()),
            )
        {
            let taken = Self::whole_of_lanes(
                &Arc::new(low_args[1].clone()),
                &Arc::new(high_args[1].clone()),
                type_key,
                copied,
                lookup,
                context,
                depth + 1,
            )?;
            let other = Self::whole_of_lanes(
                &Arc::new(low_args[2].clone()),
                &Arc::new(high_args[2].clone()),
                type_key,
                copied,
                lookup,
                context,
                depth + 1,
            )?;
            let mut args: Vec<SemanticExpression> = vec![low_args[0].clone()];
            args.push((*taken).clone());
            args.push((*other).clone());
            let mut kind = low_value.kind.clone();
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: out_args,
                ..
            } = &mut kind
            {
                *out_args = Arc::from(args);
            }
            return Some(Arc::new(SemanticExpression {
                kind,
                ty: TypeConstraint::ManagedValue {
                    ty: type_key.clone(),
                    evidence: low_value.evidence.clone(),
                },
                evidence: low_value.evidence.clone(),
            }));
        }

        // 两格皆为 0：即 `default(T)`。
        if SemanticConstants::try_int64(&low_value) == Some(0)
            && SemanticConstants::try_int64(&high_value) == Some(0)
            && lookup.is_value_type(type_key, Some(context)) == Some(true)
        {
            let zero_evidence = low_value.evidence.union(&high_value.evidence);
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("Default"),
                    arguments: Arc::from(Vec::<SemanticExpression>::new()),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                    argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: TypeConstraint::ManagedValue {
                    ty: type_key.clone(),
                    evidence: zero_evidence.clone(),
                },
                evidence: zero_evidence,
            }));
        }

        if let Some(contiguous) = Self::try_contiguous_struct_field_load(
            &low_value,
            &high_value,
            type_key,
            copied,
            lookup,
            context,
        ) {
            return Some(contiguous);
        }

        let low_lane = Self::lane(&low_value)
            .or_else(|| Self::field_tail(&low_value, type_key, lookup, context, copied));
        let high_lane = Self::lane(&high_value)
            .or_else(|| Self::field_tail(&high_value, type_key, lookup, context, copied));
        let (source, high_lane_index) = high_lane?;
        if high_lane_index != 1 {
            return None;
        }
        let same_source = (matches!(&low_lane, Some((low_source, 0)) if Self::same(low_source, &source, copied)))
            || (matches!(&low_value.ty, TypeConstraint::ManagedValue { .. })
                && Self::same(&low_value, &source, copied))
            || (matches!(&low.ty, TypeConstraint::ManagedValue { .. })
                && Self::same(low, &source, copied));
        if !same_source {
            return None;
        }

        // 来源不是另一颗值、或恰是同一定义的类型：就是那颗值。
        let TypeConstraint::ManagedValue {
            ty: source_type, ..
        } = &source.ty
        else {
            return Some(source);
        };
        if TypeKey::same_definition(source_type, type_key) {
            return Some(source);
        }

        // 两格是另一颗值 S 的全部字节，而 T 的首个字段就是一颗 S、两者一样大：`new T { f = S }`。
        if let Some(head) = lookup.find_instance_field(type_key, 0, Some(context))
            && let TypeConstraint::ManagedValue { ty: head_type, .. } = &head.ty
            && TypeKey::same_definition(head_type, source_type)
            && let Some(size) = lookup.unboxed_instance_size(type_key, Some(context))
            && lookup.unboxed_instance_size(source_type, Some(context)) == Some(size)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: type_key.clone(),
                    arguments: Arc::from(vec![(*source).clone()]),
                    parameter_types: Arc::from(vec![source.ty.clone()]),
                    members: Arc::from(vec![head.key.clone()]),
                    collection_items: Arc::from(Vec::new()),
                },
                ty: TypeConstraint::ManagedValue {
                    ty: type_key.clone(),
                    evidence: source.evidence.clone(),
                },
                evidence: source.evidence.clone(),
            }));
        }

        // 反过来：S 的首个字段就是一颗 T、两者一样大：两格就是 S 的那个字段。
        if let Some(inner) = lookup.find_instance_field(source_type, 0, Some(context))
            && let TypeConstraint::ManagedValue {
                ty: source_head, ..
            } = &inner.ty
            && TypeKey::same_definition(source_head, type_key)
            && let Some(source_size) = lookup.unboxed_instance_size(source_type, Some(context))
            && lookup.unboxed_instance_size(type_key, Some(context)) == Some(source_size)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: inner.key.clone(),
                    receiver: Some(source.clone()),
                    is_static: false,
                },
                ty: inner.ty.clone(),
                evidence: source.evidence.clone(),
            }));
        }

        None
    }

    fn defined(
        expression: &Arc<SemanticExpression>,
        copied: &Definitions,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(value) = copied.get(id)
        {
            return value.clone();
        }
        expression.clone()
    }

    fn same(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        copied: &Definitions,
    ) -> bool {
        SemanticDefinitions::structurally_equal(left, right)
            || SemanticDefinitions::structurally_equal(
                &Self::defined(left, copied),
                &Self::defined(right, copied),
            )
    }

    /// `load.register_lane(V, k)`、`load.compound_part` 与未收成字段的 8 字节宽读：(来源, 格号)。
    fn lane(expression: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, i32)> {
        if let Some((aggregate, lane)) = RegisterLanes::try_load_lane(expression) {
            return Some((aggregate, lane));
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
        {
            let position = SemanticConstants::try_int64(&arguments[1])?;
            if !matches!(position, 0 | 1) {
                return None;
            }
            let width_ok = *access_width == LANE_BYTES
                || (*access_width == 0
                    && (matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. })
                        || matches!(
                            &expression.ty,
                            TypeConstraint::Unknown { .. }
                                | TypeConstraint::ManagedReference { .. }
                        )));
            if width_ok {
                return Some((Arc::new(arguments[0].clone()), position as i32));
            }
            return None;
        }
        Self::raw_word(expression)
    }

    fn raw_word(expression: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, i32)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" || *access_width != LANE_BYTES || arguments.is_empty() {
            return None;
        }
        if !matches!(&arguments[0].ty, TypeConstraint::ManagedValue { .. }) {
            return None;
        }
        let rest = &arguments[1..];
        if rest.len() > 1 {
            return None;
        }
        let start: i64 = if rest.is_empty() {
            0
        } else {
            SemanticConstants::try_int64(&rest[0])?
        };
        if !matches!(start, 0 | 8) {
            return None;
        }
        Some((
            Arc::new(arguments[0].clone()),
            (start / LANE_BYTES as i64) as i32,
        ))
    }

    /// 值类型 V 上一条字段链读，偏移正好是第 k 格起点：(V 在链上的接收者, 格号)。
    fn field_tail(
        expression: &Arc<SemanticExpression>,
        type_key: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        copied: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i32)> {
        let mut offset: i64 = 0;
        let mut current = Self::as_field_read(expression, copied);
        for _depth in 0..4 {
            let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } = &current.kind
            else {
                return None;
            };
            let TypeConstraint::ManagedValue { ty: owner_ref, .. } = &receiver.ty else {
                return None;
            };
            let owner = owner_ref.clone();
            let binding = lookup
                .value_type_instance_fields(&owner, Some(context))?
                .iter()
                .find(|field| field.key.name == key.name)
                .cloned()?;
            offset += binding.offset as i64;
            current = Self::as_field_read(receiver, copied);
            if TypeKey::same_definition(&owner, type_key) {
                if offset % LANE_BYTES as i64 == 0 && matches!(offset / LANE_BYTES as i64, 0 | 1) {
                    return Some((current, (offset / LANE_BYTES as i64) as i32));
                }
                return None;
            }
        }
        None
    }

    fn as_field_read(
        expression: &Arc<SemanticExpression>,
        copied: &Definitions,
    ) -> Arc<SemanticExpression> {
        let _ = copied;
        let mut current = expression.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind
            && matches!(
                operator.as_ref(),
                "cast" | "copy" | "int_convert" | "uint_convert"
            )
            && (matches!(
                &current.ty,
                TypeConstraint::Integer { width: 64, .. } | TypeConstraint::Unknown { .. }
            ))
            && (matches!(
                &operand.ty,
                TypeConstraint::Integer { width: 64, .. } | TypeConstraint::Unknown { .. }
            ))
        {
            current = operand.clone();
        }

        if let SemanticExpressionKind::Call {
            inlined_accessor: InlinedAccessorKind::Getter,
            inlined_field: Some(field),
            receiver: Some(receiver),
            ..
        } = &current.kind
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.clone(),
                    receiver: Some(receiver.clone()),
                    is_static: false,
                },
                ty: current.ty.clone(),
                evidence: current.evidence.clone(),
            });
        }

        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } = &current.kind
            && arguments.is_empty()
            && matches!(&receiver.ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Nullable`1")
            && matches!(display_name.as_ref(), "GetValueOrDefault" | "get_HasValue")
        {
            let member_name: Arc<str> = if display_name.as_ref() == "get_HasValue" {
                Arc::from("hasValue")
            } else {
                Arc::from("value")
            };
            let TypeConstraint::ManagedValue { ty: nullable, .. } = &receiver.ty else {
                unreachable!()
            };
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: FieldKey::new(nullable.clone(), member_name),
                    receiver: Some(receiver.clone()),
                    is_static: false,
                },
                ty: current.ty.clone(),
                evidence: current.evidence.clone(),
            });
        }

        current
    }

    fn try_contiguous_struct_field_load(
        low_value: &Arc<SemanticExpression>,
        high_value: &Arc<SemanticExpression>,
        expected_type: &TypeKey,
        copied: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let (low_base, low_offset) = Self::try_base_offset_load(low_value)?;
        let (high_base, high_offset) = Self::try_base_offset_load(high_value)?;
        if high_offset != low_offset + LANE_BYTES as i64
            || !Self::same(&low_base, &high_base, copied)
        {
            return None;
        }
        let owner = match &low_base.ty {
            TypeConstraint::ManagedByRef {
                ty: Some(by_ref), ..
            } => by_ref.clone(),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => reference.clone(),
            TypeConstraint::ManagedValue { ty: value, .. } => value.clone(),
            _ => return None,
        };
        let field = lookup.find_instance_field(&owner, low_offset, Some(context))?;
        let TypeConstraint::ManagedValue { ty: field_type, .. } = &field.ty else {
            return None;
        };
        if !TypeKey::same_definition(field_type, expected_type) {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(low_base),
                is_static: false,
            },
            ty: field.ty.clone(),
            evidence: low_value.evidence.clone(),
        }))
    }

    fn try_base_offset_load(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" || arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let offset = if arguments.len() == 1 {
            0
        } else {
            SemanticConstants::try_int64(&arguments[1])?
        };
        Some((Arc::new(arguments[0].clone()), offset))
    }

    fn is_register_pair_type(
        type_key: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        lookup.is_value_type(type_key, Some(context)) == Some(true)
            && matches!(
                lookup.unboxed_instance_size(type_key, Some(context)),
                Some(size) if size > LANE_BYTES && size <= 2 * LANE_BYTES
            )
    }

    fn head_word_of(
        value: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let TypeConstraint::ManagedValue { ty: whole, .. } = &value.ty else {
            return None;
        };
        if !Self::is_register_pair_type(whole, lookup, context) {
            return None;
        }
        let head = lookup.find_instance_field(whole, 0, Some(context))?;
        let head_ok = matches!(
            &head.ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
        ) || matches!(&head.ty, TypeConstraint::Integer { width: 64, .. })
            || matches!(&head.ty, TypeConstraint::Enum { underlying, .. } if matches!(underlying.as_ref(), TypeConstraint::Integer { width: 64, .. }));
        if !head_ok {
            return None;
        }
        lookup.find_instance_field(whole, LANE_BYTES as i64, Some(context))?;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: head.key.clone(),
                receiver: Some(value.clone()),
                is_static: false,
            },
            ty: head.ty.clone(),
            evidence: value.evidence.clone(),
        }))
    }

    /// 低格只在 insert(Default, 0, low) 里用、且每处读都是那次用或赋值本身的局部：
    /// 它的 ManagedValue 定义在赋值处收窄为头字段（寄存器里只有前 8 字节）。
    fn narrow_low_lane_words(
        method: SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> SemanticMethod {
        let mut occurrences: HashMap<i32, i32> = HashMap::new();
        let mut low_uses: HashMap<i32, i32> = HashMap::new();
        let mut defs: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        *occurrences.entry(*id).or_insert(0) += 1;
                    } else if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && name.as_ref() == INSERT
                        && arguments.len() == 3
                        && let SemanticExpressionKind::RuntimeIntrinsic {
                            name: seed_name,
                            arguments: seed_args,
                            ..
                        } = &arguments[0].kind
                        && seed_name.as_ref() == "Default"
                        && seed_args.is_empty()
                        && SemanticConstants::try_int64(&arguments[1]) == Some(0)
                        && matches!(
                            &arguments[2].kind,
                            SemanticExpressionKind::Local { id: _, .. }
                        )
                        && matches!(&expression.ty, TypeConstraint::ManagedValue { ty: pair, .. } if Self::is_register_pair_type(pair, lookup, context))
                    {
                        let SemanticExpressionKind::Local { id, .. } = &arguments[2].kind else {
                            unreachable!()
                        };
                        *low_uses.entry(*id).or_insert(0) += 1;
                    }
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    defs.entry(*id).or_default().push(value.clone());
                }
            }
        }

        // 用 Arc 分配地址作引用等价键（C# ReferenceEqualityComparer）。
        let mut narrowed: HashMap<i32, HashMap<usize, Arc<SemanticExpression>>> = HashMap::new();
        let mut types: HashMap<i32, TypeConstraint> = HashMap::new();
        for (id, uses) in &low_uses {
            let Some(values) = defs.get(id) else {
                continue;
            };
            if occurrences.get(id).copied().unwrap_or(0) != *uses + values.len() as i32 {
                continue;
            }
            if !values
                .iter()
                .any(|value| matches!(&value.ty, TypeConstraint::ManagedValue { .. }))
            {
                continue;
            }
            if values
                .iter()
                .all(|value| matches!(&value.ty, TypeConstraint::ManagedValue { .. }))
            {
                continue;
            }
            let mut replaced: HashMap<usize, Arc<SemanticExpression>> = HashMap::new();
            let mut ok = true;
            for value in values
                .iter()
                .filter(|value| matches!(&value.ty, TypeConstraint::ManagedValue { .. }))
            {
                match Self::head_word_of(value, lookup, context) {
                    Some(word) => {
                        replaced.insert(Arc::as_ptr(value) as usize, word);
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let word_types: Vec<TypeConstraint> = values
                .iter()
                .map(|value| {
                    replaced
                        .get(&(Arc::as_ptr(value) as usize))
                        .map(|word| word.ty.clone())
                        .unwrap_or_else(|| value.ty.clone())
                })
                .collect();
            if word_types.is_empty() {
                continue;
            }
            let first = word_types[0].clone();
            types.insert(
                *id,
                if word_types
                    .iter()
                    .all(|ty| TypeConstraintShape::same(Some(ty), Some(&first)))
                {
                    first
                } else {
                    TypeConstraint::Unknown {
                        evidence: first.evidence().clone(),
                    }
                },
            );
            narrowed.insert(*id, replaced);
        }

        if narrowed.is_empty() {
            return method;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(replaced) = narrowed.get(id)
                    && let Some(word) = replaced.get(&(Arc::as_ptr(value) as usize))
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: word.clone(),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                } else {
                    statements.push(statement.clone());
                }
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

        let kept = if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        SemanticExpressionMap::map_method(&kept, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(ty) = types.get(id)
            {
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            expression.clone()
        })
    }

    // ---- 位拆解引擎（Atoms / Decompose / Assemble / Leaf / Built / TailOf） ----

    fn decompose(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        atoms: &mut Atoms,
        depth: i32,
        word_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        struct_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        hfa_first: Option<&dyn Fn(&Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>>,
    ) -> Option<Vec<BitSource>> {
        if depth > 16 {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => match value {
                ConstValue::F32(single) => {
                    return Some(Self::constant_bits(single.to_bits() as u64));
                }
                ConstValue::F64(wide) => {
                    return Some(Self::constant_bits(wide.to_bits() as u64));
                }
                _ => {
                    if let Some(raw) = SemanticConstants::try_int64_value(value) {
                        return Some(Self::constant_bits(raw as u64));
                    }
                }
            },
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "|" | "+") => {
                let left_bits = Self::decompose(
                    left,
                    definitions,
                    atoms,
                    depth + 1,
                    word_bits,
                    struct_bits,
                    hfa_first,
                );
                let right_bits = Self::decompose(
                    right,
                    definitions,
                    atoms,
                    depth + 1,
                    word_bits,
                    struct_bits,
                    hfa_first,
                );
                if let (Some(left_bits), Some(right_bits)) = (left_bits, right_bits) {
                    if operator.as_ref() == "|" {
                        let low_under_left = Self::low_word_under(&left_bits, &right_bits);
                        let low_under_right = Self::low_word_under(&right_bits, &left_bits);
                        if let Some(ored) = Self::or_bits(&low_under_left, &low_under_right, false)
                        {
                            return Some(ored);
                        }
                        // 顶层按位或的位区间发生重叠：不可退化成整颗不透明原子。
                        if depth == 0 {
                            return None;
                        }
                    } else {
                        if let Some(added) = Self::or_bits(&left_bits, &right_bits, true) {
                            return Some(added);
                        }
                        if let Some(upper_added) = Self::add_upper_word_carry_free(
                            &left_bits,
                            &right_bits,
                            atoms,
                            &expression.evidence,
                        ) {
                            return Some(upper_added);
                        }
                    }
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&" => {
                if let Some(mask) = SemanticConstants::try_int64(right)
                    && let Some(masked) = Self::decompose(
                        left,
                        definitions,
                        atoms,
                        depth + 1,
                        word_bits,
                        struct_bits,
                        hfa_first,
                    )
                {
                    return Some(Self::and_bits(&masked, mask as u64));
                }
                if let Some(mask) = SemanticConstants::try_int64(left)
                    && let Some(masked) = Self::decompose(
                        right,
                        definitions,
                        atoms,
                        depth + 1,
                        word_bits,
                        struct_bits,
                        hfa_first,
                    )
                {
                    return Some(Self::and_bits(&masked, mask as u64));
                }
                // 拆不开的那颗与常数掩码相与：掩掉的位是 0，留下的位说不清。
                let keep = SemanticConstants::try_int64(right)
                    .or_else(|| SemanticConstants::try_int64(left));
                if let Some(keep) = keep
                    && word_bits.is_some()
                {
                    let mut opaque = vec![BitSource::constant(false); BITS as usize];
                    for bit in 0..BITS {
                        opaque[bit as usize] = if ((keep as u64) >> bit) & 1 != 0 {
                            BitSource::opaque()
                        } else {
                            BitSource::constant(false)
                        };
                    }
                    return Some(opaque);
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<" => {
                if let Some(amount) = SemanticConstants::try_int64(right)
                    && (0..BITS as i64).contains(&amount)
                    && let Some(shifted) = Self::decompose(
                        left,
                        definitions,
                        atoms,
                        depth + 1,
                        word_bits,
                        struct_bits,
                        hfa_first,
                    )
                {
                    return Some(Self::shift_left(&shifted, amount as i32));
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == ">>u" => {
                if let Some(amount) = SemanticConstants::try_int64(right)
                    && (0..BITS as i64).contains(&amount)
                    && let Some(shifted) = Self::decompose(
                        left,
                        definitions,
                        atoms,
                        depth + 1,
                        word_bits,
                        struct_bits,
                        hfa_first,
                    )
                {
                    return Some(Self::shift_right(&shifted, amount as i32));
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "zero_extend" | "uint_convert")
                    && matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width >= 32) =>
            {
                if let Some(zero_inner) = Self::decompose(
                    operand,
                    definitions,
                    atoms,
                    depth + 1,
                    word_bits,
                    struct_bits,
                    hfa_first,
                ) {
                    let from_width = Self::value_bits(&operand.ty, word_bits, struct_bits).abs();
                    if from_width > 0 && from_width < BITS {
                        let mut extended = vec![BitSource::constant(false); BITS as usize];
                        for bit in 0..from_width {
                            extended[bit as usize] = zero_inner[bit as usize];
                        }
                        return Some(extended);
                    }
                    return Some(zero_inner);
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "int_convert" =>
            {
                let TypeConstraint::Integer {
                    width: to_width,
                    signedness: to_sign,
                    ..
                } = &expression.ty
                else {
                    return Self::atom_bits(expression, atoms, word_bits, struct_bits);
                };
                if !matches!(to_width, 8 | 16 | 32 | 64) {
                    return Self::atom_bits(expression, atoms, word_bits, struct_bits);
                }
                if let Some(inner_bits) = Self::decompose(
                    operand,
                    definitions,
                    atoms,
                    depth + 1,
                    word_bits,
                    struct_bits,
                    hfa_first,
                ) {
                    let from_width = Self::value_bits(&operand.ty, word_bits, struct_bits).abs();
                    if *to_width >= 32 && (from_width == 0 || from_width >= *to_width) {
                        return Some(inner_bits);
                    }
                    let unsigned_source = matches!(
                        &operand.ty,
                        TypeConstraint::Integer {
                            signedness: Signedness::Unsigned,
                            ..
                        }
                    ) || matches!(&operand.ty, TypeConstraint::ManagedValue { ty, .. }
                            if ty.namespace.as_ref() == "System"
                                && matches!(ty.name.as_ref(), "Boolean" | "Byte" | "UInt16" | "Char"));
                    let valid_source = if from_width == 0 {
                        *to_width
                    } else {
                        from_width.min(*to_width)
                    };
                    let high_bit = if *to_width >= 32 || *to_sign == Signedness::Unsigned {
                        BitSource::constant(false)
                    } else {
                        BitSource::opaque()
                    };
                    let mut extended = vec![BitSource::constant(false); BITS as usize];
                    for bit in 0..BITS {
                        extended[bit as usize] = if bit < valid_source {
                            inner_bits[bit as usize]
                        } else if bit < *to_width {
                            if unsigned_source {
                                BitSource::constant(false)
                            } else {
                                BitSource::opaque()
                            }
                        } else {
                            high_bit
                        };
                    }
                    return Some(extended);
                }
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "cast" => {
                let wide_ok = matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width >= 32)
                    || matches!(&expression.ty, TypeConstraint::Unknown { .. });
                if wide_ok
                    && let Some(cast_inner) = Self::decompose(
                        operand,
                        definitions,
                        atoms,
                        depth + 1,
                        word_bits,
                        struct_bits,
                        hfa_first,
                    )
                {
                    let wide_width = match &expression.ty {
                        TypeConstraint::Integer { width, .. } => *width,
                        _ => BITS,
                    };
                    let operand_bits =
                        Self::value_bits(&operand.ty, word_bits.or(struct_bits), None).abs();
                    if (matches!(&operand.ty, TypeConstraint::Integer { width, signedness, .. }
                        if *width >= wide_width || *signedness == Signedness::Unsigned)
                        || matches!(&operand.ty, TypeConstraint::Float { width, .. } if *width == wide_width)
                        || (matches!(
                            &operand.ty,
                            TypeConstraint::Enum { .. } | TypeConstraint::ManagedValue { .. }
                        ) && operand_bits > 0
                            && operand_bits <= wide_width))
                    {
                        return Some(cast_inner);
                    }
                    if operand_bits > 0 && operand_bits < BITS && operand_bits < wide_width {
                        let mut widened = vec![BitSource::constant(false); BITS as usize];
                        for bit in 0..BITS {
                            widened[bit as usize] = if bit < operand_bits {
                                cast_inner[bit as usize]
                            } else if bit < wide_width {
                                BitSource::opaque()
                            } else {
                                BitSource::constant(false)
                            };
                        }
                        return Some(widened);
                    }
                    return Self::atom_bits(expression, atoms, word_bits, struct_bits);
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "bit_cast" =>
            {
                if matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width >= 32)
                    && matches!(&operand.ty, TypeConstraint::Float { width, .. } if *width == match &expression.ty { TypeConstraint::Integer { width, .. } => *width, _ => 0 })
                {
                    return Self::decompose(
                        operand,
                        definitions,
                        atoms,
                        depth + 1,
                        word_bits,
                        struct_bits,
                        hfa_first,
                    );
                }
                return Self::atom_bits(expression, atoms, word_bits, struct_bits);
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(
                display_name.as_ref(),
                "SingleToInt32Bits" | "SingleToUInt32Bits"
            ) && arguments.len() == 1
                && matches!(&arguments[0].ty, TypeConstraint::Float { width: 32, .. }) =>
            {
                return Self::decompose(
                    &Arc::new(arguments[0].clone()),
                    definitions,
                    atoms,
                    depth + 1,
                    word_bits,
                    struct_bits,
                    hfa_first,
                );
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(
                display_name.as_ref(),
                "DoubleToInt64Bits" | "DoubleToUInt64Bits"
            ) && arguments.len() == 1
                && matches!(&arguments[0].ty, TypeConstraint::Float { width: 64, .. }) =>
            {
                return Self::decompose(
                    &Arc::new(arguments[0].clone()),
                    definitions,
                    atoms,
                    depth + 1,
                    word_bits,
                    struct_bits,
                    hfa_first,
                );
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.bfi" | "arm64.bfxil" | "arm64.ubfiz" | "arm64.ubfx"
            ) =>
            {
                if let SemanticExpressionKind::RuntimeIntrinsic { .. } = &expression.kind
                    && let Some(lowered) =
                        super::arm64_bitfield_semantics::Arm64BitfieldSemantics::lower(expression)
                    && let Some(inserted) = Self::decompose(
                        &lowered,
                        definitions,
                        atoms,
                        depth + 1,
                        word_bits,
                        struct_bits,
                        hfa_first,
                    )
                {
                    return Some(inserted);
                }
                return Self::atom_bits(expression, atoms, word_bits, struct_bits);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.sbfiz" && arguments.len() == 3 => {
                let lsb = SemanticConstants::try_int64(&arguments[1]);
                let width = SemanticConstants::try_int64(&arguments[2]);
                if let (Some(lsb), Some(width)) = (lsb, width)
                    && lsb >= 0
                    && width >= 1
                    && lsb + width <= BITS as i64
                    && let Some(src_bits) = Self::decompose(
                        &Arc::new(arguments[0].clone()),
                        definitions,
                        atoms,
                        depth + 1,
                        word_bits,
                        struct_bits,
                        hfa_first,
                    )
                {
                    let reg_width = if lsb + width > 32
                        || matches!(
                            &expression.ty,
                            TypeConstraint::Integer { width: 64, .. }
                                | TypeConstraint::Unknown { .. }
                        ) {
                        BITS
                    } else {
                        32
                    };
                    let lsb_i = lsb as i32;
                    let width_i = width as i32;
                    let mut result = vec![BitSource::constant(false); BITS as usize];
                    for bit in 0..BITS {
                        result[bit as usize] = if bit < lsb_i {
                            BitSource::constant(false)
                        } else if bit < lsb_i + width_i {
                            src_bits[(bit - lsb_i) as usize]
                        } else if bit < reg_width {
                            BitSource::opaque()
                        } else {
                            BitSource::constant(false)
                        };
                    }
                    return Some(result);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "insert.compound_part" && arguments.len() == 3 => {
                let lane_index = SemanticConstants::try_int64(&arguments[1]);
                let lane_bits = Self::insert_part_lane_bits(expression, &arguments[2]);
                if let (Some(lane_index), Some(lane_bits)) = (lane_index, lane_bits)
                    && lane_index >= 0
                    && lane_index * lane_bits as i64 + lane_bits as i64 <= BITS as i64
                    && let Some(mut base_bits) = Self::decompose(
                        &Arc::new(arguments[0].clone()),
                        definitions,
                        atoms,
                        depth + 1,
                        word_bits,
                        struct_bits,
                        hfa_first,
                    )
                    && let Some(elem_bits) = Self::decompose(
                        &Arc::new(arguments[2].clone()),
                        definitions,
                        atoms,
                        depth + 1,
                        word_bits,
                        struct_bits,
                        hfa_first,
                    )
                {
                    let start_bit = (lane_index * lane_bits as i64) as usize;
                    for bit in 0..lane_bits {
                        base_bits[start_bit + bit as usize] = elem_bits[bit as usize];
                    }
                    return Some(base_bits);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                if let Some(taken_bits) = Self::decompose(
                    &Arc::new(arguments[1].clone()),
                    definitions,
                    atoms,
                    depth + 1,
                    word_bits,
                    struct_bits,
                    hfa_first,
                ) && let Some(other_bits) = Self::decompose(
                    &Arc::new(arguments[2].clone()),
                    definitions,
                    atoms,
                    depth + 1,
                    word_bits,
                    struct_bits,
                    hfa_first,
                ) && let Some(selected) = Self::select_bits(
                    &Arc::new(arguments[0].clone()),
                    &taken_bits,
                    &other_bits,
                    atoms,
                ) {
                    return Some(selected);
                }
                return Self::atom_bits(expression, atoms, word_bits, struct_bits);
            }
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(defined) = definitions.get(id).cloned() {
                    // 条件选择按位归并（局部定义是选择时）。
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &defined.kind
                        && matches!(name.as_ref(), "ssa.select" | "cselect")
                        && arguments.len() == 3
                        && let Some(taken_bits) = Self::decompose(
                            &Arc::new(arguments[1].clone()),
                            definitions,
                            atoms,
                            depth + 1,
                            word_bits,
                            struct_bits,
                            hfa_first,
                        )
                        && let Some(other_bits) = Self::decompose(
                            &Arc::new(arguments[2].clone()),
                            definitions,
                            atoms,
                            depth + 1,
                            word_bits,
                            struct_bits,
                            hfa_first,
                        )
                        && let Some(selected) = Self::select_bits(
                            &Arc::new(arguments[0].clone()),
                            &taken_bits,
                            &other_bits,
                            atoms,
                        )
                    {
                        return Some(selected);
                    }
                    let expandable = matches!(&defined.kind, SemanticExpressionKind::Binary { operator, .. }
                        if matches!(operator.as_ref(), "|" | "&" | "<<" | ">>u" | "+"))
                        || matches!(&defined.kind, SemanticExpressionKind::Unary { operator, .. }
                            if matches!(operator.as_ref(), "zero_extend" | "cast" | "copy" | "int_convert" | "uint_convert" | "bit_cast"))
                        || matches!(&defined.kind, SemanticExpressionKind::Call { display_name, arguments, .. }
                            if matches!(display_name.as_ref(), "SingleToInt32Bits" | "SingleToUInt32Bits" | "DoubleToInt64Bits" | "DoubleToUInt64Bits")
                                && arguments.len() == 1)
                        || matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if matches!(name.as_ref(), "arm64.bfi" | "arm64.bfxil" | "arm64.ubfiz" | "arm64.ubfx" | "arm64.sbfiz" | "insert.compound_part"));
                    if expandable
                        && let Some(expanded) = Self::decompose(
                            &defined,
                            definitions,
                            atoms,
                            depth + 1,
                            word_bits,
                            struct_bits,
                            hfa_first,
                        )
                    {
                        return Some(expanded);
                    }
                }
            }
            _ => {}
        }

        if depth > 0
            && let Some(hfa_first) = hfa_first
            && let Some(head) = hfa_first(expression)
        {
            return Self::atom_bits(&head, atoms, word_bits, struct_bits);
        }
        Self::atom_bits(expression, atoms, word_bits, struct_bits)
    }

    fn atom_bits(
        expression: &Arc<SemanticExpression>,
        atoms: &mut Atoms,
        word_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        struct_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
    ) -> Option<Vec<BitSource>> {
        let mut width = Self::value_bits(&expression.ty, word_bits, struct_bits);
        if width == 0
            && word_bits.is_none()
            && let Some(struct_bits) = struct_bits
        {
            width = struct_bits(&expression.ty);
        }
        if width == 0 {
            return None;
        }
        let opaque_above = width < 0;
        let width = width.abs();
        let atom = atoms.intern(expression.clone());
        let signed_narrow_above = matches!(
            &expression.ty,
            TypeConstraint::Integer {
                width: 8 | 16,
                signedness: Signedness::Signed,
                ..
            }
        ) || matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System" && matches!(ty.name.as_ref(), "SByte" | "Int16"));
        let above = if opaque_above || signed_narrow_above {
            BitSource::opaque()
        } else {
            BitSource::constant(false)
        };
        let mut bits = vec![above; BITS as usize];
        for bit in 0..width {
            bits[bit as usize] = BitSource::from_atom(atom, bit);
        }
        Some(bits)
    }

    fn constant_bits(value: u64) -> Vec<BitSource> {
        (0..BITS)
            .map(|bit| BitSource::constant(((value >> bit) & 1) != 0))
            .collect()
    }

    fn and_bits(value: &[BitSource], mask: u64) -> Vec<BitSource> {
        (0..BITS)
            .map(|bit| {
                if ((mask >> bit) & 1) != 0 {
                    value[bit as usize]
                } else {
                    BitSource::constant(false)
                }
            })
            .collect()
    }

    fn shift_left(value: &[BitSource], amount: i32) -> Vec<BitSource> {
        (0..BITS)
            .map(|bit| {
                if bit >= amount {
                    value[(bit - amount) as usize]
                } else {
                    BitSource::constant(false)
                }
            })
            .collect()
    }

    fn shift_right(value: &[BitSource], amount: i32) -> Vec<BitSource> {
        (0..BITS)
            .map(|bit| {
                if bit + amount < BITS {
                    value[(bit + amount) as usize]
                } else {
                    BitSource::constant(false)
                }
            })
            .collect()
    }

    fn or_bits(left: &[BitSource], right: &[BitSource], additive: bool) -> Option<Vec<BitSource>> {
        let mut bits = vec![BitSource::constant(false); BITS as usize];
        for bit in 0..BITS as usize {
            let (a, b) = (left[bit], right[bit]);
            bits[bit] = if a.kind == BitSource::ZERO {
                b
            } else if b.kind == BitSource::ZERO {
                a
            } else if !additive && (a.kind == BitSource::ONE || b.kind == BitSource::ONE) {
                BitSource::constant(true)
            } else {
                return None;
            };
        }
        Some(bits)
    }

    fn low_word_under(value: &[BitSource], other: &[BitSource]) -> Vec<BitSource> {
        for bit in 0..32 {
            if other[bit].kind != BitSource::ZERO {
                return value.to_vec();
            }
        }
        for bit in 32..BITS as usize {
            if value[bit].kind != BitSource::FROM_ATOM
                || value[bit].atom != value[0].atom
                || value[bit].index != bit as i32
            {
                return value.to_vec();
            }
        }
        if value[0].kind == BitSource::FROM_ATOM {
            Self::and_bits(value, 0xFFFF_FFFF)
        } else {
            value.to_vec()
        }
    }

    fn add_upper_word_carry_free(
        left: &[BitSource],
        right: &[BitSource],
        atoms: &mut Atoms,
        evidence: &EvidenceSet,
    ) -> Option<Vec<BitSource>> {
        let low_word_zero =
            |value: &[BitSource]| value[..32].iter().all(|bit| bit.kind == BitSource::ZERO);
        if !low_word_zero(left) && !low_word_zero(right) {
            return None;
        }
        let hi_left = Self::extract_word32(left, 32, atoms, evidence)?;
        let hi_right = Self::extract_word32(right, 32, atoms, evidence)?;
        let i32_type = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let sum = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: hi_left,
                right: hi_right,
            },
            ty: i32_type,
            evidence: evidence.clone(),
        });
        let sum_atom = atoms.intern(sum);
        let mut result = vec![BitSource::constant(false); BITS as usize];
        for bit in 0..32 {
            result[bit] = if left[bit].kind == BitSource::ZERO {
                right[bit]
            } else {
                left[bit]
            };
            result[32 + bit] = BitSource::from_atom(sum_atom, bit as i32);
        }
        Some(result)
    }

    fn extract_word32(
        bits: &[BitSource],
        start_bit: i32,
        atoms: &Atoms,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let i32_type = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let mut all_constant = true;
        let mut constant_value: u32 = 0;
        for bit in 0..32 {
            let source = bits[(start_bit + bit) as usize];
            if source.kind == BitSource::ONE {
                constant_value |= 1u32 << bit;
            } else if source.kind != BitSource::ZERO {
                all_constant = false;
                break;
            }
        }
        if all_constant {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I32(constant_value as i32),
                    written_to_register: false,
                },
                ty: i32_type,
                evidence: evidence.clone(),
            }));
        }
        let first = bits[start_bit as usize];
        if first.kind != BitSource::FROM_ATOM || !matches!(first.index, 0 | 32) {
            return None;
        }
        for bit in 1..32 {
            let current = bits[(start_bit + bit) as usize];
            if current.kind != BitSource::FROM_ATOM
                || current.atom != first.atom
                || current.index != first.index + bit
            {
                return None;
            }
        }
        let atom = atoms.get(first.atom as usize)?.clone();
        if first.index == 0 {
            return Some(
                if matches!(&atom.ty, TypeConstraint::Integer { width: 32, .. }) {
                    atom
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("truncate"),
                            operand: atom.clone(),
                        },
                        ty: i32_type,
                        evidence: evidence.clone(),
                    })
                },
            );
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(">>u"),
                left: atom,
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(32),
                        written_to_register: false,
                    },
                    ty: i32_type.clone(),
                    evidence: evidence.clone(),
                }),
            },
            ty: i32_type,
            evidence: evidence.clone(),
        }))
    }

    fn select_bits(
        condition: &Arc<SemanticExpression>,
        taken: &[BitSource],
        other: &[BitSource],
        atoms: &mut Atoms,
    ) -> Option<Vec<BitSource>> {
        fn ensure_bool_condition(expr: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
            if matches!(&expr.ty, TypeConstraint::Integer { width: 1, .. }) {
                return expr.clone();
            }
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("!="),
                    left: expr.clone(),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(0),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: expr.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: expr.evidence.clone(),
                    }),
                },
                ty: TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: expr.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: expr.evidence.clone(),
            })
        }
        let mut result = vec![BitSource::constant(false); BITS as usize];
        let mut positive_atom: Option<usize> = None;
        let mut negative_atom: Option<usize> = None;
        for bit in 0..BITS as usize {
            let (t, f) = (taken[bit], other[bit]);
            if t == f {
                result[bit] = t;
                continue;
            }
            if t.kind == BitSource::ONE && f.kind == BitSource::ZERO {
                let atom = match positive_atom {
                    Some(atom) => atom,
                    None => {
                        let interned = atoms.intern(ensure_bool_condition(condition));
                        positive_atom = Some(interned);
                        interned
                    }
                };
                result[bit] = BitSource::from_atom(atom, 0);
                continue;
            }
            if t.kind == BitSource::ZERO && f.kind == BitSource::ONE {
                let atom = match negative_atom {
                    Some(atom) => atom,
                    None => {
                        let bool_cond = ensure_bool_condition(condition);
                        let negated = Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Unary {
                                operator: Arc::from("!"),
                                operand: bool_cond,
                            },
                            ty: TypeConstraint::Integer {
                                width: 1,
                                signedness: Signedness::Unsigned,
                                evidence: condition.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            evidence: condition.evidence.clone(),
                        });
                        let interned = atoms.intern(negated);
                        negative_atom = Some(interned);
                        interned
                    }
                };
                result[bit] = BitSource::from_atom(atom, 0);
                continue;
            }
            return None;
        }
        Some(result)
    }

    fn insert_part_lane_bits(
        insert_part: &Arc<SemanticExpression>,
        element: &SemanticExpression,
    ) -> Option<i32> {
        if let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &insert_part.kind
            && matches!(access_width, 1 | 2 | 4 | 8)
        {
            return Some(access_width * 8);
        }
        match &element.ty {
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                Some(*width)
            }
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(*width),
            _ => None,
        }
    }

    fn hfa_head_float_field(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let TypeConstraint::ManagedValue { ty: key, .. } = &expression.ty else {
            return None;
        };
        if super::semantic_resolvers::is_primitive_value_type(key) {
            return None;
        }
        if !lookup
            .classify(&expression.ty)
            .is_homogeneous_floating_aggregate()
        {
            return None;
        }
        let head = lookup.find_instance_field(key, 0, Some(context))?;
        if !matches!(&head.ty, TypeConstraint::Float { width: 32, .. }) {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: head.key.clone(),
                receiver: Some(expression.clone()),
                is_static: false,
            },
            ty: head.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn value_bits(
        ty: &TypeConstraint,
        word_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        struct_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
    ) -> i32 {
        let _ = struct_bits;
        match ty {
            TypeConstraint::Integer { width, .. } if matches!(width, 1 | 8 | 16 | 32 | 64) => {
                *width
            }
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                    *width
                }
                _ => word_bits.map(|f| f(ty)).unwrap_or(0),
            },
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => *width,
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && Self::primitive_width(&key.name) > 0 =>
            {
                Self::primitive_width(&key.name)
            }
            _ => word_bits.map(|f| f(ty)).unwrap_or(0),
        }
    }

    fn primitive_width(name: &str) -> i32 {
        match name {
            "Boolean" => 1,
            "Byte" | "SByte" => 8,
            "Int16" | "UInt16" | "Char" => 16,
            "Int32" | "UInt32" | "Single" => 32,
            "Int64" | "UInt64" | "Double" => 64,
            _ => 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        type_key: &TypeKey,
        offset: i32,
        lanes: &LaneBits,
        atoms: &mut Atoms,
        copied: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        constructors: Option<&dyn super::semantic_resolvers::IConstructorSignatureLookup>,
        context: &TypeKey,
        evidence: &EvidenceSet,
        depth: i32,
        word_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        struct_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        hfa_first: Option<&dyn Fn(&Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>>,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 4 {
            return None;
        }
        let fields = lookup.value_type_instance_fields(type_key, Some(context))?;
        if fields.is_empty() {
            return None;
        }
        let size = lookup.unboxed_instance_size(type_key, Some(context))?;
        if offset + size > lanes.bits.len() as i32 * LANE_BYTES {
            return None;
        }
        // 只取最内层非重叠叶子（与 TryConstruct 同一口径）。
        let mut ordered: Vec<super::semantic_resolvers::ValueTypeField> = fields
            .iter()
            .enumerate()
            .filter(|(field_index, field)| {
                let Some(width) = Self::field_size_of(&field.ty, lookup, context) else {
                    return false;
                };
                !fields.iter().enumerate().any(|(other_index, other)| {
                    other_index != *field_index
                        && Self::field_size_of(&other.ty, lookup, context).is_some_and(
                            |other_width| {
                                other_width < width
                                    && other.offset >= field.offset
                                    && other.offset + other_width <= field.offset + width
                            },
                        )
                })
            })
            .map(|(_, field)| field.clone())
            .collect();
        ordered.sort_by_key(|field| field.offset);
        if ordered.is_empty() {
            return None;
        }
        let mut values: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut end = 0i32;
        for field in &ordered {
            if field.offset < end {
                return None;
            }
            let start = offset + field.offset;
            let value: Option<Arc<SemanticExpression>>;
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &field.ty
                && !super::semantic_resolvers::is_primitive_value_type(nested)
                && let Some(nested_size) = lookup.unboxed_instance_size(nested, Some(context))
            {
                value = Self::assemble(
                    nested,
                    start,
                    lanes,
                    atoms,
                    copied,
                    lookup,
                    constructors,
                    context,
                    evidence,
                    depth + 1,
                    word_bits,
                    struct_bits,
                    hfa_first,
                );
                end = field.offset + nested_size;
            } else if let Some(width) = Self::field_bytes_of(&field.ty)
                && start % LANE_BYTES + width <= LANE_BYTES
            {
                let lane_index = (start / LANE_BYTES) as usize;
                value = match &lanes.tails[lane_index] {
                    Some(tail) => Self::tail_leaf(
                        tail,
                        (start % LANE_BYTES) as i64,
                        &field.ty,
                        lookup,
                        context,
                        evidence,
                    ),
                    None => Self::leaf(
                        &lanes.bits[lane_index],
                        (start % LANE_BYTES) * 8,
                        &field.ty,
                        atoms,
                        evidence,
                        Some(lookup),
                        context,
                        0,
                        word_bits,
                        struct_bits,
                        hfa_first,
                    ),
                };
                end = field.offset + width;
            } else {
                return None;
            }
            values.push(value?);
        }
        Self::built(type_key, &ordered, &values, copied, constructors, evidence)
    }

    #[allow(clippy::too_many_arguments)]
    fn leaf(
        bits: &[BitSource],
        low: i32,
        field_type: &TypeConstraint,
        atoms: &mut Atoms,
        evidence: &EvidenceSet,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        depth: i32,
        word_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        struct_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        hfa_first: Option<&dyn Fn(&Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>>,
    ) -> Option<Arc<SemanticExpression>> {
        let reference_like = matches!(
            field_type,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::ManagedByRef { .. }
        );
        if !reference_like {
            return Self::field_value(
                bits,
                low,
                field_type,
                atoms,
                evidence,
                lookup,
                context,
                depth,
                None,
                None,
                word_bits,
                struct_bits,
                hfa_first,
            );
        }
        if bits.iter().all(|bit| bit.kind == BitSource::ZERO) {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::Null,
                    written_to_register: false,
                },
                ty: field_type.clone(),
                evidence: evidence.clone(),
            }));
        }
        let first = bits[0];
        if low != 0
            || first.kind != BitSource::FROM_ATOM
            || first.index != 0
            || !bits.iter().enumerate().all(|(index, bit)| {
                bit.kind == BitSource::FROM_ATOM
                    && bit.atom == first.atom
                    && bit.index == index as i32
            })
        {
            return None;
        }
        let atom = atoms.get(first.atom as usize)?.clone();
        match &atom.ty {
            TypeConstraint::Float { .. } => None,
            TypeConstraint::ManagedValue { .. } => {
                Self::atom_field(&atom, 0, field_type, lookup, context, evidence)
            }
            _ => Self::lane_word_field(
                &atoms.defined(&atom),
                0,
                field_type,
                lookup,
                context,
                evidence,
            )
            .or_else(|| {
                Self::part_of_choice(
                    &atom,
                    0,
                    field_type,
                    atoms,
                    evidence,
                    lookup,
                    context,
                    depth,
                    word_bits,
                    struct_bits,
                    hfa_first,
                )
            })
            .or(Some(atom)),
        }
    }

    fn lane_word_field(
        word: &Arc<SemanticExpression>,
        offset: i64,
        field_type: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = lookup?;
        let (aggregate, lane) = RegisterLanes::try_load_lane(word)?;
        let TypeConstraint::ManagedValue { ty: held, .. } = &aggregate.ty else {
            return None;
        };
        if !Self::is_register_pair_type(held, lookup, context) {
            return None;
        }
        let owner = held.clone();
        Self::tail_leaf(
            &LaneTail {
                receiver: aggregate,
                owner,
                start: lane as i64 * LANE_BYTES as i64,
            },
            offset,
            field_type,
            lookup,
            context,
            evidence,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn part_of_choice(
        atom: &Arc<SemanticExpression>,
        index: i32,
        field_type: &TypeConstraint,
        atoms: &mut Atoms,
        evidence: &EvidenceSet,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        depth: i32,
        word_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        struct_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        hfa_first: Option<&dyn Fn(&Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>>,
    ) -> Option<Arc<SemanticExpression>> {
        if depth >= MAX_CHOICE_DEPTH {
            return None;
        }
        let defined = atoms.defined(atom);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &defined.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        if !matches!(
            &defined.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
        ) {
            return None;
        }
        let part =
            |arm: &SemanticExpression, atoms: &mut Atoms| -> Option<Arc<SemanticExpression>> {
                let bits = Self::decompose(
                    &Arc::new(arm.clone()),
                    &atoms.definitions.clone(),
                    atoms,
                    0,
                    word_bits,
                    struct_bits,
                    hfa_first,
                )?;
                Self::leaf(
                    &bits,
                    index,
                    field_type,
                    atoms,
                    evidence,
                    lookup,
                    context,
                    depth + 1,
                    word_bits,
                    struct_bits,
                    hfa_first,
                )
            };
        let first = part(&arguments[1].clone(), atoms)?;
        let second = part(&arguments[2].clone(), atoms)?;
        if SemanticDefinitions::structurally_equal(&first, &second) {
            return Some(first);
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("ssa.select"),
                arguments: Arc::from(vec![
                    arguments[0].clone(),
                    (*first).clone(),
                    (*second).clone(),
                ]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: field_type.clone(),
            evidence: evidence.clone(),
        }))
    }

    fn small_value_bits(
        atom: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i32 {
        match atom {
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                    *width
                }
                _ => 0,
            },
            TypeConstraint::ManagedValue { ty: key, .. } => {
                let size = lookup.unboxed_instance_size(key, Some(context));
                if let Some(size) = size
                    && matches!(size, 1 | 2 | 4 | 8)
                    && lookup
                        .value_type_instance_fields(key, Some(context))
                        .is_some_and(|fields| {
                            super::value_image_decoding::ValueImageDecoding::is_enum_layout(&fields)
                        })
                {
                    return size * 8;
                }
                if Self::is_word_struct(key, lookup, context)
                    && let Some(bytes) = size
                {
                    return if bytes == LANE_BYTES {
                        BITS
                    } else {
                        -bytes * 8
                    };
                }
                0
            }
            _ => 0,
        }
    }

    fn is_word_struct(key: &TypeKey, lookup: &dyn IInstanceFieldLookup, context: &TypeKey) -> bool {
        !super::semantic_resolvers::is_primitive_value_type(key)
            && lookup.is_value_type(key, Some(context)) == Some(true)
            && matches!(
                lookup.unboxed_instance_size(key, Some(context)),
                Some(size) if size > 0 && size <= LANE_BYTES
            )
            && lookup
                .value_type_instance_fields(key, Some(context))
                .is_some_and(|fields| {
                    !fields.is_empty()
                        && !super::value_image_decoding::ValueImageDecoding::is_enum_layout(&fields)
                })
    }

    fn is_head_word_struct(
        key: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        !super::semantic_resolvers::is_primitive_value_type(key)
            && Self::is_register_pair_type(key, lookup, context)
            && lookup
                .value_type_instance_fields(key, Some(context))
                .is_some_and(|fields| !fields.is_empty())
            && !lookup
                .classify(&TypeConstraint::ManagedValue {
                    ty: key.clone(),
                    evidence: EvidenceSet::empty(),
                })
                .is_homogeneous_floating_aggregate()
    }

    fn atom_field(
        atom: &Arc<SemanticExpression>,
        offset: i64,
        field_type: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = lookup?;
        let TypeConstraint::ManagedValue { ty: owner, .. } = &atom.ty else {
            return None;
        };
        if !Self::is_word_struct(owner, lookup, context)
            && !Self::is_head_word_struct(owner, lookup, context)
        {
            return None;
        }
        Self::tail_leaf(
            &LaneTail {
                receiver: atom.clone(),
                owner: owner.clone(),
                start: 0,
            },
            offset,
            field_type,
            lookup,
            context,
            evidence,
        )
    }

    fn built(
        type_key: &TypeKey,
        fields: &[super::semantic_resolvers::ValueTypeField],
        values: &[Arc<SemanticExpression>],
        copied: &Definitions,
        constructors: Option<&dyn super::semantic_resolvers::IConstructorSignatureLookup>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let value_type = TypeConstraint::ManagedValue {
            ty: type_key.clone(),
            evidence: evidence.clone(),
        };
        if values.iter().all(|value| Self::is_zero_or_default(value)) {
            return Some(Self::default_intrinsic(&value_type, evidence));
        }
        // 每个字段都是同一颗 T 的同名字段：就是那颗 T（整颗搬运）。
        if let Some(first_read) = Self::copies_field_read(&values[0], copied)
            && let TypeConstraint::ManagedValue { ty: holder, .. } = &first_read.2
            && TypeKey::same_definition(holder, type_key)
        {
            let receiver = first_read.0.clone();
            let all_same = values.iter().enumerate().all(|(position, value)| {
                Self::copies_field_read(value, copied).is_some_and(
                    |(other_receiver, field_name, _)| {
                        field_name == fields[position].key.name
                            && SemanticDefinitions::structurally_equal(
                                &Self::expanded_receiver(&other_receiver, copied, 0),
                                &Self::expanded_receiver(&receiver, copied, 0),
                            )
                    },
                )
            });
            if all_same {
                return Some(receiver);
            }
        }
        if type_key.namespace.as_ref() == "System"
            && type_key.name.as_ref() == "Nullable`1"
            && fields.len() == 2
        {
            return match &values[0].kind {
                SemanticExpressionKind::Constant {
                    value: ConstValue::I64(1) | ConstValue::I32(1) | ConstValue::Bool(true),
                    ..
                } => Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: type_key.clone(),
                        arguments: Arc::from(vec![(*values[1]).clone()]),
                        parameter_types: Arc::from(vec![fields[1].ty.clone()]),
                        members: Arc::from(Vec::new()),
                        collection_items: Arc::from(Vec::new()),
                    },
                    ty: value_type,
                    evidence: evidence.clone(),
                })),
                _ if Self::is_zero_or_default(&values[0]) => {
                    Some(Self::default_intrinsic(&value_type, evidence))
                }
                _ => None,
            };
        }
        if type_key.namespace.as_ref() == "System"
            && type_key.name.as_ref() == "Decimal"
            && fields.len() == 4
        {
            let find = |name: &str| {
                fields
                    .iter()
                    .position(|field| field.key.name.as_ref() == name)
            };
            if let (Some(flags_index), Some(hi_index), Some(lo_index), Some(mid_index)) =
                (find("flags"), find("hi"), find("lo"), find("mid"))
                && let Some(raw_flags) = SemanticConstants::try_int64(&values[flags_index])
            {
                let f = raw_flags as u32;
                let scale_value = ((f >> 16) & 0xFF) as u8;
                if (f & 0x7F00_FFFF) == 0 && scale_value <= 28 {
                    let i32_type = TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    };
                    let bool_type = TypeConstraint::Integer {
                        width: 1,
                        signedness: Signedness::Unsigned,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    };
                    let byte_type = TypeConstraint::Integer {
                        width: 8,
                        signedness: Signedness::Unsigned,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    };
                    let is_negative = SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::Bool((f & 0x8000_0000) != 0),
                            written_to_register: false,
                        },
                        ty: bool_type.clone(),
                        evidence: evidence.clone(),
                    };
                    let scale = SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::U8(scale_value),
                            written_to_register: false,
                        },
                        ty: byte_type.clone(),
                        evidence: evidence.clone(),
                    };
                    return Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: type_key.clone(),
                            arguments: Arc::from(vec![
                                (*values[lo_index]).clone(),
                                (*values[mid_index]).clone(),
                                (*values[hi_index]).clone(),
                                is_negative,
                                scale,
                            ]),
                            parameter_types: Arc::from(vec![
                                i32_type.clone(),
                                i32_type.clone(),
                                i32_type.clone(),
                                bool_type,
                                byte_type,
                            ]),
                            members: Arc::from(Vec::new()),
                            collection_items: Arc::from(Vec::new()),
                        },
                        ty: value_type,
                        evidence: evidence.clone(),
                    }));
                }
            }
            return None;
        }
        if let Some(constructors) = constructors
            && let Some(parameters) =
                constructors.constructor_parameter_types(type_key, fields.len() as i32)
            && parameters.len() == fields.len()
            && fields
                .iter()
                .zip(parameters.iter())
                .all(|(field, parameter)| {
                    TypeConstraintShape::same(Some(&field.ty), Some(parameter))
                })
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: type_key.clone(),
                    arguments: Arc::from(values.iter().map(|v| (**v).clone()).collect::<Vec<_>>()),
                    parameter_types: parameters.clone(),
                    members: Arc::from(Vec::new()),
                    collection_items: Arc::from(Vec::new()),
                },
                ty: value_type,
                evidence: evidence.clone(),
            }));
        }
        let kept: Vec<usize> = (0..fields.len())
            .filter(|position| !Self::is_zero_or_default(&values[*position]))
            .collect();
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: type_key.clone(),
                arguments: Arc::from(
                    kept.iter()
                        .map(|position| (*values[*position]).clone())
                        .collect::<Vec<_>>(),
                ),
                parameter_types: Arc::from(
                    kept.iter()
                        .map(|position| fields[*position].ty.clone())
                        .collect::<Vec<_>>(),
                ),
                members: Arc::from(
                    kept.iter()
                        .map(|position| fields[*position].key.clone())
                        .collect::<Vec<_>>(),
                ),
                collection_items: Arc::from(Vec::new()),
            },
            ty: value_type,
            evidence: evidence.clone(),
        }))
    }

    fn default_intrinsic(ty: &TypeConstraint, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("Default"),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: ty.clone(),
            evidence: evidence.clone(),
        })
    }

    /// Copies.FieldRead：剥 cast、顺局部定义，认字段读（或内联 getter）。
    /// Receiver with local definitions and casts unfolded, so two spellings of
    /// the same source value compare equal.
    fn expanded_receiver(
        expression: &Arc<SemanticExpression>,
        copied: &Definitions,
        depth: i32,
    ) -> Arc<SemanticExpression> {
        if depth > 4 {
            return expression.clone();
        }
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "cast" => {
                Self::expanded_receiver(operand, copied, depth + 1)
            }
            SemanticExpressionKind::Local { id, .. } => match copied.get(id) {
                Some(defined) => Self::expanded_receiver(defined, copied, depth + 1),
                None => expression.clone(),
            },
            // An inlined getter and the field it reads are the same value:
            // `enumerator.get_Current()` vs `enumerator._current`. Both
            // spellings reach this comparison (see `copies_field_read`).
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                inlined_field: Some(field),
                receiver: Some(receiver),
                ..
            } => {
                let receiver = Self::expanded_receiver(receiver, copied, depth + 1);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: field.clone(),
                        receiver: Some(receiver),
                        is_static: false,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => {
                let receiver = Self::expanded_receiver(receiver, copied, depth + 1);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: Some(receiver),
                        is_static: *is_static,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            _ => expression.clone(),
        }
    }

    /// C# `Copies.FieldRead`: (receiver, field name, field value type).
    fn copies_field_read(
        value: &Arc<SemanticExpression>,
        copied: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, Arc<str>, TypeConstraint)> {
        let mut current = value.clone();
        for _depth in 0..4 {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if operator.as_ref() == "cast" =>
                {
                    current = operand.clone();
                    continue;
                }
                SemanticExpressionKind::Local { id, .. } => match copied.get(id) {
                    Some(defined) => {
                        current = defined.clone();
                        continue;
                    }
                    None => return None,
                },
                SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Getter,
                    ..
                } => {
                    let read = Self::as_field_read(&current, copied);
                    return match &read.kind {
                        SemanticExpressionKind::Field { key, receiver, .. } => {
                            receiver.clone().map(|receiver| {
                                (
                                    receiver,
                                    key.name.clone(),
                                    TypeConstraint::ManagedValue {
                                        ty: key.declaring_type.clone(),
                                        evidence: read.evidence.clone(),
                                    },
                                )
                            })
                        }
                        _ => None,
                    };
                }
                // `new E(e.value__)` for a single-field enum E is `e`.
                SemanticExpressionKind::NewObject {
                    object_type,
                    arguments,
                    ..
                } if arguments.len() == 1 => {
                    if let SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        ..
                    } = &arguments[0].kind
                        && key.name.as_ref() == "value__"
                        && TypeKey::same_definition(&key.declaring_type, object_type)
                    {
                        current = receiver.clone();
                        continue;
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn is_zero_or_default(expression: &Arc<SemanticExpression>) -> bool {
        Self::is_zero_constant(expression)
            || matches!(
                &expression.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Null,
                    ..
                }
            )
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "Default" && arguments.is_empty())
    }

    fn target_value_type(target: &Arc<SemanticExpression>) -> Option<TypeKey> {
        match &target.ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } if matches!(&target.kind, SemanticExpressionKind::ArrayElement { .. }) => {
                Some(reference.clone())
            }
            _ => None,
        }
    }

    /// 打包 64 位结构体归纳变量提升（C# `LiftPackedStructInductionVariables`）：
    /// Clang 在循环里把整颗 8 字节结构体装在单个 64 位 GPR 里，并用
    /// `k = k + (step << 32)`（低 32 位零进位）直接递增高半字段。当局部 `k` 的全部
    /// 定义仅包含可构造初值与高半仿射步进、且全部非步进读取均落入同一种 8 字节
    /// 双 4 字节结构体形参/目标时，把 `k` 提升回该结构体局部，步进改写为 `k.f1 = k.f1 + step`。
    fn lift_packed_struct_induction_variables(
        method: SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        constructors: &dyn super::semantic_resolvers::IConstructorSignatureLookup,
        context: &TypeKey,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        // (block, stmt) -> 初值 / 步进值；C# 的 List 按语句序，Rust Vec 同序追加。
        let mut base_defs: HashMap<i32, Vec<(i32, i32, Arc<SemanticExpression>)>> = HashMap::new();
        let mut step_defs: HashMap<i32, Vec<(i32, i32, i32)>> = HashMap::new();
        let mut non_step_uses: HashMap<i32, i32> = HashMap::new();
        // C# Dictionary<int, ManagedValue?>：`None` 外层值 = 冲突已置空（键在但类型为 null）。
        let mut consumer_types: HashMap<i32, Option<TypeConstraint>> = HashMap::new();
        let mut disqualified: HashSet<i32> = HashSet::new();

        fn record_reads(
            expr: &Arc<SemanticExpression>,
            expected_type: Option<&TypeConstraint>,
            non_step_uses: &mut HashMap<i32, i32>,
            consumer_types: &mut HashMap<i32, Option<TypeConstraint>>,
            disqualified: &mut HashSet<i32>,
        ) {
            match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    *non_step_uses.entry(*id).or_insert(0) += 1;
                    match expected_type {
                        None => {
                            disqualified.insert(*id);
                        }
                        Some(expected) => match consumer_types.get(id) {
                            None => {
                                consumer_types.insert(*id, Some(expected.clone()));
                            }
                            Some(Some(prev)) => {
                                let same = matches!((prev, expected),
                                    (TypeConstraint::ManagedValue { ty: a, .. },
                                     TypeConstraint::ManagedValue { ty: b, .. })
                                    if TypeKey::same_definition(a, b));
                                if !same {
                                    consumer_types.insert(*id, None);
                                    disqualified.insert(*id);
                                }
                            }
                            Some(None) => {
                                disqualified.insert(*id);
                            }
                        },
                    }
                }
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    if let Some(receiver) = receiver {
                        record_reads(receiver, None, non_step_uses, consumer_types, disqualified);
                    }
                    for (index, argument) in arguments.iter().enumerate() {
                        // C#：ParameterTypes 非空且下标在范围内时按位置取，非 ManagedValue 则按 null。
                        let param_managed = (!parameter_types.is_empty()
                            && index < parameter_types.len()
                            && matches!(
                                &parameter_types[index],
                                TypeConstraint::ManagedValue { .. }
                            ))
                        .then(|| &parameter_types[index]);
                        record_reads(
                            &Arc::new(argument.clone()),
                            param_managed,
                            non_step_uses,
                            consumer_types,
                            disqualified,
                        );
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for (index, argument) in arguments.iter().enumerate() {
                        let param_managed = (!parameter_types.is_empty()
                            && index < parameter_types.len()
                            && matches!(
                                &parameter_types[index],
                                TypeConstraint::ManagedValue { .. }
                            ))
                        .then(|| &parameter_types[index]);
                        record_reads(
                            &Arc::new(argument.clone()),
                            param_managed,
                            non_step_uses,
                            consumer_types,
                            disqualified,
                        );
                    }
                }
                _ => {
                    for child in SemanticExpressionWalk::children(expr) {
                        record_reads(&child, None, non_step_uses, consumer_types, disqualified);
                    }
                }
            }
        }

        fn managed_of_target(target: &Arc<SemanticExpression>) -> Option<TypeConstraint> {
            // 内嵌 `target_value_type`（嵌套 fn 里没有 Self）：ManagedValue 型即取其类型；
            // 数组元素定成引用形时按元素值类型看（与外层 TargetValueType 一致）。
            let ty = match &target.ty {
                TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                TypeConstraint::ManagedReference {
                    ty: Some(reference),
                    ..
                } if matches!(&target.kind, SemanticExpressionKind::ArrayElement { .. }) => {
                    Some(reference.clone())
                }
                _ => None,
            }?;
            Some(TypeConstraint::ManagedValue {
                ty,
                evidence: target.evidence.clone(),
            })
        }

        for block in &method.blocks {
            for (index, stmt) in block.statements.iter().enumerate() {
                let index = index as i32;
                match &stmt.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. }) =>
                    {
                        let target_id = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        if let Some(step) = Self::try_high_word_step(value, target_id) {
                            step_defs
                                .entry(target_id)
                                .or_default()
                                .push((block.id, index, step));
                            continue;
                        }
                        if SemanticExpressionWalk::all(Some(value)).iter().any(|node| {
                            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == target_id)
                        }) {
                            disqualified.insert(target_id);
                        } else {
                            base_defs
                                .entry(target_id)
                                .or_default()
                                .push((block.id, index, value.clone()));
                        }
                        let expected = managed_of_target(target);
                        record_reads(
                            value,
                            expected.as_ref(),
                            &mut non_step_uses,
                            &mut consumer_types,
                            &mut disqualified,
                        );
                    }
                    SemanticStatementKind::Assign { target, value } => {
                        record_reads(
                            target,
                            None,
                            &mut non_step_uses,
                            &mut consumer_types,
                            &mut disqualified,
                        );
                        let expected = managed_of_target(target);
                        record_reads(
                            value,
                            expected.as_ref(),
                            &mut non_step_uses,
                            &mut consumer_types,
                            &mut disqualified,
                        );
                    }
                    SemanticStatementKind::Return {
                        value: Some(returned),
                    } => {
                        let expected =
                            matches!(&method.return_type, TypeConstraint::ManagedValue { .. })
                                .then(|| &method.return_type);
                        record_reads(
                            returned,
                            expected,
                            &mut non_step_uses,
                            &mut consumer_types,
                            &mut disqualified,
                        );
                    }
                    _ => {
                        for root in SemanticExpressionWalk::roots(stmt) {
                            record_reads(
                                &root,
                                None,
                                &mut non_step_uses,
                                &mut consumer_types,
                                &mut disqualified,
                            );
                        }
                    }
                }
            }
        }

        if base_defs.is_empty() {
            return method;
        }

        let single_defs = SemanticDefinitions::collect(&method);
        let stability = SemanticValueStability::new(&method);
        // id -> (期望的 ManagedValue 类型, 高半字段, 逐语句位点已构造初值, 逐语句位点步进)
        let mut lifted: HashMap<
            i32,
            (
                TypeConstraint,
                Option<super::semantic_resolvers::ValueTypeField>,
                HashMap<(i32, i32), Arc<SemanticExpression>>,
                HashMap<(i32, i32), i32>,
            ),
        > = HashMap::new();

        for (id, bases) in &base_defs {
            let steps: Option<&Vec<(i32, i32, i32)>> = step_defs.get(id);
            let has_steps = steps.is_some_and(|steps| !steps.is_empty());
            // 单赋值无步进的普通局部由常规使用点 TryConstruct 折叠；本趟处理跨分支多定义（φ）或带高半仿射步进的打包局部。
            if !has_steps && bases.len() < 2 {
                continue;
            }
            if disqualified.contains(id)
                || bases.is_empty()
                || non_step_uses.get(id).copied().unwrap_or(0) == 0
            {
                continue;
            }
            let Some(Some(expected_managed)) = consumer_types.get(id) else {
                continue;
            };
            let TypeConstraint::ManagedValue {
                ty: struct_type, ..
            } = expected_managed
            else {
                continue;
            };
            if lookup.is_value_type(struct_type, Some(context)) != Some(true) {
                continue;
            }
            let Some(struct_size) = lookup.unboxed_instance_size(struct_type, Some(context)) else {
                continue;
            };
            if !(struct_size > 0 && struct_size <= 8) {
                continue;
            }
            let Some(raw_fields) = lookup.value_type_instance_fields(struct_type, Some(context))
            else {
                continue;
            };
            if raw_fields.len() < 2 {
                continue;
            }
            let size_of = |ty: &TypeConstraint| Self::scalar_field_bytes(ty, Some(lookup), context);
            let mut leaves: Vec<super::semantic_resolvers::ValueTypeField> = raw_fields
                .iter()
                .enumerate()
                .filter(|(field_index, field)| {
                    let Some(width) = size_of(&field.ty) else {
                        return false;
                    };
                    !raw_fields.iter().enumerate().any(|(other_index, other)| {
                        other_index != *field_index
                            && size_of(&other.ty).is_some_and(|other_width| {
                                other_width < width
                                    && other.offset >= field.offset
                                    && other.offset + other_width <= field.offset + width
                            })
                    })
                })
                .map(|(_, field)| field.clone())
                .collect();
            leaves.sort_by_key(|field| field.offset);
            let mut high_field: Option<super::semantic_resolvers::ValueTypeField> = None;
            if has_steps {
                if struct_size != 8
                    || leaves.len() != 2
                    || leaves[0].offset != 0
                    || size_of(&leaves[0].ty) != Some(4)
                    || leaves[1].offset != 4
                    || !matches!(&leaves[1].ty, TypeConstraint::Integer { width: 32, .. })
                {
                    continue;
                }
                high_field = Some(leaves[1].clone());
            } else if leaves.len() < 2 {
                continue;
            }

            let mut built_bases: HashMap<(i32, i32), Arc<SemanticExpression>> = HashMap::new();
            let mut all_bases_ok = true;
            for (bid, sidx, val) in bases {
                let constructed: Option<Arc<SemanticExpression>> =
                    if let TypeConstraint::ManagedValue { ty: val_struct, .. } = &val.ty
                        && TypeKey::same_definition(val_struct, struct_type)
                    {
                        Some(val.clone())
                    } else if let Some(raw_const) = SemanticConstants::try_int64(val) {
                        let u = raw_const as u64;
                        if u == 0 {
                            Some(Self::default_intrinsic(expected_managed, &val.evidence))
                        } else if struct_size == 8
                            && leaves.len() == 2
                            && leaves[0].offset == 0
                            && leaves[1].offset == 4
                        {
                            let lo_expr = Self::constant_for_4byte_field(
                                u as u32,
                                &leaves[0].ty,
                                &val.evidence,
                            );
                            let hi_expr = Self::constant_for_4byte_field(
                                (u >> 32) as u32,
                                &leaves[1].ty,
                                &val.evidence,
                            );
                            match (lo_expr, hi_expr) {
                                (Some(lo), Some(hi)) => Self::built(
                                    struct_type,
                                    &leaves,
                                    &[lo, hi],
                                    &single_defs,
                                    Some(constructors),
                                    &val.evidence,
                                ),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    } else {
                        // C# CopyableDefinitionsAt 返回按位置过滤的稳定定义字典；Rust 侧展开成 IndexMap。
                        let stable = stability.copyable_definitions_at(&single_defs, *bid, *sidx);
                        let expanded: Definitions = stable
                            .keys()
                            .iter()
                            .filter_map(|key| stable.get(*key).map(|value| (*key, value)))
                            .collect();
                        Self::try_construct(
                            struct_type,
                            val,
                            &expanded,
                            lookup,
                            Some(constructors),
                            context,
                            &val.evidence,
                            true,
                            None,
                            None,
                            0,
                            Some(&single_defs),
                        )
                    };
                let Some(constructed) = constructed else {
                    all_bases_ok = false;
                    break;
                };
                built_bases.insert((*bid, *sidx), constructed);
            }
            if !all_bases_ok {
                continue;
            }

            let mut step_map: HashMap<(i32, i32), i32> = HashMap::new();
            if let Some(steps) = steps {
                for (bid, sidx, step) in steps {
                    step_map.insert((*bid, *sidx), *step);
                }
            }
            lifted.insert(
                *id,
                (expected_managed.clone(), high_field, built_bases, step_map),
            );
        }

        if lifted.is_empty() {
            return method;
        }

        let mut rewritten_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut block_changed = false;
            for index in 0..statements.len() {
                let stmt = statements[index].clone();
                let mut handled = false;
                if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(info) = lifted.get(id)
                {
                    let typed_local = Arc::new(SemanticExpression {
                        kind: target.kind.clone(),
                        ty: info.0.clone(),
                        evidence: target.evidence.clone(),
                    });
                    if let Some(built_init) = info.2.get(&(block.id, index as i32)) {
                        statements[index] = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: typed_local,
                                value: built_init.clone(),
                            },
                            evidence: stmt.evidence.clone(),
                        };
                        block_changed = true;
                        folded.set(folded.get() + 1);
                        handled = true;
                    } else if let (Some(high), Some(step_delta)) =
                        (&info.1, info.3.get(&(block.id, index as i32)))
                    {
                        let high_field_read = Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Field {
                                key: high.key.clone(),
                                receiver: Some(typed_local),
                                is_static: false,
                            },
                            ty: high.ty.clone(),
                            evidence: stmt.evidence.clone(),
                        });
                        let delta_const = Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(*step_delta as i64),
                                written_to_register: false,
                            },
                            ty: high.ty.clone(),
                            evidence: stmt.evidence.clone(),
                        });
                        let next_high = Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from("+"),
                                left: high_field_read.clone(),
                                right: delta_const,
                            },
                            ty: high.ty.clone(),
                            evidence: stmt.evidence.clone(),
                        });
                        statements[index] = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: high_field_read,
                                value: next_high,
                            },
                            evidence: stmt.evidence.clone(),
                        };
                        block_changed = true;
                        folded.set(folded.get() + 1);
                        handled = true;
                    }
                }
                if handled {
                    continue;
                }
                let mapped =
                    SemanticExpressionMap::map_statement(&stmt, &|node| match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => match lifted.get(id) {
                            Some(info) => Arc::new(SemanticExpression {
                                kind: node.kind.clone(),
                                ty: info.0.clone(),
                                evidence: node.evidence.clone(),
                            }),
                            None => node.clone(),
                        },
                        _ => node.clone(),
                    });
                if mapped != stmt {
                    statements[index] = mapped;
                    block_changed = true;
                }
            }
            if block_changed {
                rewritten_blocks.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if rewritten_blocks.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten_blocks)
        }
    }

    /// 高半仿射步进：`k + (step << 32)`（或交换操作数），步进的低 32 位必须为零。
    fn try_high_word_step(expression: &Arc<SemanticExpression>, local_id: i32) -> Option<i32> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "+" {
            return None;
        }
        let is_self = |expr: &Arc<SemanticExpression>| matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id);
        let raw = if is_self(left) {
            SemanticConstants::try_int64(right)?
        } else if is_self(right) {
            SemanticConstants::try_int64(left)?
        } else {
            return None;
        };
        let bits = raw as u64;
        if bits & 0xFFFF_FFFF != 0 {
            return None;
        }
        let step = (bits >> 32) as u32 as i32;
        (step != 0).then_some(step)
    }

    /// 4 字节字段的常量（位型直转；与 C# `ConstantFor4ByteField` 一致，float 位型精确）。
    fn constant_for_4byte_field(
        bits: u32,
        field_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let make = |value: ConstValue| {
            Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value,
                    written_to_register: false,
                },
                ty: field_type.clone(),
                evidence: evidence.clone(),
            }))
        };
        match field_type {
            TypeConstraint::Float { width: 32, .. } => make(ConstValue::F32(f32::from_bits(bits))),
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Unsigned,
                ..
            } => make(ConstValue::I64(bits as i64)),
            TypeConstraint::Integer { width: 32, .. } => make(ConstValue::I64(bits as i32 as i64)),
            TypeConstraint::Enum { .. } | TypeConstraint::ManagedValue { .. } => {
                make(ConstValue::I64(bits as i32 as i64))
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_construct(
        type_key: &TypeKey,
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        constructors: Option<&dyn super::semantic_resolvers::IConstructorSignatureLookup>,
        context: &TypeKey,
        evidence: &EvidenceSet,
        assignment: bool,
        float_bit_locals: Option<&HashSet<i32>>,
        retyped_float_locals: Option<&std::cell::RefCell<HashSet<i32>>>,
        depth: i32,
        all_definitions: Option<&Definitions>,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 4 {
            return None;
        }
        // 条件选择：递归对整数臂做按位构造（C# 的 PeelWrap 表示法与上层 TryConstruct 的绑定见下）。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
        {
            fn peel_wrap(e: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
                if let SemanticExpressionKind::Unary { operator, operand } = &e.kind
                    && matches!(operator.as_ref(), "cast" | "from_pointer")
                    && matches!(
                        &operand.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                    )
                {
                    return operand.clone();
                }
                e.clone()
            }
            let (sel_cond, sel_true, sel_false) = (
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
                Arc::new(arguments[2].clone()),
            );
            let true_is_target = matches!(&sel_true.ty, TypeConstraint::ManagedValue { ty, .. } if TypeKey::same_definition(ty, type_key));
            let false_is_target = matches!(&sel_false.ty, TypeConstraint::ManagedValue { ty, .. } if TypeKey::same_definition(ty, type_key));
            let true_built = if true_is_target {
                Some(sel_true.clone())
            } else {
                Self::try_construct(
                    type_key,
                    &peel_wrap(&sel_true),
                    definitions,
                    lookup,
                    constructors,
                    context,
                    evidence,
                    assignment,
                    float_bit_locals,
                    retyped_float_locals,
                    depth + 1,
                    all_definitions,
                )
            };
            let false_built = if false_is_target {
                Some(sel_false.clone())
            } else {
                Self::try_construct(
                    type_key,
                    &peel_wrap(&sel_false),
                    definitions,
                    lookup,
                    constructors,
                    context,
                    evidence,
                    assignment,
                    float_bit_locals,
                    retyped_float_locals,
                    depth + 1,
                    all_definitions,
                )
            };
            if let (Some(true_built), Some(false_built)) = (true_built, false_built)
                && (!true_is_target || !false_is_target)
            {
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut kind
                {
                    *args = Arc::from(vec![
                        (*sel_cond).clone(),
                        (*true_built).clone(),
                        (*false_built).clone(),
                    ]);
                }
                return Some(Arc::new(SemanticExpression {
                    kind,
                    ty: TypeConstraint::ManagedValue {
                        ty: type_key.clone(),
                        evidence: evidence.clone(),
                    },
                    evidence: evidence.clone(),
                }));
            }
            return None;
        }

        let fields_opt = lookup.value_type_instance_fields(type_key, Some(context));
        if matches!(&fields_opt, Some(fields) if fields.is_empty())
            && super::async_state_machine_graph::AsyncStateMachineGraph::is_side_effect_free(value)
        {
            return Some(Self::default_intrinsic(
                &TypeConstraint::ManagedValue {
                    ty: type_key.clone(),
                    evidence: evidence.clone(),
                },
                evidence,
            ));
        }
        let size = lookup.unboxed_instance_size(type_key, Some(context))?;
        if !(1..=8).contains(&size) {
            return None;
        }
        let fields = fields_opt?;
        if fields.is_empty() {
            return None;
        }

        // 单字段包装结构体：递归构造唯一内嵌字段后包装。
        if fields.len() == 1 {
            let field = &fields[0];
            if field.offset == 0
                && let TypeConstraint::ManagedValue { ty: wrapped, .. } = &field.ty
                && !super::semantic_resolvers::is_primitive_value_type(wrapped)
                && lookup.is_value_type(wrapped, Some(context)) == Some(true)
                && lookup.unboxed_instance_size(wrapped, Some(context)) == Some(size)
                && let Some(inner_built) = Self::try_construct(
                    wrapped,
                    value,
                    definitions,
                    lookup,
                    constructors,
                    context,
                    evidence,
                    assignment,
                    float_bit_locals,
                    retyped_float_locals,
                    depth + 1,
                    all_definitions,
                )
            {
                let wrapper_constraint = TypeConstraint::ManagedValue {
                    ty: type_key.clone(),
                    evidence: evidence.clone(),
                };
                if let Some(constructors) = constructors
                    && let Some(wrap_params) = constructors.constructor_parameter_types(type_key, 1)
                    && wrap_params.len() == 1
                    && TypeConstraintShape::same(Some(&field.ty), Some(&wrap_params[0]))
                {
                    return Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: type_key.clone(),
                            arguments: Arc::from(vec![(*inner_built).clone()]),
                            parameter_types: wrap_params,
                            members: Arc::from(Vec::new()),
                            collection_items: Arc::from(Vec::new()),
                        },
                        ty: wrapper_constraint,
                        evidence: evidence.clone(),
                    }));
                }
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: type_key.clone(),
                        arguments: Arc::from(vec![(*inner_built).clone()]),
                        parameter_types: Arc::from(vec![field.ty.clone()]),
                        members: Arc::from(vec![field.key.clone()]),
                        collection_items: Arc::from(Vec::new()),
                    },
                    ty: wrapper_constraint,
                    evidence: evidence.clone(),
                }));
            }
            return None;
        }

        // 只取最里层叶子字段（不被别的字段包含）。
        let size_of = |ty: &TypeConstraint| Self::scalar_field_bytes(ty, Some(lookup), context);
        let mut leaves: Vec<super::semantic_resolvers::ValueTypeField> = fields
            .iter()
            .enumerate()
            .filter(|(field_index, field)| {
                let Some(width) = size_of(&field.ty) else {
                    return false;
                };
                !fields.iter().enumerate().any(|(other_index, other)| {
                    other_index != *field_index
                        && size_of(&other.ty).is_some_and(|other_width| {
                            other_width < width
                                && other.offset >= field.offset
                                && other.offset + other_width <= field.offset + width
                        })
                })
            })
            .map(|(_, field)| field.clone())
            .collect();
        leaves.sort_by_key(|field| field.offset);
        if leaves.len() < 2
            || leaves.iter().any(|field| size_of(&field.ty).is_none())
            || leaves
                .iter()
                .map(|field| field.offset + size_of(&field.ty).expect("checked above"))
                .max()
                .unwrap_or(0)
                > size
        {
            return None;
        }

        let by_constructor = constructors.and_then(|constructors| {
            constructors.constructor_parameter_types(type_key, leaves.len() as i32)
        });
        let by_constructor = by_constructor.filter(|parameters| {
            parameters.len() == leaves.len()
                && leaves
                    .iter()
                    .zip(parameters.iter())
                    .all(|(field, parameter)| {
                        TypeConstraintShape::same(Some(&field.ty), Some(parameter))
                    })
        });

        let struct_bits_fn = |ty: &TypeConstraint| Self::small_value_bits(ty, lookup, context);
        let hfa_first_fn =
            |expr: &Arc<SemanticExpression>| Self::hfa_head_float_field(expr, lookup, context);
        let mut atoms = Atoms::new(definitions);
        let mut bits = Self::decompose(
            value,
            definitions,
            &mut atoms,
            0,
            None,
            Some(&struct_bits_fn),
            Some(&hfa_first_fn),
        );
        let mut constant_only_fallback = false;
        let head_unexpanded = bits.as_ref().is_some_and(|bits| {
            let first_offset = (leaves[0].offset * 8) as usize;
            matches!(&bits[first_offset], BitSource { kind: BitSource::FROM_ATOM, atom, .. }
            if atoms.get(*atom as usize).is_some_and(|head_expr| {
                matches!(&head_expr.kind, SemanticExpressionKind::Local { id, .. }
                    if !definitions.contains_key(id)
                        && all_definitions.is_some_and(|all| all.contains_key(id)))
            }))
        });
        if bits.is_none() || head_unexpanded {
            if let Some(all_definitions) = all_definitions
                && let SemanticExpressionKind::Local { id, .. } = &value.kind
                && !definitions.contains_key(id)
                && all_definitions.contains_key(id)
            {
                let mut fallback_atoms = Atoms::new(all_definitions);
                if let Some(fallback_bits) = Self::decompose(
                    value,
                    all_definitions,
                    &mut fallback_atoms,
                    0,
                    None,
                    Some(&struct_bits_fn),
                    Some(&hfa_first_fn),
                ) {
                    atoms = fallback_atoms;
                    bits = Some(fallback_bits);
                    constant_only_fallback = true;
                }
            }
        }
        let bits = bits?;

        // 每个字段都恰是同一颗值在自己位移上的那几位：那是整颗值搬过来，不是拼出来的。
        let head_bit = bits[(leaves[0].offset * 8) as usize];
        if head_bit.kind == BitSource::FROM_ATOM
            && leaves.iter().all(|field| {
                let start = bits[(field.offset * 8) as usize];
                start.kind == BitSource::FROM_ATOM
                    && start.atom == head_bit.atom
                    && start.index == field.offset * 8
            })
            && atoms.get(head_bit.atom as usize).is_some_and(|head_expr| {
                !matches!(
                    head_expr.kind,
                    SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. }
                ) || Self::is_opaque_struct_mask_or_arithmetic(head_expr)
            })
        {
            return None;
        }

        let pending_float_locals: std::cell::RefCell<HashSet<i32>> =
            std::cell::RefCell::new(HashSet::new());
        let mut arguments: Vec<SemanticExpression> = Vec::with_capacity(leaves.len());
        let mut from_atoms = 0;
        for field in &leaves {
            let argument = Self::field_value(
                &bits,
                field.offset * 8,
                &field.ty,
                &mut atoms,
                evidence,
                Some(lookup),
                context,
                0,
                float_bit_locals,
                Some(&pending_float_locals),
                None,
                Some(&struct_bits_fn),
                Some(&hfa_first_fn),
            )?;
            if !matches!(&argument.kind, SemanticExpressionKind::Constant { .. }) {
                from_atoms += 1;
            }
            arguments.push((*argument).clone());
        }
        if constant_only_fallback && from_atoms > 0 {
            return None;
        }
        if from_atoms == 0 {
            if arguments
                .iter()
                .all(|argument| Self::is_zero_constant(&Arc::new(argument.clone())))
            {
                if matches!(&value.kind, SemanticExpressionKind::Constant { .. }) {
                    return None;
                }
                return Some(Self::default_intrinsic(
                    &TypeConstraint::ManagedValue {
                        ty: type_key.clone(),
                        evidence: evidence.clone(),
                    },
                    evidence,
                ));
            }
            if matches!(&value.kind, SemanticExpressionKind::Constant { .. })
                && (!assignment
                    || leaves
                        .iter()
                        .any(|field| matches!(&field.ty, TypeConstraint::Float { .. })))
            {
                return None;
            }
        }
        if let Some(retyped) = retyped_float_locals
            && !pending_float_locals.borrow().is_empty()
        {
            retyped
                .borrow_mut()
                .extend(pending_float_locals.borrow().iter().copied());
        }

        // Nullable<T> 私有字段不能写成对象初始化器。
        if type_key.namespace.as_ref() == "System"
            && type_key.name.as_ref() == "Nullable`1"
            && leaves.len() == 2
        {
            let nullable_constraint = TypeConstraint::ManagedValue {
                ty: type_key.clone(),
                evidence: evidence.clone(),
            };
            return match &arguments[0].kind {
                SemanticExpressionKind::Constant {
                    value: ConstValue::I64(1) | ConstValue::I32(1) | ConstValue::Bool(true),
                    ..
                } => Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: type_key.clone(),
                        arguments: Arc::from(vec![arguments[1].clone()]),
                        parameter_types: Arc::from(vec![leaves[1].ty.clone()]),
                        members: Arc::from(Vec::new()),
                        collection_items: Arc::from(Vec::new()),
                    },
                    ty: nullable_constraint,
                    evidence: evidence.clone(),
                })),
                _ if Self::is_zero_or_default(&Arc::new(arguments[0].clone())) => {
                    Some(Self::default_intrinsic(&nullable_constraint, evidence))
                }
                _ => None,
            };
        }

        if let Some(parameters) = by_constructor {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: type_key.clone(),
                    arguments: Arc::from(arguments.clone()),
                    parameter_types: parameters,
                    members: Arc::from(Vec::new()),
                    collection_items: Arc::from(Vec::new()),
                },
                ty: TypeConstraint::ManagedValue {
                    ty: type_key.clone(),
                    evidence: evidence.clone(),
                },
                evidence: evidence.clone(),
            }));
        }

        let kept: Vec<usize> = (0..leaves.len())
            .filter(|position| !Self::is_zero_constant(&Arc::new(arguments[*position].clone())))
            .collect();
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: type_key.clone(),
                arguments: Arc::from(
                    kept.iter()
                        .map(|position| arguments[*position].clone())
                        .collect::<Vec<_>>(),
                ),
                parameter_types: Arc::from(
                    kept.iter()
                        .map(|position| leaves[*position].ty.clone())
                        .collect::<Vec<_>>(),
                ),
                members: Arc::from(
                    kept.iter()
                        .map(|position| leaves[*position].key.clone())
                        .collect::<Vec<_>>(),
                ),
                collection_items: Arc::from(Vec::new()),
            },
            ty: TypeConstraint::ManagedValue {
                ty: type_key.clone(),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }))
    }

    fn is_zero_constant(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        match value {
            ConstValue::I64(0)
            | ConstValue::U64(0)
            | ConstValue::I32(0)
            | ConstValue::U32(0)
            | ConstValue::I16(0)
            | ConstValue::U16(0)
            | ConstValue::I8(0)
            | ConstValue::U8(0) => true,
            ConstValue::F32(v) => *v == 0.0,
            ConstValue::F64(v) => *v == 0.0,
            ConstValue::Bool(false) => true,
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn field_value(
        bits: &[BitSource],
        low: i32,
        field_type: &TypeConstraint,
        atoms: &mut Atoms,
        evidence: &EvidenceSet,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        depth: i32,
        float_bit_locals: Option<&HashSet<i32>>,
        used_float_locals: Option<&std::cell::RefCell<HashSet<i32>>>,
        word_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        struct_bits: Option<&dyn Fn(&TypeConstraint) -> i32>,
        hfa_first: Option<&dyn Fn(&Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>>,
    ) -> Option<Arc<SemanticExpression>> {
        let normalized_type = Self::normalize_primitive_field_type(field_type);
        let field_byte_width = Self::scalar_field_bytes(&normalized_type, lookup, context)?;
        let width = field_byte_width * 8;
        let first = bits[low as usize];
        let consecutive = |bits: &[BitSource], first: BitSource, width: i32| -> bool {
            (1..width).all(|bit| {
                let current = bits[(low + bit) as usize];
                current.kind == BitSource::FROM_ATOM
                    && current.atom == first.atom
                    && current.index == first.index + bit
            })
        };
        if first.kind != BitSource::FROM_ATOM {
            let mut constant: u64 = 0;
            let mut all_constant = true;
            for bit in 0..width {
                match bits[(low + bit) as usize].kind {
                    BitSource::ONE => constant |= 1u64 << bit,
                    BitSource::ZERO => {}
                    _ => {
                        all_constant = false;
                        break;
                    }
                }
            }
            if !all_constant {
                return Self::compose_field_bytes(
                    bits,
                    low,
                    width,
                    &normalized_type,
                    atoms,
                    evidence,
                );
            }
            let value = match &normalized_type {
                TypeConstraint::Float { width: 32, .. } => {
                    ConstValue::F32(f32::from_bits(constant as u32))
                }
                TypeConstraint::Float { width: 64, .. } => {
                    ConstValue::F64(f64::from_bits(constant))
                }
                TypeConstraint::Integer { width: 1, .. } => ConstValue::Bool(constant != 0),
                _ => ConstValue::I64(constant as i64),
            };
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value,
                    written_to_register: false,
                },
                ty: normalized_type,
                evidence: evidence.clone(),
            }));
        }

        // 位来自一颗结构体原子：按它自己的布局认回同一位置上的同型字段。
        if let Some(lookup) = lookup
            && let Some(atom_expr) = atoms.get(first.atom as usize).cloned()
            && let TypeConstraint::ManagedValue { ty: structure, .. } = &atom_expr.ty
            && (Self::is_word_struct(structure, lookup, context)
                || Self::is_head_word_struct(structure, lookup, context))
        {
            return (consecutive(bits, first, width) && first.index % 8 == 0)
                .then(|| {
                    Self::atom_field(
                        &atom_expr,
                        (first.index / 8) as i64,
                        field_type,
                        Some(lookup),
                        context,
                        evidence,
                    )
                })
                .flatten();
        }

        // 这一段是另一颗两寄存器值 V 的一个寄存器字里连着的字节。
        if first.index % 8 == 0
            && RegisterLanes::try_load_lane(
                &atoms.defined(&atoms.get(first.atom as usize)?.clone()),
            )
            .is_some()
            && consecutive(bits, first, width)
        {
            let defined_atom = atoms.defined(&atoms.get(first.atom as usize)?.clone());
            if let Some(carried) = Self::lane_word_field(
                &defined_atom,
                (first.index / 8) as i64,
                field_type,
                lookup,
                context,
                evidence,
            ) {
                return Some(carried);
            }
        }

        // bool 字段（1 字节）：第 0 位来自一颗值，其余 7 位是 0。
        if matches!(&normalized_type, TypeConstraint::Integer { width: 1, .. }) {
            for bit in 1..width {
                if bits[(low + bit) as usize].kind != BitSource::ZERO {
                    return None;
                }
            }
            let flag = atoms.get(first.atom as usize)?.clone();
            if first.index == 0 && matches!(&flag.ty, TypeConstraint::Integer { width: 1, .. }) {
                return Some(flag);
            }
            let shifted = if first.index > 0 {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(">>u"),
                        left: flag.clone(),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(first.index as i64),
                                written_to_register: false,
                            },
                            ty: TypeConstraint::Integer {
                                width: 32,
                                signedness: Signedness::Signed,
                                evidence: evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            evidence: evidence.clone(),
                        }),
                    },
                    ty: flag.ty.clone(),
                    evidence: evidence.clone(),
                })
            } else {
                flag.clone()
            };
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("!="),
                    left: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from("&"),
                            left: shifted,
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(1),
                                    written_to_register: false,
                                },
                                ty: flag.ty.clone(),
                                evidence: evidence.clone(),
                            }),
                        },
                        ty: flag.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(0),
                            written_to_register: false,
                        },
                        ty: flag.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                },
                ty: normalized_type.clone(),
                evidence: evidence.clone(),
            }));
        }

        if !consecutive(bits, first, width) {
            return Self::compose_field_bytes(bits, low, width, &normalized_type, atoms, evidence);
        }

        let mut source = atoms.get(first.atom as usize)?.clone();
        // 取的是一个字的一部分，而这个字是在两个字里选出来的：两臂各取这一段再选。
        if (first.index > 0 || width < Self::value_bits(&source.ty, word_bits, struct_bits).abs())
            && let Some(chosen) = Self::part_of_choice(
                &source,
                first.index,
                &normalized_type,
                atoms,
                evidence,
                lookup,
                context,
                depth,
                word_bits,
                struct_bits,
                hfa_first,
            )
        {
            return Some(chosen);
        }

        // 浮点的位只能整颗原样落进同宽的浮点字段，或全部赋值都是正规浮点位型常量的局部。
        if matches!(&source.ty, TypeConstraint::Float { .. })
            || matches!(&normalized_type, TypeConstraint::Float { .. })
        {
            if first.index == 0
                && matches!(&source.ty, TypeConstraint::Float { width: sw, .. } if matches!(&normalized_type, TypeConstraint::Float { width: fw, .. } if sw == fw))
            {
                return Some(source);
            }
            if first.index == 0
                && matches!(&normalized_type, TypeConstraint::Float { width: 32, .. })
                && matches!(&source.kind, SemanticExpressionKind::Local { id: _, .. })
                && float_bit_locals.is_some_and(|locals| {
                    if let SemanticExpressionKind::Local { id, .. } = &source.kind {
                        locals.contains(id)
                    } else {
                        false
                    }
                })
            {
                if let (Some(used), SemanticExpressionKind::Local { id, .. }) =
                    (used_float_locals, &source.kind)
                {
                    used.borrow_mut().insert(*id);
                }
                return Some(Arc::new(SemanticExpression {
                    kind: source.kind.clone(),
                    ty: normalized_type.clone(),
                    evidence: source.evidence.clone(),
                }));
            }
            return None;
        }

        if first.index > 0 {
            source = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(">>u"),
                    left: source.clone(),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(first.index as i64),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: evidence.clone(),
                    }),
                },
                ty: source.ty.clone(),
                evidence: evidence.clone(),
            });
        }

        if first.index == 0
            && (TypeConstraintShape::same(Some(&source.ty), Some(field_type))
                || TypeConstraintShape::same(Some(&source.ty), Some(&normalized_type)))
        {
            return Some(source);
        }

        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: source,
            },
            ty: normalized_type,
            evidence: evidence.clone(),
        }))
    }

    fn compose_field_bytes(
        bits: &[BitSource],
        low: i32,
        width: i32,
        field_type: &TypeConstraint,
        atoms: &Atoms,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(
            field_type,
            TypeConstraint::Integer {
                width: 16 | 32 | 64,
                ..
            }
        ) || low % 8 != 0
            || width % 8 != 0
        {
            return None;
        }
        let total_bytes = width / 8;
        let arithmetic_bits = 32.max(width);
        let arithmetic_type = TypeConstraint::Integer {
            width: arithmetic_bits,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let shift_count_type = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let mut terms: Vec<SemanticExpression> = Vec::new();
        let mut pos = 0;
        while pos < total_bytes {
            let bit_start = low + pos * 8;
            let head = bits[bit_start as usize];
            if matches!(head.kind, BitSource::ZERO | BitSource::ONE) {
                let mut const_val: u64 = 0;
                let mut end = pos;
                while end < total_bytes {
                    let mut all_const = true;
                    let mut byte_val: u64 = 0;
                    for b in 0..8 {
                        let cur = bits[(low + end * 8 + b) as usize];
                        if cur.kind == BitSource::ONE {
                            byte_val |= 1u64 << b;
                        } else if cur.kind != BitSource::ZERO {
                            all_const = false;
                            break;
                        }
                    }
                    if !all_const {
                        break;
                    }
                    const_val |= byte_val << ((end - pos) * 8);
                    end += 1;
                }
                if end == pos {
                    return None;
                }
                if const_val != 0 {
                    terms.push(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64((const_val << (pos * 8)) as i64),
                            written_to_register: false,
                        },
                        ty: arithmetic_type.clone(),
                        evidence: evidence.clone(),
                    });
                }
                pos = end;
                continue;
            }
            if head.kind != BitSource::FROM_ATOM || head.index % 8 != 0 {
                return None;
            }
            let atom_expr = atoms.get(head.atom as usize)?;
            if matches!(
                &atom_expr.ty,
                TypeConstraint::Float { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::ManagedValue { .. }
            ) {
                return None;
            }
            let mut run_bytes = 0;
            while pos + run_bytes < total_bytes {
                let mut ok = true;
                for b in 0..8 {
                    let cur = bits[(low + (pos + run_bytes) * 8 + b) as usize];
                    if cur.kind != BitSource::FROM_ATOM
                        || cur.atom != head.atom
                        || cur.index != head.index + run_bytes * 8 + b
                    {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
                run_bytes += 1;
            }
            if !matches!(run_bytes, 1 | 2 | 4) {
                return None;
            }
            let mut piece = (**atom_expr).clone();
            if head.index > 0 {
                piece = SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(">>u"),
                        left: Arc::new(piece.clone()),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(head.index as i64),
                                written_to_register: false,
                            },
                            ty: shift_count_type.clone(),
                            evidence: evidence.clone(),
                        }),
                    },
                    ty: if matches!(&piece.ty, TypeConstraint::Integer { .. }) {
                        piece.ty.clone()
                    } else {
                        arithmetic_type.clone()
                    },
                    evidence: evidence.clone(),
                };
            }
            let piece_type = TypeConstraint::Integer {
                width: run_bytes * 8,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            };
            if !matches!(&piece.ty, TypeConstraint::Integer { width: pw, signedness: Signedness::Unsigned, .. } if *pw == run_bytes * 8)
            {
                piece = SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("int_convert"),
                        operand: Arc::new(piece),
                    },
                    ty: piece_type,
                    evidence: evidence.clone(),
                };
            }
            let shift = pos * 8;
            if shift == 0 {
                if arithmetic_bits > run_bytes * 8 {
                    piece = SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("zero_extend"),
                            operand: Arc::new(piece),
                        },
                        ty: arithmetic_type.clone(),
                        evidence: evidence.clone(),
                    };
                }
                terms.push(piece);
            } else {
                let left = if arithmetic_bits == 64 && run_bytes == 4 && shift < 32 {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("zero_extend"),
                            operand: Arc::new(piece),
                        },
                        ty: arithmetic_type.clone(),
                        evidence: evidence.clone(),
                    })
                } else {
                    Arc::new(piece)
                };
                terms.push(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("<<"),
                        left,
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(shift as i64),
                                written_to_register: false,
                            },
                            ty: shift_count_type.clone(),
                            evidence: evidence.clone(),
                        }),
                    },
                    ty: arithmetic_type.clone(),
                    evidence: evidence.clone(),
                });
            }
            pos += run_bytes;
        }
        if terms.len() < 2 {
            return None;
        }
        let mut combined = terms[0].clone();
        for term in terms.iter().skip(1) {
            combined = SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("|"),
                    left: Arc::new(combined),
                    right: Arc::new(term.clone()),
                },
                ty: arithmetic_type.clone(),
                evidence: evidence.clone(),
            };
        }
        Some(Arc::new(
            if TypeConstraintShape::same(Some(&combined.ty), Some(field_type)) {
                combined
            } else {
                SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: Arc::new(combined),
                    },
                    ty: field_type.clone(),
                    evidence: evidence.clone(),
                }
            },
        ))
    }

    fn is_opaque_struct_mask_or_arithmetic(atom: &Arc<SemanticExpression>) -> bool {
        match &atom.kind {
            SemanticExpressionKind::Unary { operand, .. } => {
                matches!(&operand.ty, TypeConstraint::ManagedValue { .. })
                    || Self::is_opaque_struct_mask_or_arithmetic(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() != "|" => {
                matches!(&left.ty, TypeConstraint::ManagedValue { .. })
                    || matches!(&right.ty, TypeConstraint::ManagedValue { .. })
                    || Self::is_opaque_struct_mask_or_arithmetic(left)
                    || Self::is_opaque_struct_mask_or_arithmetic(right)
            }
            _ => false,
        }
    }

    fn field_size_of(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        if let TypeConstraint::ManagedValue { ty: nested, .. } = ty
            && !super::semantic_resolvers::is_primitive_value_type(nested)
        {
            lookup.unboxed_instance_size(nested, Some(context))
        } else {
            Self::field_bytes_of(ty)
        }
    }

    fn normalize_primitive_field_type(ty: &TypeConstraint) -> TypeConstraint {
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty {
            if key.namespace.as_ref() == "System" {
                let int_ty = |width: i32, signedness: Signedness| TypeConstraint::Integer {
                    width,
                    signedness,
                    evidence: ty.evidence().clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                return match key.name.as_ref() {
                    "Boolean" => int_ty(1, Signedness::Unsigned),
                    "Byte" => int_ty(8, Signedness::Unsigned),
                    "SByte" => int_ty(8, Signedness::Signed),
                    "Int16" => int_ty(16, Signedness::Signed),
                    "UInt16" | "Char" => int_ty(16, Signedness::Unsigned),
                    "Int32" => int_ty(32, Signedness::Signed),
                    "UInt32" => int_ty(32, Signedness::Unsigned),
                    "Int64" => int_ty(64, Signedness::Signed),
                    "UInt64" => int_ty(64, Signedness::Unsigned),
                    "Single" => TypeConstraint::Float {
                        width: 32,
                        evidence: ty.evidence().clone(),
                    },
                    "Double" => TypeConstraint::Float {
                        width: 64,
                        evidence: ty.evidence().clone(),
                    },
                    _ => ty.clone(),
                };
            }
        }
        ty.clone()
    }

    fn scalar_field_bytes(
        ty: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<i32> {
        let normalized = Self::normalize_primitive_field_type(ty);
        match &normalized {
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                Some(width / 8)
            }
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => Self::field_bytes_of(underlying),
            TypeConstraint::ManagedValue { ty: key, .. } => {
                let lookup = lookup?;
                let enum_bytes = lookup.unboxed_instance_size(key, Some(context))?;
                if !matches!(enum_bytes, 1 | 2 | 4 | 8) {
                    return None;
                }
                let layout = lookup.value_type_instance_fields(key, Some(context))?;
                super::value_image_decoding::ValueImageDecoding::is_enum_layout(&layout)
                    .then_some(enum_bytes)
            }
            _ => None,
        }
    }

    fn field_bytes_of(ty: &TypeConstraint) -> Option<i32> {
        let normalized = Self::normalize_primitive_field_type(ty);
        match &normalized {
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                Some(width / 8)
            }
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => Self::field_bytes_of(underlying),
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => Some(8),
            _ => None,
        }
    }

    fn word_bits_for(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i32 {
        match ty {
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::Unknown { .. } => BITS,
            TypeConstraint::ManagedValue { ty: key, .. }
                if Self::is_head_word_struct(key, lookup, context) =>
            {
                BITS
            }
            _ => Self::small_value_bits(ty, lookup, context),
        }
    }

    fn tail_of(
        lane: &Arc<SemanticExpression>,
        copied: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<LaneTail> {
        let defined_lane = if let SemanticExpressionKind::Local { id, .. } = &lane.kind {
            copied.get(id).cloned().unwrap_or_else(|| lane.clone())
        } else {
            lane.clone()
        };
        let read = Self::as_field_read(&defined_lane, copied);
        if let Some((aggregate, word)) = super::register_lanes::RegisterLanes::try_load_lane(&read)
            && let TypeConstraint::ManagedValue { ty: held, .. } = &aggregate.ty
            && Self::is_register_pair_type(held, lookup, context)
        {
            let owner = held.clone();
            return Some(LaneTail {
                receiver: aggregate,
                owner,
                start: word as i64 * LANE_BYTES as i64,
            });
        }
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } = &read.kind
        else {
            return None;
        };
        let width = Self::field_bytes_of(&read.ty)
            .or_else(|| Self::scalar_field_bytes(&read.ty, Some(lookup), context))?;
        if width >= LANE_BYTES {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
            return None;
        };
        let binding = lookup
            .value_type_instance_fields(owner, Some(context))?
            .iter()
            .find(|field| field.key.name == key.name)
            .cloned()?;
        Some(LaneTail {
            receiver: receiver.clone(),
            owner: owner.clone(),
            start: binding.offset as i64,
        })
    }

    fn whole_as_low_lane(
        low: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<LaneTail> {
        let TypeConstraint::ManagedValue { ty: whole, .. } = &low.ty else {
            return None;
        };
        if super::semantic_resolvers::is_primitive_value_type(whole) {
            return None;
        }
        if lookup.is_value_type(whole, Some(context)) != Some(true) {
            return None;
        }
        let size = lookup.unboxed_instance_size(whole, Some(context))?;
        if size < LANE_BYTES {
            return None;
        }
        if lookup.classify(&low.ty).is_homogeneous_floating_aggregate() {
            return None;
        }
        Some(LaneTail {
            receiver: low.clone(),
            owner: whole.clone(),
            start: 0,
        })
    }

    fn mark_opaque_above_read(
        lane: &Arc<SemanticExpression>,
        bits: &mut [BitSource],
        atoms: &Atoms,
        definitions: &Definitions,
    ) {
        let read = if let SemanticExpressionKind::Local { id, .. } = &lane.kind {
            definitions.get(id).cloned().unwrap_or_else(|| lane.clone())
        } else {
            lane.clone()
        };
        if !matches!(
            &read.kind,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return;
        }
        let Some(atom) = atoms.find_index(lane) else {
            return;
        };
        let known = if matches!(
            &atoms.get(atom).expect("checked above").ty,
            TypeConstraint::Integer { width: 1, .. }
        ) {
            8
        } else {
            0
        };
        let mut reached: Option<i32> = None;
        for bit in 0..BITS {
            let current = bits[bit as usize];
            if reached.is_none()
                && current.kind == BitSource::FROM_ATOM
                && current.atom == atom as i32
            {
                reached = Some(bit);
            }
            if let Some(reached) = reached
                && bit >= reached + known
                && current.kind == BitSource::ZERO
            {
                bits[bit as usize] = BitSource::opaque();
            }
        }
    }

    fn tail_leaf(
        tail: &LaneTail,
        within: i64,
        field_type: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let mut owner = tail.owner.clone();
        let mut offset = tail.start + within;
        let mut current = tail.receiver.clone();
        for _depth in 0..4 {
            let fields = lookup.value_type_instance_fields(&owner, Some(context))?;
            if let Some(exact) = fields.iter().find(|field| {
                field.offset as i64 == offset
                    && TypeConstraintShape::same(Some(&field.ty), Some(field_type))
            }) {
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: exact.key.clone(),
                        receiver: Some(current),
                        is_static: false,
                    },
                    ty: exact.ty.clone(),
                    evidence: evidence.clone(),
                }));
            }
            let enclosing = fields
                .iter()
                .find(|field| {
                    matches!(&field.ty, TypeConstraint::ManagedValue { ty: nested, .. }
                        if lookup
                            .unboxed_instance_size(nested, Some(context))
                            .is_some_and(|size| offset >= field.offset as i64 && offset < field.offset as i64 + size as i64))
                })?;
            let TypeConstraint::ManagedValue { ty: inner, .. } = &enclosing.ty else {
                return None;
            };
            current = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: enclosing.key.clone(),
                    receiver: Some(current),
                    is_static: false,
                },
                ty: enclosing.ty.clone(),
                evidence: evidence.clone(),
            });
            offset -= enclosing.offset as i64;
            owner = inner.clone();
        }
        None
    }

    fn try_covariant_multi_branch_pair(
        low: &Arc<SemanticExpression>,
        high: &Arc<SemanticExpression>,
        type_key: &TypeKey,
        multi_defs: &HashMap<i32, HashMap<i32, Vec<Arc<SemanticExpression>>>>,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Local { id: low_id, .. } = &low.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id: high_id, .. } = &high.kind else {
            return None;
        };
        let low_typed_or_unknown = matches!(&low.ty, TypeConstraint::Unknown { .. })
            || matches!(&low.ty, TypeConstraint::ManagedValue { ty, .. } if TypeKey::same_definition(ty, type_key));
        if !low_typed_or_unknown {
            return None;
        }
        let low_by_block = multi_defs.get(low_id)?;
        let high_by_block = multi_defs.get(high_id)?;
        if low_by_block.len() < 2 || low_by_block.len() != high_by_block.len() {
            return None;
        }
        let mut saw_typed_arm = false;
        for (block_id, low_list) in low_by_block {
            if low_list.len() != 1 {
                return None;
            }
            let high_list = high_by_block.get(block_id)?;
            if high_list.len() != 1 {
                return None;
            }
            let (low_arm, high_arm) = (&low_list[0], &high_list[0]);
            if Self::is_zero_or_default(low_arm) && Self::is_zero_or_default(high_arm) {
                continue;
            }
            let arm_whole = Self::whole_of_lane_pair_with_definitions(
                low_arm,
                high_arm,
                type_key,
                lookup,
                context,
                definitions,
            )?;
            let low_defined = match &low_arm.kind {
                SemanticExpressionKind::Local { id, .. } => definitions.get(id),
                _ => None,
            };
            let whole_defined = match &arm_whole.kind {
                SemanticExpressionKind::Local { id, .. } => definitions.get(id),
                _ => None,
            };
            let equal_low = SemanticDefinitions::structurally_equal(&arm_whole, low_arm)
                || low_defined.is_some_and(|defined| {
                    SemanticDefinitions::structurally_equal(&arm_whole, defined)
                })
                || whole_defined.is_some_and(|defined| {
                    SemanticDefinitions::structurally_equal(defined, low_arm)
                });
            if !equal_low {
                return None;
            }
            let arm_resolved: Arc<SemanticExpression> =
                if let SemanticExpressionKind::Local { id, .. } = &low_arm.kind {
                    definitions
                        .get(id)
                        .cloned()
                        .unwrap_or_else(|| low_arm.clone())
                } else {
                    low_arm.clone()
                };
            let typed_arm = matches!(&low_arm.ty, TypeConstraint::ManagedValue { ty, .. } if TypeKey::same_definition(ty, type_key))
                || matches!(&arm_resolved.ty, TypeConstraint::ManagedValue { ty, .. } if TypeKey::same_definition(ty, type_key));
            if typed_arm {
                saw_typed_arm = true;
            } else if matches!(&low.ty, TypeConstraint::Unknown { .. }) {
                return None;
            }
        }
        if matches!(&low.ty, TypeConstraint::Unknown { .. }) {
            return saw_typed_arm.then(|| {
                Arc::new(SemanticExpression {
                    kind: low.kind.clone(),
                    ty: TypeConstraint::ManagedValue {
                        ty: type_key.clone(),
                        evidence: low.evidence.clone(),
                    },
                    evidence: low.evidence.clone(),
                })
            });
        }
        Some(low.clone())
    }

    fn meaningful_high_lane(
        high_bits: &[BitSource],
        atoms: &Atoms,
        type_key: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let size = lookup.unboxed_instance_size(type_key, Some(context))?;
        let meaningful = (size - LANE_BYTES) * 8;
        if !(0 < meaningful && meaningful < BITS) {
            return None;
        }
        let head = high_bits[0];
        if head.kind != BitSource::FROM_ATOM {
            return None;
        }
        (0..meaningful)
            .all(|bit| {
                let source = high_bits[bit as usize];
                source.kind == BitSource::FROM_ATOM
                    && source.atom == head.atom
                    && source.index == bit
            })
            .then(|| atoms.get(head.atom as usize).cloned())
            .flatten()
    }

    #[allow(clippy::too_many_arguments)]
    fn try_construct_pair(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        copied: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        constructors: Option<&dyn super::semantic_resolvers::IConstructorSignatureLookup>,
        context: &TypeKey,
        multi_defs: Option<&HashMap<i32, HashMap<i32, Vec<Arc<SemanticExpression>>>>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != INSERT || arguments.len() != 3 {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: type_key, .. } = &expression.ty else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: inner_name,
            arguments: inner_args,
            ..
        } = &arguments[0].kind
        else {
            return None;
        };
        if inner_name.as_ref() != INSERT || inner_args.len() != 3 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: seed_name,
            arguments: seed_args,
            ..
        } = &inner_args[0].kind
        else {
            return None;
        };
        if seed_name.as_ref() != "Default" || !seed_args.is_empty() {
            return None;
        }
        if SemanticConstants::try_int64(&inner_args[1]) != Some(0)
            || SemanticConstants::try_int64(&arguments[1]) != Some(1)
        {
            return None;
        }
        // NOTE(port): SemanticLoweringSession.IsSpanLike 未落地，用 by_ref_like 近似（同 JoinedRegisterLaneFolding）。
        if lookup.is_by_ref_like(type_key) == Some(true) {
            return None;
        }
        if lookup.is_value_type(type_key, Some(context)) != Some(true) {
            return None;
        }
        let size = lookup.unboxed_instance_size(type_key, Some(context))?;
        if size <= LANE_BYTES || size > 2 * LANE_BYTES {
            return None;
        }

        let low = Arc::new(inner_args[2].clone());
        let high = Arc::new(arguments[2].clone());
        if let Some(whole) = Self::whole_of_lanes(&low, &high, type_key, copied, lookup, context, 0)
        {
            return Some(whole);
        }
        if let Some(multi_defs) = multi_defs
            && let Some(covariant) = Self::try_covariant_multi_branch_pair(
                &low,
                &high,
                type_key,
                multi_defs,
                definitions,
                lookup,
                context,
            )
        {
            return Some(covariant);
        }

        // 低格是一整颗两寄存器值时那一格里只有 V 的头 8 字节。
        let low = Self::head_word_of(&low, lookup, context).unwrap_or_else(|| low.clone());
        let typed = |lane: &Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            // 一格是还没定型的局部：按定义的类型算位宽、对字段。
            if matches!(&lane.ty, TypeConstraint::Unknown { .. })
                && let SemanticExpressionKind::Local { id, .. } = &lane.kind
                && let Some(defined) = definitions.get(id)
                && !matches!(&defined.ty, TypeConstraint::Unknown { .. })
            {
                return Arc::new(SemanticExpression {
                    kind: lane.kind.clone(),
                    ty: defined.ty.clone(),
                    evidence: lane.evidence.clone(),
                });
            }
            lane.clone()
        };
        let low = typed(&low);
        let high = typed(&high);

        let word_bits_fn = |ty: &TypeConstraint| Self::word_bits_for(ty, lookup, context);
        let struct_bits_fn = |ty: &TypeConstraint| Self::small_value_bits(ty, lookup, context);
        let hfa_first_fn =
            |expr: &Arc<SemanticExpression>| Self::hfa_head_float_field(expr, lookup, context);
        let mut atoms = Atoms {
            definitions: copied.clone(),
            exprs: Vec::new(),
        };
        let tails = [
            Self::tail_of(&low, copied, lookup, context)
                .or_else(|| Self::whole_as_low_lane(&low, lookup, context)),
            Self::tail_of(&high, copied, lookup, context),
        ];
        let mut low_bits = if tails[0].is_none() {
            Self::decompose(
                &low,
                copied,
                &mut atoms,
                0,
                Some(&word_bits_fn),
                Some(&struct_bits_fn),
                Some(&hfa_first_fn),
            )?
        } else {
            vec![BitSource::constant(false); BITS as usize]
        };
        let mut high_bits = if tails[1].is_none() {
            Self::decompose(
                &high,
                copied,
                &mut atoms,
                0,
                Some(&word_bits_fn),
                Some(&struct_bits_fn),
                Some(&hfa_first_fn),
            )?
        } else {
            vec![BitSource::constant(false); BITS as usize]
        };

        // 不足 16 字节时高格按算数的那几位认（MeaningfulHighLane）。
        if tails[1].is_none()
            && let Some(carried) =
                Self::meaningful_high_lane(&high_bits, &atoms, type_key, lookup, context)
            && let Some(truncated) =
                Self::whole_of_lanes(&low, &carried, type_key, copied, lookup, context, 0)
        {
            return Some(truncated);
        }

        Self::mark_opaque_above_read(&low, &mut low_bits, &atoms, definitions);
        Self::mark_opaque_above_read(&high, &mut high_bits, &atoms, definitions);

        let lanes = LaneBits {
            bits: vec![low_bits, high_bits],
            tails: vec![tails[0].clone(), tails[1].clone()],
        };
        Self::assemble(
            type_key,
            0,
            &lanes,
            &mut atoms,
            copied,
            lookup,
            constructors,
            context,
            &expression.evidence,
            0,
            Some(&word_bits_fn),
            Some(&struct_bits_fn),
            Some(&hfa_first_fn),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_construct_with_same_block_sink(
        type_key: &TypeKey,
        value: &Arc<SemanticExpression>,
        expandable_defs: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        constructors: Option<&dyn super::semantic_resolvers::IConstructorSignatureLookup>,
        context: &TypeKey,
        evidence: &EvidenceSet,
        assignment: bool,
        float_bit_locals: Option<&HashSet<i32>>,
        retyped_float_locals: Option<&std::cell::RefCell<HashSet<i32>>>,
        all_definitions: &Definitions,
        block_statements: &[SemanticStatement],
        consumer_index: i32,
        local_read_counts: &HashMap<i32, i32>,
        dead_statements: &std::cell::RefCell<HashSet<usize>>,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(direct) = Self::try_construct(
            type_key,
            value,
            expandable_defs,
            lookup,
            constructors,
            context,
            evidence,
            assignment,
            float_bit_locals,
            retyped_float_locals,
            0,
            Some(all_definitions),
        ) {
            return Some(direct);
        }
        let SemanticExpressionKind::Local { id: local_id, .. } = &value.kind else {
            return None;
        };
        if expandable_defs.contains_key(local_id)
            || local_read_counts.get(local_id).copied().unwrap_or(0) != 1
        {
            return None;
        }
        let mut def_index: Option<usize> = None;
        let mut def_value: Option<Arc<SemanticExpression>> = None;
        let mut i = consumer_index - 1;
        while i >= 0 {
            if dead_statements.borrow().contains(&(i as usize)) {
                i -= 1;
                continue;
            }
            if let SemanticStatementKind::Assign { target, value: rhs } =
                &block_statements[i as usize].kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == *local_id)
            {
                def_index = Some(i as usize);
                def_value = Some(rhs.clone());
                break;
            }
            if !Self::is_pure_local_only_statement(&block_statements[i as usize]) {
                return None;
            }
            i -= 1;
        }
        let (def_index, def_value) = (def_index?, def_value?);
        if !Self::is_bit_packing(&def_value) {
            return None;
        }
        let impure_in_def = Self::count_impure_expressions(&def_value);
        if impure_in_def == 0 {
            return None;
        }
        let mut extended: Definitions = expandable_defs.clone();
        extended.insert(*local_id, def_value.clone());
        let sunk = Self::try_construct(
            type_key,
            value,
            &extended,
            lookup,
            constructors,
            context,
            evidence,
            assignment,
            float_bit_locals,
            retyped_float_locals,
            0,
            Some(all_definitions),
        )?;
        if Self::count_impure_expressions(&sunk) > impure_in_def + 1 {
            return None;
        }
        dead_statements.borrow_mut().insert(def_index);
        Some(sunk)
    }

    #[allow(clippy::too_many_arguments)]
    fn construct_arguments(
        passed: &[SemanticExpression],
        parameter_types: &[TypeConstraint],
        definitions: &Definitions,
        copied: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        constructors: Option<&dyn super::semantic_resolvers::IConstructorSignatureLookup>,
        context: &TypeKey,
        folded: &Cell<i32>,
        multi_defs: Option<&HashMap<i32, HashMap<i32, Vec<Arc<SemanticExpression>>>>>,
        block_statements: Option<&[SemanticStatement]>,
        consumer_index: i32,
        local_read_counts: Option<&HashMap<i32, i32>>,
        dead_statements: Option<&std::cell::RefCell<HashSet<usize>>>,
    ) -> Option<Arc<[SemanticExpression]>> {
        let mut arguments: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in passed.iter().enumerate() {
            let argument_arc = Arc::new(argument.clone());
            // 两格的 lane 链形参类型后定型：按形参类型认成对。
            if let TypeConstraint::ManagedValue {
                ty: _pair_parameter,
                ..
            } = &parameter_types[index]
                && !matches!(&argument.ty, TypeConstraint::ManagedValue { .. })
                && let Some(typed_pair) = Self::pair_of(&argument_arc, &parameter_types[index])
                && let Some(pair) = Self::try_construct_pair(
                    &typed_pair,
                    definitions,
                    copied,
                    lookup,
                    constructors,
                    context,
                    multi_defs,
                )
            {
                arguments.get_or_insert_with(|| passed.to_vec())[index] = (*pair).clone();
                folded.set(folded.get() + 1);
                continue;
            }
            let TypeConstraint::ManagedValue { ty: parameter, .. } = &parameter_types[index] else {
                continue;
            };
            if !Self::is_constructible_candidate(&argument_arc)
                || lookup.is_value_type(parameter, Some(context)) != Some(true)
            {
                continue;
            }
            let constructed =
                if let (Some(block_statements), Some(local_read_counts), Some(dead_statements)) =
                    (block_statements, local_read_counts, dead_statements)
                    && consumer_index >= 0
                {
                    Self::try_construct_with_same_block_sink(
                        parameter,
                        &argument_arc,
                        copied,
                        lookup,
                        constructors,
                        context,
                        &argument.evidence,
                        false,
                        None,
                        None,
                        definitions,
                        block_statements,
                        consumer_index,
                        local_read_counts,
                        dead_statements,
                    )
                } else {
                    Self::try_construct(
                        parameter,
                        &argument_arc,
                        copied,
                        lookup,
                        constructors,
                        context,
                        &argument.evidence,
                        false,
                        None,
                        None,
                        0,
                        Some(definitions),
                    )
                };
            let Some(constructed) = constructed else {
                continue;
            };
            arguments.get_or_insert_with(|| passed.to_vec())[index] = (*constructed).clone();
            folded.set(folded.get() + 1);
        }
        arguments.map(Arc::from)
    }

    fn pair_of(
        chain: &Arc<SemanticExpression>,
        ty: &TypeConstraint,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &chain.kind
        else {
            return None;
        };
        if name.as_ref() != INSERT || arguments.len() != 3 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: inner_name,
            arguments: inner_args,
            ..
        } = &arguments[0].kind
        else {
            return None;
        };
        if inner_name.as_ref() != INSERT || inner_args.len() != 3 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: seed_name,
            arguments: seed_args,
            ..
        } = &inner_args[0].kind
        else {
            return None;
        };
        if seed_name.as_ref() != "Default" || !seed_args.is_empty() {
            return None;
        }
        let typed = |expr: &Arc<SemanticExpression>| -> SemanticExpression {
            SemanticExpression {
                kind: expr.kind.clone(),
                ty: ty.clone(),
                evidence: expr.evidence.clone(),
            }
        };
        let inner_typed = SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(INSERT),
                arguments: Arc::from(vec![
                    typed(&Arc::new(inner_args[0].clone())),
                    inner_args[1].clone(),
                    inner_args[2].clone(),
                ]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: ty.clone(),
            evidence: chain.evidence.clone(),
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(INSERT),
                arguments: Arc::from(vec![
                    inner_typed,
                    arguments[1].clone(),
                    arguments[2].clone(),
                ]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: ty.clone(),
            evidence: chain.evidence.clone(),
        }))
    }

    fn collect_multi_block_defs(
        method: &SemanticMethod,
    ) -> HashMap<i32, HashMap<i32, Vec<Arc<SemanticExpression>>>> {
        let mut result: HashMap<i32, HashMap<i32, Vec<Arc<SemanticExpression>>>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    result
                        .entry(*id)
                        .or_default()
                        .entry(block.id)
                        .or_default()
                        .push(value.clone());
                }
            }
        }
        result
    }

    fn collect_float_bit_pattern_locals(method: &SemanticMethod) -> HashSet<i32> {
        fn scan(
            expr: &Arc<SemanticExpression>,
            in_bit_pack: bool,
            non_bit_uses: &mut HashSet<i32>,
        ) {
            match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if !in_bit_pack {
                        non_bit_uses.insert(*id);
                    }
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "<<" | "|" | "&" | "+") => {
                    scan(left, true, non_bit_uses);
                    scan(right, true, non_bit_uses);
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "cast" | "zero_extend" | "sign_extend" | "int_convert" | "uint_convert"
                    ) =>
                {
                    scan(operand, in_bit_pack, non_bit_uses);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "arm64.bfi" | "arm64.bfxil" | "arm64.ubfiz" | "arm64.sbfiz"
                ) =>
                {
                    for argument in arguments.iter() {
                        scan(&Arc::new(argument.clone()), true, non_bit_uses);
                    }
                }
                _ => {
                    for child in SemanticExpressionWalk::children(expr) {
                        scan(&child, false, non_bit_uses);
                    }
                }
            }
        }

        let mut defs: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        let mut non_bit_uses: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                defs.entry(*id).or_default().push(value.clone());
                scan(value, false, &mut non_bit_uses);
                continue;
            }
            for root in SemanticExpressionWalk::roots(statement) {
                scan(&root, false, &mut non_bit_uses);
            }
        }

        let mut candidates: HashSet<i32> = HashSet::new();
        for (id, values) in &defs {
            if non_bit_uses.contains(id) || values.is_empty() {
                continue;
            }
            let mut has_normal_float = false;
            let mut all_valid = true;
            for value in values {
                let SemanticExpressionKind::Constant {
                    value: const_value, ..
                } = &value.kind
                else {
                    all_valid = false;
                    break;
                };
                if matches!(
                    const_value,
                    ConstValue::F32(_)
                        | ConstValue::F64(_)
                        | ConstValue::Bool(_)
                        | ConstValue::Char(_)
                        | ConstValue::Null
                ) {
                    all_valid = false;
                    break;
                }
                let Some(raw) = SemanticConstants::try_int64_value(const_value) else {
                    all_valid = false;
                    break;
                };
                let bits = raw as u32;
                if bits == 0 {
                    continue;
                }
                let exponent = (bits >> 23) & 0xFF;
                if !(1..=254).contains(&exponent) || !f32::from_bits(bits).is_finite() {
                    all_valid = false;
                    break;
                }
                has_normal_float = true;
            }
            if all_valid && has_normal_float {
                candidates.insert(*id);
            }
        }
        candidates
    }

    fn rewrite_float_bit_pattern_locals(
        method: &SemanticMethod,
        float_locals: &HashSet<i32>,
    ) -> SemanticMethod {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && float_locals.contains(id)
                    && matches!(&value.kind, SemanticExpressionKind::Constant { .. })
                    && let Some(raw) = SemanticConstants::try_int64(value)
                {
                    let float_type = TypeConstraint::Float {
                        width: 32,
                        evidence: value.evidence.clone(),
                    };
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(SemanticExpression {
                                kind: target.kind.clone(),
                                ty: float_type.clone(),
                                evidence: target.evidence.clone(),
                            }),
                            value: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::F32(f32::from_bits(raw as u32)),
                                    written_to_register: false,
                                },
                                ty: float_type,
                                evidence: value.evidence.clone(),
                            }),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                } else {
                    statements.push(statement.clone());
                }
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
        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    fn is_bit_packing(payload: &Arc<SemanticExpression>) -> bool {
        matches!(&payload.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "arm64.bfi" | "arm64.bfxil" | "arm64.ubfiz" | "arm64.ubfx" | "arm64.sbfiz"))
            || matches!(&payload.kind, SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "|" | "<<" | "&" | "^"))
    }

    fn count_local_reads(method: &SemanticMethod) -> HashMap<i32, i32> {
        let mut reads: HashMap<i32, i32> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    SemanticExpressionWalk::all(Some(value))
                }
                _ => SemanticExpressionWalk::all_statement(statement),
            };
            for local in roots.iter().filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            }) {
                *reads.entry(local).or_insert(0) += 1;
            }
        }
        reads
    }

    fn count_impure_expressions(expression: &Arc<SemanticExpression>) -> i32 {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .filter(|node| {
                matches!(
                    &node.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("call.") || name.starts_with("load.") || name.starts_with("store."))
            })
            .count() as i32
    }

    fn is_pure_local_only_statement(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        if !matches!(&target.kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }
        SemanticExpressionWalk::all(Some(value)).iter().all(|node| {
            matches!(
                &node.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Binary { .. }
                    | SemanticExpressionKind::Unary { .. }
            ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "ssa.select" | "cselect" | "arm64.bfi" | "arm64.bfxil" | "arm64.ubfiz" | "arm64.ubfx" | "arm64.sbfiz"))
        })
    }

    fn is_constructible_candidate(value: &Arc<SemanticExpression>) -> bool {
        if matches!(&value.kind, SemanticExpressionKind::NewObject { .. }) {
            return false;
        }
        if matches!(
            &value.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
        ) {
            return true;
        }
        if matches!(&value.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "|" | "&" | "<<" | ">>u"))
        {
            return true;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
        {
            let arm_ok = |arm: &SemanticExpression| {
                matches!(
                    &arm.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                ) || matches!(&arm.kind, SemanticExpressionKind::Unary { operator, operand, .. }
                        if matches!(operator.as_ref(), "from_pointer" | "cast")
                            && matches!(&operand.ty, TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }))
            };
            return arm_ok(&arguments[1]) || arm_ok(&arguments[2]);
        }
        false
    }

    fn is_bit_packing_or_defined(
        payload: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        if Self::is_bit_packing(payload) {
            return true;
        }
        if let SemanticExpressionKind::Local { id, .. } = &payload.kind
            && let Some(def) = definitions.get(id)
        {
            return Self::is_bit_packing(def);
        }
        false
    }

    fn boxed_value_type(klass: &Arc<SemanticExpression>) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &klass.kind else {
            return None;
        };
        let (assembly, full_name) = Self::try_parse_type_usage_name(name)?;
        Self::type_key_from_full_name(&assembly, &full_name)
    }

    fn try_parse_type_usage_name(name: &str) -> Option<(String, String)> {
        // Delegates to the canonical frontend port (see khymics-frontend).
        khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::try_parse_type_usage_name(
            name,
        )
    }

    fn type_key_from_full_name(assembly: &str, full_name: &str) -> Option<TypeKey> {
        // Delegates to the canonical frontend port (see khymics-frontend).
        khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::type_key_from_full_name(
            assembly, full_name,
        )
    }
}

const BITS: i32 = 64;
const MAX_CHOICE_DEPTH: i32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BitSource {
    kind: i32,
    atom: i32,
    index: i32,
}

impl BitSource {
    const ZERO: i32 = 0;
    const ONE: i32 = 1;
    const FROM_ATOM: i32 = 2;
    const OPAQUE: i32 = 3;

    fn constant(one: bool) -> Self {
        BitSource {
            kind: if one { Self::ONE } else { Self::ZERO },
            atom: -1,
            index: -1,
        }
    }

    fn opaque() -> Self {
        BitSource {
            kind: Self::OPAQUE,
            atom: -1,
            index: -1,
        }
    }

    fn from_atom(atom: usize, index: i32) -> Self {
        BitSource {
            kind: Self::FROM_ATOM,
            atom: atom as i32,
            index,
        }
    }
}

/// 拆位时整颗当一颗值的那些子表达式表（下标即 Atom 编号）。
struct Atoms {
    definitions: Definitions,
    exprs: Vec<Arc<SemanticExpression>>,
}

impl Atoms {
    fn new(definitions: &Definitions) -> Self {
        Atoms {
            definitions: definitions.clone(),
            exprs: Vec::new(),
        }
    }

    fn defined(&self, atom: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &atom.kind
            && let Some(defined) = self.definitions.get(id)
        {
            return defined.clone();
        }
        atom.clone()
    }

    fn get(&self, index: usize) -> Option<&Arc<SemanticExpression>> {
        self.exprs.get(index)
    }

    fn find_index(&self, expression: &Arc<SemanticExpression>) -> Option<usize> {
        self.exprs
            .iter()
            .position(|existing| SemanticDefinitions::structurally_equal(existing, expression))
    }

    fn intern(&mut self, expression: Arc<SemanticExpression>) -> usize {
        if let Some(found) = self.find_index(&expression) {
            return found;
        }
        self.exprs.push(expression);
        self.exprs.len() - 1
    }
}

#[derive(Clone)]
struct LaneTail {
    receiver: Arc<SemanticExpression>,
    owner: TypeKey,
    start: i64,
}

struct LaneBits {
    bits: Vec<Vec<BitSource>>,
    tails: Vec<Option<LaneTail>>,
}
