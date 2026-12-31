//! Port of `Khymics.Decompiler/Semantics/RuntimeHelperCallFolding.cs` (central file).
//!
//! 已移植：`Apply` 的前四段 —— `HelperTypeOperandForwarding`（34）、
//! `FoldFieldArrayInitializers`（35，方法体 181–287）、
//! `FoldStringLiteralInitialization`（36，854–918）、
//! `FoldTypeInfoInitialization`（37，715–840），以及主循环里的
//! `IsClassInit`（56–61，4150–4178）/`TryArrayNew`（85–97、99–129，4906–4970）。
//! 另移植 `FoldInlinedIsInstSealed`（147 的子步，991–1022 + `RewriteIsInst`
//! 3366–3527 中 sealed/as-lane 两臂）、`FoldStandaloneIsInst`（161，
//! 1032–1085 + `FoldIsInstValue` 1087–1132）、`ReplaceCastClass`（160/169，
//! 5534–5613）、`CollectAsPairs`（168，1143–1171）、`CollectStoredIsInst`
//! （45，4097–4148）、`RewriteAssignableBitTests`（164，5870–6043）、
//! `RectangularAllocations`（4977–5057）。
//! CastClass 簇已移植：主循环 `TryCastClassSuccess` 臂（63–83）+
//! `FoldInlinedClassCast` / `ApplyProvenCastClasses`（1182–1550）、
//! `TryInlinedClassCastSuccess` 簇（2977–3192）、`TryIsInstFailure` /
//! `CastClassSite` / `IsCastClassHelperBlock` 簇（4200–4638）与
//! `MatchesInvalidCast`（5175–5208）、`FoldInlinedIsInstClass`（1563–1649）
//! + `AsSelect`（1652–1678）、`FoldInlinedIsInstSelect`（1847–2152）及其
//! select/布尔臂助手（2154–2510）。深度/层级助手
//! `TryDepthTest`/`TryHierarchyTest`/`TryHierarchyCondition`/
//! `PeelConditionCode`/`TryOffsetLoad`/`TryFindHierarchyObject` 在此落地。
//! 仍降级的真实缺口：`MarkCastClassResults` 写的 `Operation = CastClass`
//! （Rust `RuntimeIntrinsic` 无 `Operation` 字段）恒等，其读取方在
//! `TryIsInstCall` 已降级为名字判据（见其 NOTE）；`ApplyProvenCastClasses`
//! 的 `layout as IInstanceFieldLookup` 取 `IsValueType` 一项经
//! `instance_fields_lookup` 借用面接线。
//! `FoldInlinedClassChecks` 已在 ClassChecks 姊妹文件落地（含
//! `ClassCheckFacts`/`ClassCheckCoSimulation`）；`FoldHasParentUnsafeExpressions`
//! （2516–2555）与 `TryHasParentUnsafeBoolean` 簇（3536–3886）已落地并接入
//! `RewriteIsInst`（3435–3527 头检与中段复检）与公开入口
//! `TryFoldHasParentUnsafe`（684–707）。`MarkCastClassResults`（4407–4427）因
//! Rust IR 无 `Operation` 字段而恒等（NOTE 见其函数）。`Folded` 计数在主循环
//! 提前返回时按 C# 170–172 的形状（`folded == 0` 时只报 literalInits）。

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use super::address_form::AddressForm;
use super::allocation_ctor_folding::{try_parse_type_usage_name, type_key_from_full_name};
use super::compiler_generated_names::CompilerGeneratedNames;
use super::frame_address_slot_folding::FrameAddressSlotFolding;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::fully_shared_value_folding::FullySharedValueFolding;
use super::helper_type_operand_forwarding::HelperTypeOperandForwarding;
use super::il2cpp_class_facts::Il2CppClassFacts;
use super::method_info_call_folding::MethodInfoCallFolding;
use super::register_lanes::RegisterLanes;
use super::runtime_operations::RuntimeOperation;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_flow::SemanticFlow;
use super::semantic_forwarding::SemanticForwarding;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IFieldInitializerData, IInstanceFieldLookup, IStaticFieldLookup};
use super::shared_generic_use_folding::SharedGenericUseFolding;
use super::value_image_decoding::ValueImageDecoding;

#[derive(Clone, Debug)]
pub struct RuntimeHelperCallFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// il2cpp codegen helper 调用的折叠（central partial）。
pub struct RuntimeHelperCallFolding;

/// C# `HasParentUnsafeFolder`（697–707）的持有体：全方法的定义表与 TypeInfo 局部
/// 只算一次，之后逐式试折不再重算（`try_fold_has_parent_unsafe` 每次调用都重收定义表）。
pub struct HasParentUnsafeFolder {
    definitions: Definitions,
    type_locals: TypeLocals,
}

impl HasParentUnsafeFolder {
    pub fn new(method: &SemanticMethod) -> Self {
        let definitions = SemanticDefinitions::collect(method);
        let type_locals = RuntimeHelperCallFolding::collect_type_info_locals(method, &definitions);
        Self {
            definitions,
            type_locals,
        }
    }

    pub fn fold(
        &self,
        expression: &Arc<SemanticExpression>,
        layout: Option<&dyn IStaticFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        RuntimeHelperCallFolding::try_has_parent_unsafe_boolean(
            expression,
            &self.definitions,
            &self.type_locals,
            layout,
        )
    }
}

/// C# `layout as IInstanceFieldLookup`：同一适配器兼实现两者，经借用面取回。
fn instance_fields_of(
    layout: Option<&dyn IStaticFieldLookup>,
) -> Option<&dyn IInstanceFieldLookup> {
    layout
        .and_then(|layout| layout.instance_fields_lookup())
        .map(|fields| fields as &dyn IInstanceFieldLookup)
}

/// C# `ProvenCast`（1180）。
#[derive(Clone)]
struct ProvenCast {
    block_id: i32,
    success_block_id: i32,
    obj: Arc<SemanticExpression>,
    target_type: TypeKey,
}

/// C# `CastClassSite`（4355–4401）：条件分支所在的块与整方法的块表、前驱，
/// 以及认定为 Castclass 结果的 IsInst 定义句（按值收集；C# 按引用，
/// 其唯一消费方 `MarkCastClassResults` 在 Rust 恒等，见其 NOTE）。
struct CastClassSite<'a> {
    block: &'a SemanticBlock,
    blocks: &'a IndexMap<i32, SemanticBlock>,
    predecessors: &'a IndexMap<i32, Vec<i32>>,
    cast_results: &'a mut Vec<SemanticStatement>,
}

impl CastClassSite<'_> {
    /// C# `DefiningAssign`（4364–4400）：被测局部在分支处的到达定义。
    fn defining_assign(&self, tested: &Arc<SemanticExpression>) -> Option<SemanticStatement> {
        let peeled = RuntimeHelperCallFolding::peel_conversions(tested);
        let SemanticExpressionKind::Local { id, .. } = &peeled.kind else {
            return None;
        };
        let local_id = *id;
        let mut current: &SemanticBlock = self.block;
        let mut end: i32 = current.statements.len() as i32 - 1;
        for _ in 0..8 {
            let mut index = end - 1;
            while index >= 0 {
                if let Some(statement) = current.statements.get(index as usize)
                    && let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && *target_id == local_id
                {
                    return Some(statement.clone());
                }
                index -= 1;
            }
            let incoming = self.predecessors.get(&current.id);
            let Some(incoming) = incoming else { break };
            if incoming.len() != 1 {
                break;
            }
            let Some(previous) = self.blocks.get(&incoming[0]) else {
                break;
            };
            current = previous;
            end = previous.statements.len() as i32;
        }
        let mut assigned: Vec<SemanticStatement> = Vec::new();
        for block in self.blocks.values() {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                    continue;
                };
                if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && *target_id == local_id
                {
                    assigned.push(statement.clone());
                    if assigned.len() >= 2 {
                        return None;
                    }
                }
            }
        }
        if assigned.len() == 1 {
            assigned.into_iter().next()
        } else {
            None
        }
    }
}

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;
type TypeLocals = IndexMap<i32, Arc<str>>;

const PRIMITIVE_NAMES: &[&str] = &[
    "Boolean", "Byte", "SByte", "Char", "Int16", "UInt16", "Int32", "UInt32", "Int64", "UInt64",
    "Single", "Double", "IntPtr", "UIntPtr", "Void",
];

impl RuntimeHelperCallFolding {
    pub fn apply(
        mut method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
        field_data: Option<&dyn IFieldInitializerData>,
    ) -> RuntimeHelperCallFoldingResult {
        let mut literal_inits = 0i32;
        method = HelperTypeOperandForwarding::apply(method);
        method =
            Self::fold_field_array_initializers(method, layout, field_data, &mut literal_inits);
        method = Self::fold_string_literal_initialization(method, &mut literal_inits);
        method = Self::fold_type_info_initialization(method, &mut literal_inits);
        let definitions = SemanticDefinitions::collect(&method);
        let type_locals = Self::collect_type_info_locals(&method, &definitions);
        let mut array_types = Self::array_types_from_copies(&method);
        array_types = Self::array_types_from_element_stores(&method, array_types);
        let mut pairs: HashSet<(i32, String)> = HashSet::new();
        Self::collect_stored_is_inst(&method, &definitions, &type_locals, &mut pairs);
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = SemanticFlow::predecessors(&method, true, None);
        let mut cast_results: Vec<SemanticStatement> = Vec::new();
        let mut proven_casts: Vec<ProvenCast> = Vec::new();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0i32;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if Self::is_class_init(statement, &definitions, &type_locals) {
                    folded += 1;
                    changed = true;
                    continue;
                }
                if let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &statement.kind
                {
                    let mut site = CastClassSite {
                        block,
                        blocks: &blocks,
                        predecessors: &predecessors,
                        cast_results: &mut cast_results,
                    };
                    if let Some((success, sealed_cast_obj, sealed_cast_type)) =
                        Self::try_cast_class_success(
                            condition,
                            *true_block,
                            *false_block,
                            &mut site,
                            &definitions,
                            &type_locals,
                            &mut pairs,
                        )
                    {
                        if let (Some(obj), Some(ty)) = (sealed_cast_obj, sealed_cast_type) {
                            proven_casts.push(ProvenCast {
                                block_id: block.id,
                                success_block_id: success,
                                obj,
                                target_type: ty,
                            });
                        }
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: success,
                            },
                            evidence: statement.evidence.clone(),
                        });
                        folded += 1;
                        changed = true;
                        continue;
                    }
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let Some(allocation) = Self::try_array_new(
                        value,
                        &Self::array_new_target(target, &array_types),
                        &definitions,
                        &type_locals,
                    )
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: allocation,
                        },
                        evidence: statement.evidence.clone(),
                    });
                    folded += 1;
                    changed = true;
                    continue;
                }
                if let SemanticStatementKind::Expression { value } = &statement.kind
                    && Self::is_unused_array_new(value, &definitions, &type_locals)
                {
                    folded += 1;
                    changed = true;
                    continue;
                }
                // 不在赋值右边的建数组（`return new float[] { 0f }`、实参里的 `new T[n]`）。
                let in_place = std::cell::Cell::new(0i32);
                let rewritten_statement =
                    SemanticExpressionMap::map_statement(statement, &|expression| {
                        let mut count = in_place.get();
                        let rewritten = Self::try_in_place_array_new(
                            expression,
                            &definitions,
                            &type_locals,
                            &mut count,
                        );
                        in_place.set(count);
                        rewritten
                    });
                if in_place.get() > 0 {
                    statements.push(rewritten_statement);
                    folded += in_place.get();
                    changed = true;
                    continue;
                }
                statements.push(statement.clone());
            }
            if changed {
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
        let mut current = if folded == 0 {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        current = Self::mark_cast_class_results(current, &cast_results);
        current = Self::fold_inlined_is_inst_sealed(current, layout, &type_locals, &mut folded);
        current = Self::fold_inlined_class_cast(
            current,
            layout,
            &type_locals,
            &mut pairs,
            &mut proven_casts,
            &mut folded,
        );
        current = Self::apply_proven_cast_classes(current, &proven_casts, layout, &mut folded);
        current = Self::fold_inlined_class_checks(current, layout, &type_locals, &mut folded);
        current = Self::fold_inlined_is_inst_class(current, layout, &type_locals, &mut folded);
        current = Self::fold_inlined_is_inst_select(current, layout, &type_locals, &mut folded);
        current =
            Self::fold_has_parent_unsafe_expressions(current, layout, &type_locals, &mut folded);
        current = Self::replace_cast_class(current, &pairs, &type_locals, &mut folded);
        current = Self::fold_standalone_is_inst(current, &type_locals, &mut folded);
        // class_is_assignable_from 的原生结果是 0/1，codegen 写成 `(flag & 1) == 0`。
        current = Self::rewrite_assignable_bit_tests(current, &mut folded);
        // FoldStandaloneIsInst 之后才有 `as T`。失败边的 raise 按同一对 (obj, T) 删掉。
        Self::collect_as_pairs(&current, &mut pairs);
        current = Self::replace_cast_class(current, &pairs, &type_locals, &mut folded);
        // C# 170–172：`folded == 0` 时 Method 仍是最初的四段之后、Folded 只报 literalInits。
        if folded == 0 {
            RuntimeHelperCallFoldingResult {
                method: current,
                folded: literal_inits,
            }
        } else {
            RuntimeHelperCallFoldingResult {
                method: current,
                folded: folded + literal_inits,
            }
        }
    }

    // NOTE(port): C# `MarkCastClassResults`（4407–4427）给cast 结果语句标
    // `Operation = CastClass`；Rust IR 的 `RuntimeIntrinsic` 没有 `Operation`
    // 字段（见 `semantic_ir.rs` TODO），无法标注，恒等。其下游
    // `FoldInlinedClassCast` 的 `castValue` 判据同理在 `TryIsInstCall` 里降级。
    #[allow(dead_code)]
    fn mark_cast_class_results(
        method: SemanticMethod,
        cast_results: &[SemanticStatement],
    ) -> SemanticMethod {
        if cast_results.is_empty() {
            return method;
        }
        let mut changed = false;
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                if !block
                    .statements
                    .iter()
                    .any(|statement| cast_results.contains(statement))
                {
                    return block.clone();
                }
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        if cast_results.contains(statement)
                            && let SemanticStatementKind::Assign { target, value } =
                                &statement.kind
                            && matches!(
                                value.kind,
                                SemanticExpressionKind::RuntimeIntrinsic { .. }
                            )
                        {
                            changed = true;
                            let mut new_value = (**value).clone();
                            if let SemanticExpressionKind::RuntimeIntrinsic { operation, .. } =
                                &mut new_value.kind
                            {
                                *operation = Some(RuntimeOperation::CastClass);
                            }
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: Arc::new(new_value),
                                },
                                evidence: statement.evidence.clone(),
                            }
                        } else {
                            statement.clone()
                        }
                    })
                    .collect();
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        if !changed {
            return method;
        }
        let mut result = method;
        result.blocks = blocks;
        result
    }

    // ------------------------------------------------------------------
    // FoldFieldArrayInitializers（181–287）
    // ------------------------------------------------------------------

    fn fold_field_array_initializers(
        method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
        field_data: Option<&dyn IFieldInitializerData>,
        folded: &mut i32,
    ) -> SemanticMethod {
        let Some(field_data) = field_data else {
            return method;
        };
        let definitions = SemanticDefinitions::collect(&method);
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in &method.blocks {
            let mut seen: Vec<i32> = Vec::new();
            for successor in SemanticReachability::successors(block) {
                if !seen.contains(&successor) {
                    seen.push(successor);
                    predecessors.entry(successor).or_default().push(block.id);
                }
            }
        }

        // C# `initializers`（单赋值局部的分配处）与 `positioned`（直线路径上找到的分配语句）。
        type Payload = (Vec<SemanticExpression>, Vec<u8>);
        let mut initializers: IndexMap<i32, Payload> = IndexMap::new();
        let mut positioned: IndexMap<(i32, usize), Payload> = IndexMap::new();
        let mut drop: HashSet<(i32, usize)> = HashSet::new();
        for block in &method.blocks {
            for index in 0..block.statements.len() {
                let Some((local, assignment, elements, raw_bytes)) = Self::try_initialize_array(
                    &blocks,
                    &predecessors,
                    block.id,
                    index,
                    &definitions,
                    layout,
                    field_data,
                ) else {
                    continue;
                };
                if let Some(assignment) = assignment {
                    positioned.insert(assignment, (elements, raw_bytes));
                } else if let Some(local) = local {
                    initializers.insert(local, (elements, raw_bytes));
                } else {
                    continue;
                }
                drop.insert((block.id, index));
                *folded += 1;
            }
        }

        if drop.is_empty() {
            return Self::fold_static_read_only_span_initializers(
                method, layout, field_data, folded,
            );
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                if drop.contains(&(block.id, index)) {
                    changed = true;
                    continue;
                }
                // 把元素/原始字节补到分配那条 `a = new T[n]` 上（C# 229–252）。
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(&value.kind, SemanticExpressionKind::NewArray { .. })
                {
                    let payload = positioned.get(&(block.id, index)).or_else(|| {
                        match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => initializers.get(id),
                            _ => None,
                        }
                    });
                    if let Some((elements, raw_bytes)) = payload {
                        let mut array = (**value).clone();
                        if let SemanticExpressionKind::NewArray {
                            elements: slot,
                            raw_byte_elements: raw_slot,
                            ..
                        } = &mut array.kind
                        {
                            *slot = Arc::from(elements.clone());
                            *raw_slot = Arc::from(raw_bytes.clone());
                        }
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: Arc::new(array),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        changed = true;
                        continue;
                    }
                }
                statements.push(statement.clone());
            }
            if changed {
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
        Self::fold_static_read_only_span_initializers(
            SemanticReachability::keep_reachable(&method, &rewritten),
            layout,
            field_data,
            folded,
        )
    }

    /// C# `TryInitializeArray`（388–468）：`RuntimeHelpers.InitializeArray(new T[n], fieldHandle)`。
    /// 返回 `(局部分配下标, 直线路径上的分配语句位置, 元素, 原始字节)`。
    /// 元素字节解码是 `TryDecodeArrayElements`（341–380）的可达部分：基元与 ≤8 字节元素走
    /// `element_constant` 位拆；结构体完整布局解码需 `IInstanceFieldLookup` 面（本文件
    /// 只持有 `IStaticFieldLookup` 面，同文件头注），stride>8 的非基元在此放弃。
    #[allow(clippy::too_many_arguments)]
    fn try_initialize_array(
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        block: i32,
        position: usize,
        definitions: &Definitions,
        layout: Option<&dyn IStaticFieldLookup>,
        field_data: &dyn IFieldInitializerData,
    ) -> Option<(Option<i32>, Option<(i32, usize)>, Vec<SemanticExpression>, Vec<u8>)> {
        let statement = blocks.get(&block)?.statements.get(position)?;
        let (array_arg, field_arg) = match &statement.kind {
            SemanticStatementKind::Expression { value }
            | SemanticStatementKind::Assign { value, .. } => {
                Self::initialize_array_arguments(value)?
            }
            _ => return None,
        };
        let (allocation, local, assignment) = Self::allocation_site(
            blocks,
            predecessors,
            block,
            position,
            &array_arg,
            definitions,
        )?;
        let SemanticExpressionKind::NewArray { element_type, .. } = &allocation.kind else {
            return None;
        };
        if allocation.has_initializer() || !(1..=8).contains(&allocation.new_array_rank()) {
            return None;
        }
        let total = Self::try_total_array_length(&allocation)?;
        let field_expr = SemanticDefinitions::deref(&field_arg, definitions);
        let field_ref = Self::field_ref_index(&field_expr)?;
        let stride =
            Self::element_stride(element_type, layout, field_data, field_ref, total as i32)?;
        if stride <= 0 || total > (i32::MAX / stride) as i64 {
            return None;
        }
        let byte_count = total * stride as i64;
        let raw = field_data.try_get(field_ref, byte_count as i32)?;
        if raw.len() as i64 != byte_count {
            return None;
        }
        // 大型一维 byte[] 静态表直接以紧致 RawBytes 持有（C# 447–453）。
        if allocation.new_array_rank() == 1
            && stride == 1
            && element_type.namespace.as_ref() == "System"
            && element_type.name.as_ref() == "Byte"
            && total > 64
        {
            return Some((local, assignment, Vec::new(), raw));
        }
        let decoded = Self::try_decode_array_elements(
            &raw,
            element_type,
            stride,
            total,
            instance_fields_of(layout),
            None,
            &allocation.evidence,
        )?;
        Some((local, assignment, decoded, Vec::new()))
    }

    /// C# `TryDecodeArrayElements`（341–380）：逐元素按基元 / 枚举 / 结构体布局解码。
    #[allow(clippy::too_many_arguments)]
    fn try_decode_array_elements(
        bytes: &[u8],
        element_type: &TypeKey,
        stride: i32,
        length: i64,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
    ) -> Option<Vec<SemanticExpression>> {
        let is_primitive = Self::primitive_stride(element_type).is_some();
        let is_enum = !is_primitive
            && fields
                .and_then(|fields| fields.value_type_instance_fields(element_type, context))
                .is_some_and(|layout| ValueImageDecoding::is_enum_layout(&layout));
        let mut elements: Vec<SemanticExpression> = Vec::with_capacity(length.max(0) as usize);
        for index in 0..length {
            let start = (index * stride as i64) as usize;
            let slice = bytes.get(start..start + stride as usize)?;
            if !is_primitive
                && !is_enum
                && let Some(fields) = fields
                && fields.is_value_type(element_type, context) == Some(true)
            {
                if let Some(decoded) =
                    ValueImageDecoding::whole(element_type, slice, fields, context, evidence)
                {
                    elements.push((*decoded).clone());
                    continue;
                }
                // 结构体布局不完整且超过 8 字节时放弃（绝不静默产出全 0 整数！）。
                if stride > 8 {
                    return None;
                }
            }
            elements.push(Self::element_constant(element_type, slice, evidence));
        }
        Some(elements)
    }

    /// C# `TryInitializeArray` 的语句判定：`InitializeArray` 调用或
    /// codegen 的 `il2cpp_codegen_runtime_helpers_initialize_array` intrinsic（取前两个实参）。
    fn initialize_array_arguments(
        value: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        match &value.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                arguments,
                ..
            } if arguments.len() >= 2
                && Self::is_initialize_array(display_name, method.as_ref()) =>
            {
                Some((
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                ))
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if arguments.len() >= 2
                    && name.as_ref() == "il2cpp_codegen_runtime_helpers_initialize_array" =>
            {
                Some((
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                ))
            }
            _ => None,
        }
    }

    /// C# `IsInitializeArray`（556–561）。
    fn is_initialize_array(
        display_name: &Arc<str>,
        method: Option<&khymics_core::model::MethodKey>,
    ) -> bool {
        display_name.as_ref() == "InitializeArray"
            || method.is_some_and(|method| method.name.as_ref() == "InitializeArray")
            || display_name.as_ref().ends_with(".InitializeArray")
    }

    /// C# `Allocation`（494–553）：`InitializeArray(a, …)` 的 a 是哪次分配。
    /// 单赋值局部按定义；形参/多赋值局部沿直线路径往前找紧挨着的 `a = new T[…]`。
    fn allocation_site(
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        block: i32,
        position: usize,
        target: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, Option<i32>, Option<(i32, usize)>)> {
        if let SemanticExpressionKind::Local { id, .. } = &target.kind
            && let Some(created) = definitions.get(id)
            && matches!(created.kind, SemanticExpressionKind::NewArray { .. })
        {
            return Some((created.clone(), Some(*id), None));
        }

        if !matches!(
            target.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            return None;
        }

        let mut visited: HashSet<i32> = HashSet::new();
        let mut current_block = block;
        let mut index: i64 = position as i64 - 1;
        while visited.insert(current_block) {
            let statements = &blocks.get(&current_block)?.statements;
            while index >= 0 {
                let statement = &statements[index as usize];
                if let SemanticStatementKind::Assign {
                    target: assigned,
                    value,
                } = &statement.kind
                    && matches!(value.kind, SemanticExpressionKind::NewArray { .. })
                    && Self::same_receiver_target(assigned, target)
                {
                    let local = match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    };
                    return Some((value.clone(), local, Some((current_block, index as usize))));
                }
                if SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|item| Self::same_receiver_target(item, target))
                {
                    return None;
                }
                index -= 1;
            }
            let previous = predecessors.get(&current_block)?;
            if previous.len() != 1 {
                return None;
            }
            let pred = previous[0];
            let mut distinct: Vec<i32> = Vec::new();
            for successor in SemanticReachability::successors(blocks.get(&pred)?) {
                if !distinct.contains(&successor) {
                    distinct.push(successor);
                }
            }
            if distinct.len() != 1 {
                return None;
            }
            current_block = pred;
            index = blocks.get(&current_block)?.statements.len() as i64 - 1;
        }
        None
    }

    /// C# `Allocation` 内的 `Same` 局部函数。
    fn same_receiver_target(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    /// C# `TryTotalArrayLength`（470–485）：多维乘积，上限 262144。
    fn try_total_array_length(array: &SemanticExpression) -> Option<i64> {
        let mut total: i64 = 1;
        for dimension in array.lengths() {
            let extent = SemanticConstants::try_int64(&dimension)?;
            if extent <= 0 || total > 262144 / extent {
                return None;
            }
            total *= extent;
        }
        if total > 0 && total <= 262144 {
            Some(total)
        } else {
            None
        }
    }

    /// C# `ElementStride`（583–620）：SZArray 元素在内存里的宽度。
    fn element_stride(
        element_type: &TypeKey,
        layout: Option<&dyn IStaticFieldLookup>,
        field_data: &dyn IFieldInitializerData,
        field_ref: i32,
        count: i32,
    ) -> Option<i32> {
        if let Some(primitive) = Self::primitive_stride(element_type) {
            return Some(primitive);
        }
        // C# `layout is IInstanceFieldLookup fields`：经借用面取回同一对象。
        if let Some(fields) = layout
            .and_then(|layout| layout.instance_fields_lookup())
            .map(|fields| fields as &dyn IInstanceFieldLookup)
            && let Some(sized) = fields.unboxed_instance_size(element_type, None)
            && (1..=4096).contains(&sized)
        {
            return Some(sized);
        }
        let mut found: Option<i32> = None;
        for candidate in [1, 2, 4, 8] {
            if field_data.try_get(field_ref, count * candidate).is_none() {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(candidate);
        }
        found
    }

    /// C# `PrimitiveStride`（621–631）。
    fn primitive_stride(ty: &TypeKey) -> Option<i32> {
        if ty.namespace.as_ref() != "System" {
            return None;
        }
        match ty.name.as_ref() {
            "Boolean" | "Byte" | "SByte" => Some(1),
            "Char" | "Int16" | "UInt16" => Some(2),
            "Int32" | "UInt32" | "Single" => Some(4),
            "Int64" | "UInt64" | "Double" => Some(8),
            _ => None,
        }
    }

    /// C# `ElementConstant`（633–682）：把 RVA 原始字节拆成元素常量。
    fn element_constant(
        element_type: &TypeKey,
        bytes: &[u8],
        evidence: &khymics_core::evidence::EvidenceSet,
    ) -> SemanticExpression {
        let read_u16 = |at: usize| {
            u16::from_le_bytes([
                bytes.get(at).copied().unwrap_or(0),
                bytes.get(at + 1).copied().unwrap_or(0),
            ])
        };
        let read_u32 = |at: usize| {
            u32::from_le_bytes([
                bytes.get(at).copied().unwrap_or(0),
                bytes.get(at + 1).copied().unwrap_or(0),
                bytes.get(at + 2).copied().unwrap_or(0),
                bytes.get(at + 3).copied().unwrap_or(0),
            ])
        };
        let read_u64 = |at: usize| {
            let mut buf = [0u8; 8];
            for (i, b) in buf.iter_mut().enumerate() {
                *b = bytes.get(at + i).copied().unwrap_or(0);
            }
            u64::from_le_bytes(buf)
        };
        let is_system = element_type.namespace.as_ref() == "System";
        let name = element_type.name.as_ref();
        if is_system && name == "Single" && bytes.len() == 4 {
            return SemanticExpression::constant(
                ConstValue::F32(f32::from_bits(read_u32(0))),
                TypeConstraint::Float {
                    width: 32,
                    evidence: evidence.clone(),
                },
                evidence.clone(),
            );
        }
        if is_system && name == "Double" && bytes.len() == 8 {
            return SemanticExpression::constant(
                ConstValue::F64(f64::from_bits(read_u64(0))),
                TypeConstraint::Float {
                    width: 64,
                    evidence: evidence.clone(),
                },
                evidence.clone(),
            );
        }
        if is_system && name == "Boolean" && bytes.len() == 1 {
            return SemanticExpression::constant(
                ConstValue::Bool(bytes.first().copied().unwrap_or(0) != 0),
                TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence.clone(),
            );
        }
        // 元素按自己的符号性解（ECMA-335：u1/u2/u4/u8/char 无符号）。
        let primitive = Self::primitive_stride(element_type).is_some();
        let unsigned =
            primitive && matches!(name, "Byte" | "UInt16" | "UInt32" | "UInt64" | "Char");
        let value = match bytes.len() {
            1 => {
                if name == "SByte" {
                    ConstValue::I64(bytes[0] as i8 as i64)
                } else {
                    ConstValue::U8(bytes[0])
                }
            }
            2 => {
                if name == "Int16" {
                    ConstValue::I64(read_u16(0) as i16 as i64)
                } else {
                    ConstValue::U16(read_u16(0))
                }
            }
            4 => {
                if unsigned {
                    ConstValue::I64(read_u32(0) as i64)
                } else {
                    ConstValue::I32(read_u32(0) as i32)
                }
            }
            8 => {
                if unsigned {
                    ConstValue::U64(read_u64(0))
                } else {
                    ConstValue::I64(read_u64(0) as i64)
                }
            }
            _ => ConstValue::I64(0),
        };
        let ty = if primitive {
            TypeConstraint::Integer {
                width: bytes.len() as i32 * 8,
                signedness: if unsigned {
                    Signedness::Unsigned
                } else {
                    Signedness::Signed
                },
                evidence: evidence.clone(),
                is_character: name == "Char",
                is_zero_literal: false,
            }
        } else {
            TypeConstraint::ManagedValue {
                ty: element_type.clone(),
                evidence: evidence.clone(),
            }
        };
        SemanticExpression::constant(value, ty, evidence.clone())
    }

    /// C# `FieldRefIndex`（560–581）：`RuntimeIntrinsic` 名里最后一处 `fieldRef[N]` 的 N。
    /// 与 C# 一致：只认 `RuntimeIntrinsic` 名字里的 `fieldRef[` 标记，要求以 `]` 结尾、
    /// 标记内全为数字；不做常量整数回退。
    fn field_ref_index(expression: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return None;
        };
        let start = name.rfind("fieldRef[")?;
        if !name.ends_with(']') {
            return None;
        }
        let digits = &name[start + "fieldRef[".len()..name.len() - 1];
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        digits.parse::<i32>().ok()
    }

    /// C# `FoldStaticReadOnlySpanInitializers`（289–339）+ `TryDecodeArrayElements`
    /// （341–380）：`new ReadOnlySpan<T>(void*, int)` 按 RVA 字节还原成
    /// `new ReadOnlySpan<T>(new T[] { … })`，元素个数上限 4096。枚举/结构体布局解码
    /// 经 `instance_fields_of` 取实例字段面；布局不完整且 stride>8 时放弃（同 C#）。
    fn fold_static_read_only_span_initializers(
        method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
        field_data: &dyn IFieldInitializerData,
        folded: &mut i32,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let context = method.method.declaring_type.clone();
        let local_folded = std::cell::Cell::new(0i32);
        let mapped = SemanticExpressionMap::map_method(&method, &|expression| {
            let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } = &expression.kind
            else {
                return expression;
            };
            if object_type.namespace.as_ref() != "System"
                || !object_type.name.starts_with("ReadOnlySpan")
                || object_type.generic_arguments.len() != 1
                || arguments.len() != 2
            {
                return expression;
            }
            let elem_key = object_type.generic_arguments[0].clone();
            let Some(count) = SemanticConstants::try_int64(&arguments[1]) else {
                return expression;
            };
            if count <= 0 || count > 4096 {
                return expression;
            }
            let ptr = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), &definitions);
            let Some(field_ref) = Self::field_ref_index(&ptr) else {
                return expression;
            };
            let Some(stride) =
                Self::element_stride(&elem_key, layout, field_data, field_ref, count as i32)
            else {
                return expression;
            };
            if stride <= 0 || count > (i32::MAX / stride) as i64 {
                return expression;
            }
            let byte_count = count * stride as i64;
            let Some(bytes) = field_data.try_get(field_ref, byte_count as i32) else {
                return expression;
            };
            if (bytes.len() as i64) < byte_count {
                return expression;
            }
            let Some(elements) = Self::try_decode_array_elements(
                &bytes,
                &elem_key,
                stride,
                count,
                instance_fields_of(layout),
                Some(&context),
                &expression.evidence,
            ) else {
                return expression;
            };
            local_folded.set(local_folded.get() + 1);
            let evidence = expression.evidence.clone();
            let constraint = ManagedArrayType::constraint_of(&elem_key, &evidence);
            let array_type = TypeConstraint::ManagedReference {
                ty: ManagedArrayType::try_create(&constraint),
                evidence: evidence.clone(),
            };
            let array_literal = SemanticExpression {
                kind: SemanticExpressionKind::NewArray {
                    element_type: elem_key.clone(),
                    length: Arc::new(SemanticExpression::constant(
                        ConstValue::I32(count as i32),
                        TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence.clone(),
                    )),
                    extra_lengths: Arc::from(Vec::<SemanticExpression>::new()),
                    elements: Arc::from(elements),
                    raw_byte_elements: Arc::from(Vec::<u8>::new()),
                },
                ty: array_type.clone(),
                evidence: evidence.clone(),
            };
            let mut next = (*expression).clone();
            if let SemanticExpressionKind::NewObject {
                arguments: args,
                parameter_types,
                ..
            } = &mut next.kind
            {
                *args = Arc::from(vec![array_literal]);
                *parameter_types = Arc::from(vec![array_type]);
            }
            Arc::new(next)
        });
        let local = local_folded.get();
        *folded += local;
        if local == 0 { method } else { mapped }
    }

    // ------------------------------------------------------------------
    // FoldStringLiteralInitialization（854–918）
    // ------------------------------------------------------------------

    fn fold_string_literal_initialization(
        method: SemanticMethod,
        folded: &mut i32,
    ) -> SemanticMethod {
        let mut count = 0i32;
        let definitions = SemanticDefinitions::collect(&method);
        let assigns = Self::collect_assign_values(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                // 单独成句的已绑定元数据初始化调用（结果没人用）直接删。
                if let SemanticStatementKind::Expression { value } = &statement.kind
                    && let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &value.kind
                    && name.as_ref() == "call.unknown"
                    && arguments.len() == 1
                    && Self::is_string_literal_value(
                        &Arc::new(arguments[0].clone()),
                        &definitions,
                        &assigns,
                        &mut HashSet::new(),
                    )
                {
                    count += 1;
                    changed = true;
                    continue;
                }
                let count_cell = std::cell::Cell::new(count);
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    let folded_now = count_cell.get();
                    let mut folded_delta = folded_now;
                    let rewritten = Self::fold_string_literal_expr(
                        expression,
                        &definitions,
                        &assigns,
                        &mut folded_delta,
                    );
                    count_cell.set(folded_delta);
                    rewritten
                });
                count = count_cell.get();
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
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
        *folded += count;
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `Rewrite` 局部函数（859–874）。
    fn fold_string_literal_expr(
        expression: Arc<SemanticExpression>,
        definitions: &Definitions,
        assigns: &IndexMap<i32, Vec<ExprRef>>,
        count: &mut i32,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "call.unknown"
            && expression.runtime_operation() == Some(RuntimeOperation::MetadataInit)
            && arguments.len() == 1
            && Self::is_string_literal_value(
                &Arc::new(arguments[0].clone()),
                definitions,
                assigns,
                &mut HashSet::new(),
            )
        {
            *count += 1;
            return Arc::new(arguments[0].clone());
        }
        expression
    }

    /// C# `IsStringLiteralValue`（925–958）。
    fn is_string_literal_value(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        assigns: &IndexMap<i32, Vec<ExprRef>>,
        visiting: &mut HashSet<i32>,
    ) -> bool {
        if matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Str(_),
                ..
            }
        ) {
            return true;
        }
        let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
            return false;
        };
        if !visiting.insert(*id) {
            return false;
        }
        if let Some(defined) = definitions.get(id)
            && Self::is_string_literal_value(defined, definitions, assigns, visiting)
        {
            visiting.remove(id);
            return true;
        }
        let result = assigns.get(id).is_some_and(|values| {
            !values.is_empty()
                && values.iter().all(|value| {
                    Self::is_string_literal_value(value, definitions, assigns, visiting)
                })
        });
        visiting.remove(id);
        result
    }

    /// C# `CollectAssignValues`（960–983）。
    fn collect_assign_values(method: &SemanticMethod) -> IndexMap<i32, Vec<ExprRef>> {
        let mut assigns: IndexMap<i32, Vec<ExprRef>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigns.entry(*id).or_default().push(value.clone());
            }
        }
        assigns
    }

    // ------------------------------------------------------------------
    // FoldTypeInfoInitialization（715–840）
    // ------------------------------------------------------------------

    fn fold_type_info_initialization(method: SemanticMethod, folded: &mut i32) -> SemanticMethod {
        let mut candidates: IndexMap<i32, ExprRef> = IndexMap::new();
        let mut klass_reads: HashSet<i32> = HashSet::new();
        let mut object_uses: HashSet<i32> = HashSet::new();
        let collect_locals = |expression: &Arc<SemanticExpression>, into: &mut HashSet<i32>| {
            for node in SemanticExpressionWalk::all(Some(expression)) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    into.insert(*id);
                }
            }
        };
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let is_type_info_assign = matches!(
                    &statement.kind,
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                            && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                                if name.as_ref() == "call.unknown" && arguments.len() == 1)
                );
                if is_type_info_assign {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                        let target_id = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => continue,
                        };
                        let usage = match &value.kind {
                            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                                Arc::new(arguments[0].clone())
                            }
                            _ => continue,
                        };
                        let usage_name = match &usage.kind {
                            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                                name.to_string()
                            }
                            _ => continue,
                        };
                        if usage_name.starts_with("metadata.type") {
                            if candidates.contains_key(&target_id) {
                                object_uses.insert(target_id);
                            } else {
                                candidates.insert(target_id, usage);
                            }
                            continue;
                        }
                    }
                }
                for node in SemanticExpressionWalk::all_statement(statement) {
                    match &node.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                            && arguments.len() == 2 =>
                        {
                            if SemanticConstants::try_int64(&arguments[1]).is_some()
                                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                            {
                                klass_reads.insert(*id);
                            }
                        }
                        SemanticExpressionKind::Call {
                            receiver,
                            arguments,
                            ..
                        } => {
                            if let Some(receiver) = receiver {
                                collect_locals(receiver, &mut object_uses);
                            }
                            for argument in arguments.iter() {
                                collect_locals(&Arc::new(argument.clone()), &mut object_uses);
                            }
                        }
                        SemanticExpressionKind::NewObject { arguments, .. } => {
                            for argument in arguments.iter() {
                                collect_locals(&Arc::new(argument.clone()), &mut object_uses);
                            }
                        }
                        _ => {}
                    }
                }
                match &statement.kind {
                    SemanticStatementKind::Return {
                        value: Some(returned),
                    } => {
                        collect_locals(returned, &mut object_uses);
                    }
                    SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                        if !arguments.is_empty() {
                            collect_locals(&Arc::new(arguments[0].clone()), &mut object_uses);
                        }
                    }
                    SemanticStatementKind::Assign { target, value }
                        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        collect_locals(value, &mut object_uses);
                    }
                    _ => {}
                }
            }
        }
        let replace: IndexMap<i32, ExprRef> = candidates
            .into_iter()
            .filter(|(id, type_info)| {
                !object_uses.contains(id)
                    && (klass_reads.contains(id) || Self::is_array_type_usage(type_info))
            })
            .collect();
        if replace.is_empty() {
            return method;
        }
        let mut count = 0i32;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(type_info) = replace.get(id)
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.as_ref() == "call.unknown")
                {
                    let mut next_target = (**target).clone();
                    next_target.ty = type_info.ty.clone();
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(next_target),
                            value: type_info.clone(),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    count += 1;
                    changed = true;
                    continue;
                }
                statements.push(statement.clone());
            }
            if changed {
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
        *folded += count;
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `IsArrayTypeUsage`（842–846）。
    fn is_array_type_usage(type_info: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &type_info.kind else {
            return false;
        };
        name.ends_with("[]")
            || (name.contains("[]") && name.starts_with("metadata.type"))
            || matches!(&type_info.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if ManagedArrayType::rank_of_name(&key.name) >= 1)
    }

    // ------------------------------------------------------------------
    // IsClassInit（4150–4178）/ IsMethodMetadataArgument / IsStackPointerArgument
    // ------------------------------------------------------------------

    fn is_class_init(
        statement: &SemanticStatement,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> bool {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "call.unknown" | "call.indirect") || arguments.is_empty() {
            return false;
        }
        if Self::try_type_name(&Arc::new(arguments[0].clone()), definitions, type_locals).is_none()
        {
            return false;
        }
        arguments[1..].iter().all(|argument| {
            let arc = Arc::new(argument.clone());
            Self::try_type_name(&arc, definitions, type_locals).is_none()
                && !Self::is_method_metadata_argument(&arc, definitions)
                && !Self::is_stack_pointer_argument(&arc, definitions)
        })
    }

    /// C# `IsMethodMetadataArgument`（4180–4184）。
    fn is_method_metadata_argument(
        argument: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let derefed = SemanticDefinitions::deref(argument, definitions);
        matches!(&derefed.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.method:"))
    }

    /// C# `IsStackPointerArgument`（4186–4191）。
    /// NOTE(port): `FullySharedValueFolding.IsDynamicStackAllocation` 在
    /// Rust 侧签名为 `(expression: &SemanticExpression)`（无 definitions），
    /// 当前实现恒 false（F7 跨族约定，见其文件头），照同签名调用。
    fn is_stack_pointer_argument(
        argument: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let derefed = SemanticDefinitions::deref(argument, definitions);
        FramePointerAddressFolding::is_frame_address(&derefed)
            || AddressForm::of(argument, definitions).is_frame()
            || FullySharedValueFolding::is_dynamic_stack_allocation(argument)
    }

    // ------------------------------------------------------------------
    // TryArrayNew / IsUnusedArrayNew / ArrayNewTarget / TrySzArrayElement /
    // IsArrayLength / IsTypeInfo / IsUnknownCall（4681–4970、5105–5168）
    // ------------------------------------------------------------------

    fn try_array_new(
        value: &Arc<SemanticExpression>,
        target_type: &TypeConstraint,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<Arc<SemanticExpression>> {
        let (call_name, arguments, evidence) = match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "call.unknown" | "call.indirect") => {
                (name.clone(), arguments.clone(), value.evidence.clone())
            }
            _ => return None,
        };
        let _ = call_name;
        let mut target_type_owned: TypeConstraint = target_type.clone();
        // klass 实参自己就写着 `typeof(T[])`：元素类型以它为准。
        if arguments.len() >= 2
            && let Some(array_key) =
                Self::try_type_key(&Arc::new(arguments[0].clone()), definitions, type_locals)
            && ManagedArrayType::rank_of_name(&array_key.name) == 1
        {
            let typed = TypeConstraint::ManagedReference {
                ty: Some(array_key.clone()),
                evidence: evidence.clone(),
            };
            if let Some(literal) = Self::try_sz_array_element(&typed) {
                let replace = match Self::try_sz_array_element(&target_type_owned) {
                    None => true,
                    Some(existing) => {
                        existing.name.is_empty()
                            || existing.name.as_ref() == "Object"
                            || !TypeKey::same_definition(&existing, &literal)
                    }
                };
                if replace {
                    target_type_owned = typed;
                }
            }
        }
        let element = Self::try_sz_array_element(&target_type_owned)?;
        let length: SemanticExpression = if arguments.len() >= 2
            && Self::is_type_info(&Arc::new(arguments[0].clone()), definitions, type_locals)
        {
            arguments[1].clone()
        } else if arguments.len() == 1
            && Self::is_array_length(&Arc::new(arguments[0].clone()), definitions)
        {
            arguments[0].clone()
        } else {
            return None;
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewArray {
                element_type: element,
                length: Arc::new(length),
                extra_lengths: Arc::from(Vec::<SemanticExpression>::new()),
                elements: Arc::from(Vec::<SemanticExpression>::new()),
                raw_byte_elements: Arc::from(Vec::<u8>::new()),
            },
            ty: target_type_owned,
            evidence,
        }))
    }

    /// 不在赋值右边的建数组（主循环 107–129 的表达式重写臂）。
    fn try_in_place_array_new(
        expression: Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        in_place: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind else {
            return expression;
        };
        if arguments.len() < 2
            || !Self::is_array_length(&Arc::new(arguments[1].clone()), definitions)
        {
            return expression;
        }
        let target = TypeConstraint::unknown(expression.evidence.clone());
        match Self::try_array_new(&expression, &target, definitions, type_locals) {
            Some(created) => {
                *in_place += 1;
                created
            }
            None => expression,
        }
    }

    /// C# `IsUnusedArrayNew`（4685–4695）。
    fn is_unused_array_new(
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "call.unknown" | "call.indirect") || arguments.len() < 2 {
            return false;
        }
        if !Self::is_type_info(&Arc::new(arguments[0].clone()), definitions, type_locals) {
            return false;
        }
        let derefed = SemanticDefinitions::deref(&Arc::new(arguments[1].clone()), definitions);
        matches!(SemanticConstants::try_int64(&derefed), Some(length) if (0..=65536).contains(&length))
    }

    /// C# `ArrayNewTarget`（4702–4715）。
    fn array_new_target(
        target: &Arc<SemanticExpression>,
        array_types: &IndexMap<i32, TypeConstraint>,
    ) -> TypeConstraint {
        if Self::try_sz_array_element(&target.ty).is_some() {
            return target.ty.clone();
        }
        if let SemanticExpressionKind::Local { id, .. } = &target.kind
            && let Some(inferred) = array_types.get(id)
        {
            return inferred.clone();
        }
        target.ty.clone()
    }

    /// C# `ArrayTypesFromCopies`（4717–4768）。
    fn array_types_from_copies(method: &SemanticMethod) -> IndexMap<i32, TypeConstraint> {
        let mut found: IndexMap<i32, Option<TypeConstraint>> = IndexMap::new();
        let mut copies: Vec<(i32, i32)> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if Self::try_sz_array_element(&target.ty).is_some()
                            && matches!(&value.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind
                            && let SemanticExpressionKind::Local { id: dest_id, .. } = &target.kind
                        {
                            Self::mark_array_type(&mut found, *source_id, target.ty.clone());
                            let _ = dest_id;
                        }
                    }
                    SemanticStatementKind::Return {
                        value: Some(returned),
                    } if Self::try_sz_array_element(&method.return_type).is_some()
                        && matches!(&returned.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &returned.kind {
                            Self::mark_array_type(&mut found, *id, method.return_type.clone());
                        }
                    }
                    _ => {}
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local {
                        id: destination, ..
                    } = &target.kind
                    && let SemanticExpressionKind::Local { id: copied, .. } = &value.kind
                {
                    copies.push((*destination, *copied));
                }
                for call in Self::calls_in_statement(statement) {
                    Self::mark_params_array(&mut found, &call);
                }
            }
        }
        loop {
            let mut changed = false;
            for (destination, source) in &copies {
                changed |= Self::propagate_array_type(&mut found, *source, *destination);
                changed |= Self::propagate_array_type(&mut found, *destination, *source);
            }
            if !changed {
                break;
            }
        }
        found
            .into_iter()
            .filter_map(|(id, ty)| ty.map(|ty| (id, ty)))
            .collect()
    }

    /// C# `ArrayTypesFromElementStores`（4644–4679）。
    fn array_types_from_element_stores(
        method: &SemanticMethod,
        existing: IndexMap<i32, TypeConstraint>,
    ) -> IndexMap<i32, TypeConstraint> {
        let mut found: IndexMap<i32, Option<TypeConstraint>> = existing
            .into_iter()
            .map(|(id, ty)| (id, Some(ty)))
            .collect();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                else {
                    continue;
                };
                if !matches!(name.as_ref(), "store.unknown" | "store.compound")
                    || arguments.len() < 3
                {
                    continue;
                }
                let Some(offset) = SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                else {
                    continue;
                };
                if offset < 32 {
                    continue;
                }
                let TypeConstraint::ManagedValue { ty: element, .. } = &arguments[0].ty else {
                    continue;
                };
                let destination: &SemanticExpression =
                    if name.as_ref() == "store.compound" && arguments.len() >= 4 {
                        &arguments[2]
                    } else {
                        &arguments[1]
                    };
                let SemanticExpressionKind::Local { id, .. } = &destination.kind else {
                    continue;
                };
                let mut array_name = element.name.to_string();
                array_name.push_str("[]");
                let mut array_key = element.clone();
                array_key.name = Arc::from(array_name);
                let array_type = TypeConstraint::ManagedReference {
                    ty: Some(array_key),
                    evidence: statement.evidence.clone(),
                };
                Self::mark_array_type(&mut found, *id, array_type);
            }
        }
        found
            .into_iter()
            .filter_map(|(id, ty)| ty.map(|ty| (id, ty)))
            .collect()
    }

    /// C# `PropagateArrayType`（4774–4797）。
    fn propagate_array_type(
        found: &mut IndexMap<i32, Option<TypeConstraint>>,
        from: i32,
        to: i32,
    ) -> bool {
        let Some(Some(ty)) = found.get(&from).cloned() else {
            return false;
        };
        match found.get(&to) {
            None => {
                found.insert(to, Some(ty));
                true
            }
            Some(None) => false,
            Some(Some(existing)) => {
                if TypeConstraintShape::same(Some(existing), Some(&ty)) {
                    false
                } else {
                    found.insert(to, None);
                    true
                }
            }
        }
    }

    /// C# `MarkArrayType`（4799–4816）。
    fn mark_array_type(
        found: &mut IndexMap<i32, Option<TypeConstraint>>,
        id: i32,
        ty: TypeConstraint,
    ) {
        match found.get(&id) {
            None => {
                found.insert(id, Some(ty));
            }
            Some(None) => {}
            Some(Some(existing)) => {
                if !TypeConstraintShape::same(Some(existing), Some(&ty)) {
                    found.insert(id, None);
                }
            }
        }
    }

    /// C# `MarkParamsArray`（4823–4848）。
    fn mark_params_array(
        found: &mut IndexMap<i32, Option<TypeConstraint>>,
        call: &Arc<SemanticExpression>,
    ) {
        let SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } = &call.kind
        else {
            return;
        };
        let packed: Option<&SemanticExpression> = match display_name.as_ref() {
            "Concat" | "Join" if arguments.len() == 1 => Some(&arguments[0]),
            "Format" if arguments.len() == 2 => Some(&arguments[1]),
            _ => None,
        };
        let Some(packed_expr) = packed else {
            return;
        };
        let SemanticExpressionKind::Local { id, .. } = &packed_expr.kind else {
            return;
        };
        Self::mark_array_type(
            found,
            *id,
            TypeConstraint::ManagedReference {
                ty: Some(TypeKey::new("System.Private.CoreLib", "System", "Object[]")),
                evidence: packed_expr.ty.evidence().clone(),
            },
        );
    }

    /// C# `Calls`（4850–4859）：语句里全部 `Call` 节点。
    fn calls_in_statement(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        SemanticExpressionWalk::all_statement(statement)
            .into_iter()
            .filter(|node| matches!(node.kind, SemanticExpressionKind::Call { .. }))
            .collect()
    }

    /// C# `IsArrayLength`（5109–5121）。
    fn is_array_length(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        if matches!(current.ty, TypeConstraint::Integer { width, .. } if width <= 32) {
            return true;
        }
        matches!(SemanticConstants::try_int64(&current), Some(length) if (0..=65536).contains(&length))
    }

    /// C# `IsTypeInfo`（5123–5137）。
    fn is_type_info(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> bool {
        if Self::try_type_name(expression, definitions, type_locals).is_some() {
            return true;
        }
        let derefed = SemanticDefinitions::deref(expression, definitions);
        matches!(&derefed.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.type:") || name.starts_with("metadata.candidate:"))
    }

    /// C# `TrySzArrayElement`（5139–5151）。
    fn try_sz_array_element(ty: &TypeConstraint) -> Option<TypeKey> {
        let TypeConstraint::ManagedReference {
            ty: Some(array), ..
        } = ty
        else {
            return None;
        };
        if !array.name.ends_with("[]") || array.name.len() <= 2 {
            return None;
        }
        let mut element = array.clone();
        element.name = Arc::from(&array.name[..array.name.len() - 2]);
        Some(element)
    }

    // ------------------------------------------------------------------
    // TryTypeName / TryTypeNameDirect / PeelTypeCoercion / PeelKlassLoad /
    // PeelConversions / TryTypeKey / CollectTypeInfoLocals（3965–4023、
    // 5401–5531、5824–5863）
    // ------------------------------------------------------------------

    /// C# `TryTypeName`（5480–5505）。
    pub(crate) fn try_type_name(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<String> {
        let mut current = Self::peel_type_coercion(expression, definitions);
        for _ in 0..4 {
            if let Some(name) = Self::try_type_name_direct(&current, definitions, type_locals) {
                return Some(name);
            }
            let peeled = Self::peel_klass_load(&current, definitions);
            let peeled = Self::peel_type_coercion(&peeled, definitions);
            if Arc::ptr_eq(&peeled, &current) {
                break;
            }
            current = peeled;
        }
        None
    }

    /// C# `TryTypeNameDirect`（5507–5528）。
    fn try_type_name_direct(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<String> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(name) = type_locals.get(id)
        {
            return Some((*name).to_string());
        }
        let current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(name) = type_locals.get(id)
        {
            return Some((*name).to_string());
        }
        let peeled = Self::peel_type_coercion(&current, definitions);
        Self::try_parse_type_info_name(&peeled)
    }

    fn try_parse_type_info_name(expression: &Arc<SemanticExpression>) -> Option<String> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return None;
        };
        try_parse_type_usage_name(name).map(|(_, full_name)| full_name)
    }

    /// C# `PeelTypeCoercion`（5448–5473）。
    fn peel_type_coercion(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let mut current = Self::peel_conversions(&derefed);
        for _ in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "as" | "cast" | "conv") =>
                {
                    let derefed = SemanticDefinitions::deref(operand, definitions);
                    current = Self::peel_conversions(&derefed);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "abi.return_cast" | "castclass" | "isinst" | "unbox"
                ) && !arguments.is_empty() =>
                {
                    let derefed =
                        SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
                    current = Self::peel_conversions(&derefed);
                }
                _ => return current,
            }
        }
        current
    }

    /// C# `PeelKlassLoad`（5824–5848）。
    fn peel_klass_load(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let mut current = Self::peel_conversions(&derefed);
        for _ in 0..3 {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
            else {
                break;
            };
            if !matches!(
                name.as_ref(),
                "load.unknown" | "load.compound" | "load.compound_part"
            ) || arguments.is_empty()
            {
                break;
            }
            if arguments.len() >= 2 && SemanticConstants::try_int64(&arguments[1]) != Some(0) {
                break;
            }
            let first = Arc::new(arguments[0].clone());
            let derefed = SemanticDefinitions::deref(&first, definitions);
            current = Self::peel_conversions(&derefed);
        }
        Self::peel_conversions(&current)
    }

    /// C# `PeelConversions`（5850–5863）。
    pub(crate) fn peel_conversions(
        expression: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..4 {
            match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => {
                    current = operand.clone();
                }
                _ => return current,
            }
        }
        current
    }

    /// C# `TryTypeKey`（3965–4023）。
    pub(crate) fn try_type_key(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<TypeKey> {
        let peeled = Self::peel_klass_load(expression, definitions);
        let full_name = Self::try_type_name(&peeled, definitions, type_locals)
            .or_else(|| Self::try_type_name(expression, definitions, type_locals))?;
        let mut assembly = String::new();
        let derefed = SemanticDefinitions::deref(&peeled, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &derefed.kind
            && let Some((parsed_assembly, _)) = try_parse_type_usage_name(name)
        {
            assembly = parsed_assembly;
        }
        let mut key = type_key_from_full_name(&assembly, &full_name)?;
        // 名字串只有全名，泛型实参不在里面；值本身的类型上带着完整的键。
        let constructed = |ty: &TypeConstraint| -> Option<TypeKey> {
            match ty {
                TypeConstraint::ManagedReference { ty: Some(full), .. }
                | TypeConstraint::ManagedValue { ty: full, .. }
                    if full.is_constructed() =>
                {
                    Some(full.clone())
                }
                _ => None,
            }
        };
        for candidate in [
            constructed(&derefed.ty),
            constructed(&peeled.ty),
            constructed(&expression.ty),
        ]
        .into_iter()
        .flatten()
        {
            if candidate.full_name() == key.full_name()
                || TypeKey::same_definition(&candidate, &key)
                || CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                    &candidate.full_name(),
                    &key.full_name(),
                )
            {
                key = candidate;
                break;
            }
        }
        Some(key)
    }

    /// C# `CollectTypeInfoLocals`（5405–5432）。
    fn collect_type_info_locals(method: &SemanticMethod, definitions: &Definitions) -> TypeLocals {
        let mut names: IndexMap<i32, HashSet<String>> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                let peeled = Self::peel_type_coercion(value, definitions);
                let Some(name) = Self::try_parse_type_info_name(&peeled) else {
                    continue;
                };
                names.entry(*id).or_default().insert(name);
            }
        }
        names
            .into_iter()
            .filter_map(|(id, set)| {
                if set.len() == 1 {
                    set.into_iter()
                        .next()
                        .map(|name| (id, Arc::from(name.as_str())))
                } else {
                    None
                }
            })
            .collect()
    }

    // ------------------------------------------------------------------
    // FoldInlinedIsInstSealed（991–1022）+ RewriteIsInst 的 sealed/lane 臂
    // （3366–3527）、TryIsInstSealed（3892–3926）、TryKlassTypeCompare
    // （3928–3963）、IsKlassLoad（4025–4047）、TryAsPointerLane（4054–4091）
    // ------------------------------------------------------------------

    fn fold_inlined_is_inst_sealed(
        method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
        type_locals: &TypeLocals,
        folded: &mut i32,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::rewrite_is_inst_statement(
                    statement,
                    &definitions,
                    type_locals,
                    layout,
                    folded,
                );
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn rewrite_is_inst_statement(
        statement: &SemanticStatement,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        layout: Option<&dyn IStaticFieldLookup>,
        folded: &mut i32,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite_is_inst_expr(
                        value,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite_is_inst_expr(
                        value,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite_is_inst_expr(
                        value,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    )),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite_is_inst_expr(
                        value,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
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
                    condition: Self::rewrite_is_inst_expr(
                        condition,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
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
                    arguments: Self::rewrite_is_inst_arguments(
                        arguments,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_is_inst_arguments(
        arguments: &Arc<[SemanticExpression]>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        layout: Option<&dyn IStaticFieldLookup>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }
        let mut changed = false;
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        for argument in arguments.iter() {
            let next = Self::rewrite_is_inst_expr(
                &Arc::new(argument.clone()),
                definitions,
                type_locals,
                layout,
                folded,
            );
            if !Arc::ptr_eq(&next, &Arc::new(argument.clone())) && *next != *argument {
                changed = true;
            }
            builder.push((*next).clone());
        }
        if changed {
            Arc::from(builder)
        } else {
            arguments.clone()
        }
    }

    /// C# `RewriteIsInst(expression)`（3435–3527）：先认整条 HasParentUnsafe
    /// （头检），下钻子式，再认 sealed select / HasParentUnsafe 复检 / as-lane。
    fn rewrite_is_inst_expr(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        layout: Option<&dyn IStaticFieldLookup>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        // 先认整条 HasParentUnsafe（`depth && slot` / `depth || !slot`）：
        // 子式里的深度读可能已经丢成 default / 多写局部，必须在下钻之前看父式。
        if let Some(early_test) =
            Self::try_has_parent_unsafe_boolean(expression, definitions, type_locals, layout)
        {
            *folded += 1;
            return early_test;
        }
        let rewritten: Arc<SemanticExpression> = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite_is_inst_expr(
                        left,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
                    right: Self::rewrite_is_inst_expr(
                        right,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite_is_inst_expr(
                        operand,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Call {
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
                generic_arguments_proven,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver.as_ref().map(|r| {
                        Self::rewrite_is_inst_expr(r, definitions, type_locals, layout, folded)
                    }),
                    arguments: Self::rewrite_is_inst_arguments(
                        arguments,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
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
            }),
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
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Self::rewrite_is_inst_arguments(
                        arguments,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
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
            }),
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: Some(Self::rewrite_is_inst_expr(
                        receiver,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    )),
                    is_static: *is_static,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: Self::rewrite_is_inst_expr(
                        array,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
                    index: Self::rewrite_is_inst_expr(
                        index,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
                    second: second.as_ref().map(|s| {
                        Self::rewrite_is_inst_expr(s, definitions, type_locals, layout, folded)
                    }),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Self::rewrite_is_inst_arguments(
                        arguments,
                        definitions,
                        type_locals,
                        layout,
                        folded,
                    ),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression.clone(),
        };
        if let Some((obj, ty)) = Self::try_is_inst_sealed(&rewritten, definitions, type_locals) {
            *folded += 1;
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("as"),
                    operand: obj.clone(),
                },
                ty: TypeConstraint::ManagedReference {
                    ty: Some(ty),
                    evidence: rewritten.evidence.clone(),
                },
                evidence: rewritten.evidence.union(&obj.evidence),
            });
        }
        if let Some(is_test) =
            Self::try_has_parent_unsafe_boolean(&rewritten, definitions, type_locals, layout)
        {
            *folded += 1;
            return is_test;
        }
        if let Some(as_expr) = Self::try_as_pointer_lane(&rewritten) {
            *folded += 1;
            return as_expr;
        }
        rewritten
    }

    /// C# `TryIsInstSealed`（3892–3926）。
    fn try_is_inst_sealed(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        let test = Self::peel_conversions(&Arc::new(arguments[0].clone()));
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &test.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
            return None;
        }
        let (obj, ty) = Self::try_klass_type_compare(left, right, definitions, type_locals)?;
        let equal = matches!(operator.as_ref(), "==" | "eq");
        let (matched, missed) = if equal {
            (&arguments[1], &arguments[2])
        } else {
            (&arguments[2], &arguments[1])
        };
        if Self::is_null(&Arc::new(missed.clone()))
            && Self::same_object(&Arc::new(matched.clone()), &obj, definitions)
        {
            Some((obj, ty))
        } else {
            None
        }
    }

    /// C# `TryKlassTypeCompare`（3928–3963）。
    fn try_klass_type_compare(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        let left_key = Self::try_type_key(left, definitions, type_locals);
        let right_key = Self::try_type_key(right, definitions, type_locals);
        if left_key.is_some() == right_key.is_some() {
            return None;
        }
        if left_key.is_some() {
            let obj = Self::is_klass_load(right, definitions, type_locals)?;
            return Some((obj, left_key.unwrap()));
        }
        let obj = Self::is_klass_load(left, definitions, type_locals)?;
        Some((obj, right_key.unwrap()))
    }

    /// C# `IsKlassLoad`（4025–4047）。
    fn is_klass_load(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<Arc<SemanticExpression>> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let current = Self::peel_conversions(&derefed);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(
            name.as_ref(),
            "load.unknown" | "load.compound" | "load.compound_part"
        ) || arguments.is_empty()
        {
            return None;
        }
        if arguments.len() >= 2 && SemanticConstants::try_int64(&arguments[1]) != Some(0) {
            return None;
        }
        let obj = Self::peel_conversions(&Arc::new(arguments[0].clone()));
        if Self::try_type_name(&obj, definitions, type_locals).is_some() {
            return None;
        }
        Some(obj)
    }

    /// C# `TryAsPointerLane`（4054–4091）。
    fn try_as_pointer_lane(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.compound_part" | "load.compound") || arguments.is_empty()
        {
            return None;
        }
        if !matches!(
            expression.ty,
            TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
        ) {
            return None;
        }
        if arguments.len() >= 2 && SemanticConstants::try_int64(&arguments[1]) != Some(0) {
            return None;
        }
        let mut receiver = Arc::new(arguments[0].clone());
        for _ in 0..4 {
            if let SemanticExpressionKind::Unary { operator, .. } = &receiver.kind
                && operator.as_ref() == "as"
            {
                return Some(receiver);
            }
            let SemanticExpressionKind::Unary { operator, operand } = &receiver.kind else {
                return None;
            };
            if matches!(operator.as_ref(), "!" | "~" | "as") {
                return None;
            }
            receiver = operand.clone();
        }
        None
    }

    /// C# `IsNull`（6045–6055）。
    fn is_null(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => match value {
                ConstValue::Null => true,
                ConstValue::I64(v) => *v == 0,
                ConstValue::U64(v) => *v == 0,
                ConstValue::I32(v) => *v == 0,
                ConstValue::U32(v) => *v == 0,
                ConstValue::F32(v) => *v == 0.0,
                ConstValue::F64(v) => *v == 0.0,
                ConstValue::Bool(v) => !*v,
                _ => false,
            },
            _ => false,
        }
    }

    // ------------------------------------------------------------------
    // FoldStandaloneIsInst（1032–1085）/ FoldIsInstValue（1087–1132）/
    // TryStandaloneIsInst（5680–5705）/ TryIsInstCall（5777–5822）/
    // IsTwoArgumentIsInst（5724–5757）/ TryTypeKeyFromCall（5759–5775）
    // ------------------------------------------------------------------

    fn fold_standalone_is_inst(
        method: SemanticMethod,
        type_locals: &TypeLocals,
        folded: &mut i32,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if matches!(statement.kind, SemanticStatementKind::Expression { .. }) {
                    statements.push(statement.clone());
                    continue;
                }
                let count_cell = std::cell::Cell::new(0i32);
                let mut next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    let mut delta = count_cell.get();
                    let rewritten =
                        Self::fold_is_inst_value(expression, &definitions, type_locals, &mut delta);
                    count_cell.set(delta);
                    rewritten
                });
                let count = count_cell.get();
                *folded += count;
                if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && let SemanticExpressionKind::Local { .. } = &target.kind
                    && let SemanticExpressionKind::Unary { operator, .. } = &value.kind
                    && matches!(operator.as_ref(), "as" | "cast")
                {
                    let mut new_target = (**target).clone();
                    new_target.ty = value.ty.clone();
                    next = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(new_target),
                            value: value.clone(),
                        },
                        evidence: next.evidence.clone(),
                    };
                }
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `FoldIsInstValue`（1087–1132）。
    fn fold_is_inst_value(
        expression: Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let Some((obj, ty)) = Self::try_standalone_is_inst(&expression, definitions, type_locals)
        else {
            return expression;
        };
        // obj 是顺着局部看穿出来的；是调用时写回持有它的局部，不能把那次调用再抄一份。
        let forwardable = SemanticForwarding::forwardable(&expression, &obj, definitions);
        let obj = RegisterLanes::object_word(&forwardable, &expression.evidence);
        let as_type = TypeConstraint::ManagedReference {
            ty: Some(ty.clone()),
            evidence: expression.evidence.clone(),
        };
        *folded += 1;
        let operator = if SharedGenericUseFolding::is_type_parameter(&ty)
            || expression.runtime_operation() == Some(RuntimeOperation::CastClass)
        {
            "cast"
        } else {
            "as"
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from(operator),
                operand: obj.clone(),
            },
            ty: as_type,
            evidence: expression.evidence.union(&obj.evidence),
        })
    }

    /// C# `TryStandaloneIsInst`（5680–5705）。
    fn try_standalone_is_inst(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind else {
            return None;
        };
        if matches!(
            expression.runtime_operation(),
            Some(
                RuntimeOperation::Box
                    | RuntimeOperation::Unbox
                    | RuntimeOperation::ObjectNew
                    | RuntimeOperation::ArrayNew
                    | RuntimeOperation::ExceptionNew
            )
        ) {
            return None;
        }
        let (obj, _type_name) = Self::try_is_inst_call(expression, definitions, type_locals)?;
        if matches!(
            SemanticDefinitions::deref(&obj, definitions).kind,
            SemanticExpressionKind::Constant { .. }
        ) {
            return None;
        }
        if !Self::is_two_argument_is_inst(expression, &obj, definitions, type_locals) {
            return None;
        }
        let ty = Self::try_type_key_from_call(expression, definitions, type_locals)?;
        if Self::is_primitive(&ty) {
            return None;
        }
        let _ = arguments;
        Some((obj, ty))
    }

    /// C# `IsPrimitive`（5710–5718）。
    pub(crate) fn is_primitive(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System" && PRIMITIVE_NAMES.contains(&ty.name.as_ref())
    }

    /// C# `IsTwoArgumentIsInst`（5724–5757）。
    fn is_two_argument_is_inst(
        call: &Arc<SemanticExpression>,
        obj: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
            return false;
        };
        for argument in arguments.iter() {
            let arc = Arc::new(argument.clone());
            if Self::try_type_name(&arc, definitions, type_locals).is_some() {
                continue;
            }
            if matches!(
                SemanticDefinitions::deref(&arc, definitions).kind,
                SemanticExpressionKind::Unknown { .. }
            ) {
                continue;
            }
            if MethodInfoCallFolding::is_compiler_hidden_method_info_in(
                &arc,
                Some(definitions),
                None,
            ) {
                continue;
            }
            if Self::same_object(&arc, obj, definitions)
                || Self::same_object(&Self::peel_klass_load(&arc, definitions), obj, definitions)
            {
                continue;
            }
            return false;
        }
        true
    }

    /// C# `TryTypeKeyFromCall`（5759–5775）。
    fn try_type_key_from_call(
        call: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
            return None;
        };
        for argument in arguments.iter() {
            if let Some(key) =
                Self::try_type_key(&Arc::new(argument.clone()), definitions, type_locals)
            {
                return Some(key);
            }
        }
        None
    }

    /// C# `TryIsInstCall`（5777–5822）。
    fn try_is_inst_call(
        call: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<(Arc<SemanticExpression>, String)> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
            return None;
        };
        let object_is_direct = matches!(
            call.runtime_operation(),
            Some(RuntimeOperation::IsInst | RuntimeOperation::CastClass)
        );
        let mut found_obj: Option<Arc<SemanticExpression>> = None;
        let mut types = 0i32;
        let mut type_name = String::new();
        for argument in arguments.iter() {
            let arc = Arc::new(argument.clone());
            if let Some(name) = Self::try_type_name(&arc, definitions, type_locals) {
                types += 1;
                type_name = name;
                continue;
            }
            if matches!(
                SemanticDefinitions::deref(&arc, definitions).kind,
                SemanticExpressionKind::Unknown { .. }
            ) {
                continue;
            }
            if MethodInfoCallFolding::is_compiler_hidden_method_info_in(
                &arc,
                Some(definitions),
                None,
            ) {
                continue;
            }
            if found_obj.is_none() {
                found_obj = Some(if object_is_direct {
                    Self::peel_conversions(&SemanticDefinitions::deref(&arc, definitions))
                } else {
                    Self::peel_klass_load(&arc, definitions)
                });
            }
        }
        if types != 1 {
            return None;
        }
        Some((found_obj?, type_name))
    }

    /// C# `TryIsInstValue`（5666–5678）。
    #[allow(dead_code)]
    fn try_is_inst_value(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<(Arc<SemanticExpression>, String)> {
        let current = SemanticDefinitions::deref(expression, definitions);
        Self::try_is_inst_call(&current, definitions, type_locals)
    }

    // ------------------------------------------------------------------
    // CollectAsPairs（1143–1171）/ CollectStoredIsInst（4097–4148）/
    // RememberPair（5615–5625）/ TryLocalId（6022–6043）/ SameObject（6006–6020）
    // ------------------------------------------------------------------

    fn collect_as_pairs(method: &SemanticMethod, pairs: &mut HashSet<(i32, String)>) {
        let definitions = SemanticDefinitions::collect(method);
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::Unary { operator, operand } = &node.kind else {
                        continue;
                    };
                    if !matches!(operator.as_ref(), "as" | "cast") {
                        continue;
                    }
                    let TypeConstraint::ManagedReference { ty: Some(ty), .. } = &node.ty else {
                        continue;
                    };
                    if !ty.full_name().is_empty() {
                        Self::remember_pair(pairs, operand, &ty.full_name(), &definitions);
                    }
                    if !ty.name.is_empty() {
                        Self::remember_pair(pairs, operand, &ty.name.to_string(), &definitions);
                    }
                }
            }
        }
    }

    /// C# `CollectStoredIsInst`（4097–4148）。
    fn collect_stored_is_inst(
        method: &SemanticMethod,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        pairs: &mut HashSet<(i32, String)>,
    ) {
        let mut stored: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                if !matches!(&target.kind, SemanticExpressionKind::Field { .. })
                    || !matches!(target.ty, TypeConstraint::ManagedReference { .. })
                {
                    continue;
                }
                if let Some(id) = Self::try_local_id(value, definitions) {
                    stored.insert(id);
                }
                let derefed = SemanticDefinitions::deref(value, definitions);
                if let Some((direct_obj, direct_type)) =
                    Self::try_is_inst_call(&derefed, definitions, type_locals)
                {
                    Self::remember_pair(pairs, &direct_obj, &direct_type, definitions);
                }
            }
        }
        if stored.is_empty() {
            return;
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                if !stored.contains(id) {
                    continue;
                }
                if let Some((obj, type_name)) =
                    Self::try_is_inst_call(value, definitions, type_locals)
                {
                    Self::remember_pair(pairs, &obj, &type_name, definitions);
                }
            }
        }
    }

    /// C# `RememberPair`（5615–5625）。
    fn remember_pair(
        pairs: &mut HashSet<(i32, String)>,
        obj: &Arc<SemanticExpression>,
        type_name: &str,
        definitions: &Definitions,
    ) {
        let peeled = Self::peel_klass_load(obj, definitions);
        if let Some(id) = Self::try_local_id(&peeled, definitions) {
            pairs.insert((id, type_name.to_string()));
        }
    }

    /// C# `TryLocalId`（6022–6043）：剥转换后是局部（或单步拷成局部）时给出 id。
    fn try_local_id(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<i32> {
        let current = Self::peel_conversions(expression);
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            return None;
        };
        if let Some(next) = definitions.get(id)
            && let SemanticExpressionKind::Local { id: copied, .. } = &next.kind
        {
            return Some(*copied);
        }
        Some(*id)
    }

    /// C# `SameObject`（6006–6020）。
    fn same_object(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let left = Self::peel_klass_load(left, definitions);
        let right = Self::peel_klass_load(right, definitions);
        if let (Some(left_id), Some(right_id)) = (
            Self::try_local_id(&left, definitions),
            Self::try_local_id(&right, definitions),
        ) {
            return left_id == right_id;
        }
        left == right
    }

    // ------------------------------------------------------------------
    // ReplaceCastClass（5534–5613）/ IsCastClassPair / IsLeftoverRaiseOfAs /
    // TryCastClassObject（5627–5664）
    // ------------------------------------------------------------------

    fn replace_cast_class(
        method: SemanticMethod,
        pairs: &HashSet<(i32, String)>,
        type_locals: &TypeLocals,
        folded: &mut i32,
    ) -> SemanticMethod {
        if pairs.is_empty() {
            return method;
        }
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Expression { value } = &statement.kind
                    && Self::is_unknown_call(value)
                    && (Self::is_cast_class_pair(value, &definitions, type_locals, pairs)
                        || Self::is_leftover_raise_of_as(value, &definitions, type_locals, pairs))
                {
                    *folded += 1;
                    changed = true;
                    continue;
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { .. } = &target.kind
                    && Self::is_unknown_call(value)
                    && let Some(obj) =
                        Self::try_cast_class_object(value, &definitions, type_locals, pairs)
                {
                    let mut new_target = (**target).clone();
                    let mut cast_value = obj.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind
                    {
                        for argument in arguments.iter() {
                            if let Some(key) = Self::try_type_key(
                                &Arc::new(argument.clone()),
                                &definitions,
                                type_locals,
                            ) {
                                let cast_type = TypeConstraint::ManagedReference {
                                    ty: Some(key.clone()),
                                    evidence: target.evidence.clone(),
                                };
                                new_target.ty = cast_type.clone();
                                let needs_cast = !(matches!(&obj.ty, TypeConstraint::ManagedReference { ty: Some(existing), .. }
                                    if TypeKey::same_definition(existing, &key)));
                                if needs_cast {
                                    cast_value = Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::Unary {
                                            operator: Arc::from("cast"),
                                            operand: obj.clone(),
                                        },
                                        ty: cast_type,
                                        evidence: statement.evidence.clone(),
                                    });
                                }
                                break;
                            }
                        }
                    }
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(new_target),
                            value: cast_value,
                        },
                        evidence: statement.evidence.clone(),
                    });
                    *folded += 1;
                    changed = true;
                    continue;
                }
                statements.push(statement.clone());
            }
            if changed {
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `IsUnknownCall`（5153–5168）。
    fn is_unknown_call(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "call.unknown" | "call.indirect"))
    }

    /// C# `IsCastClassPair`（5627–5632）。
    fn is_cast_class_pair(
        call: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        pairs: &HashSet<(i32, String)>,
    ) -> bool {
        Self::try_cast_class_object(call, definitions, type_locals, pairs).is_some()
    }

    /// C# `IsLeftoverRaiseOfAs`（5638–5646）。
    fn is_leftover_raise_of_as(
        call: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        pairs: &HashSet<(i32, String)>,
    ) -> bool {
        if !matches!(
            call.runtime_operation(),
            Some(RuntimeOperation::CastClass | RuntimeOperation::Throw)
        ) {
            return false;
        }
        let Some((obj, type_name)) = Self::try_is_inst_call(call, definitions, type_locals) else {
            return false;
        };
        let Some(id) = Self::try_local_id(&obj, definitions) else {
            return false;
        };
        pairs.contains(&(id, type_name))
    }

    /// C# `TryCastClassObject`（5648–5664）。
    fn try_cast_class_object(
        call: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        pairs: &HashSet<(i32, String)>,
    ) -> Option<Arc<SemanticExpression>> {
        let (obj, type_name) = Self::try_is_inst_call(call, definitions, type_locals)?;
        let id = Self::try_local_id(&obj, definitions)?;
        if pairs.contains(&(id, type_name)) {
            Some(obj)
        } else {
            None
        }
    }

    // ------------------------------------------------------------------
    // RewriteAssignableBitTests（5870–6043）
    // ------------------------------------------------------------------

    fn rewrite_assignable_bit_tests(method: SemanticMethod, folded: &mut i32) -> SemanticMethod {
        let mut as_locals: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(&value.kind, SemanticExpressionKind::Unary { operator, .. }
                        if operator.as_ref() == "as")
                {
                    as_locals.insert(*id);
                }
            }
        }
        if as_locals.is_empty() {
            return method;
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next =
                    Self::rewrite_assignable_bit_test_statement(statement, &as_locals, folded);
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn rewrite_assignable_bit_test_statement(
        statement: &SemanticStatement,
        as_locals: &HashSet<i32>,
        folded: &mut i32,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::rewrite_assignable_bit_test(condition, as_locals, folded),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite_assignable_bit_test(value, as_locals, folded),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite_assignable_bit_test(value, as_locals, folded)),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_assignable_bit_test(
        expression: &Arc<SemanticExpression>,
        as_locals: &HashSet<i32>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "==" | "!=")
        {
            let matched = Self::try_low_bit_of_as(left, as_locals)
                .filter(|_| Self::is_integer_zero(right))
                .or_else(|| {
                    Self::try_low_bit_of_as(right, as_locals)
                        .filter(|_| Self::is_integer_zero(left))
                });
            if let Some(local) = matched {
                *folded += 1;
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: Arc::new(local),
                        right: Arc::new(SemanticExpression::constant(
                            ConstValue::I64(0),
                            right.ty.clone(),
                            expression.evidence.clone(),
                        )),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite_assignable_bit_test(left, as_locals, folded),
                    right: Self::rewrite_assignable_bit_test(right, as_locals, folded),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite_assignable_bit_test(operand, as_locals, folded),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression.clone(),
        }
    }

    /// C# `TryLowBitOfAs`（5974–5998）。
    fn try_low_bit_of_as(
        expression: &Arc<SemanticExpression>,
        as_locals: &HashSet<i32>,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        if let SemanticExpressionKind::Local { id, .. } = &left.kind
            && as_locals.contains(id)
            && Self::is_integer_one(right)
        {
            return Some((**left).clone());
        }
        if let SemanticExpressionKind::Local { id, .. } = &right.kind
            && as_locals.contains(id)
            && Self::is_integer_one(left)
        {
            return Some((**right).clone());
        }
        None
    }

    fn is_integer_zero(expression: &Arc<SemanticExpression>) -> bool {
        SemanticConstants::try_int64(expression) == Some(0)
    }

    fn is_integer_one(expression: &Arc<SemanticExpression>) -> bool {
        SemanticConstants::try_int64(expression) == Some(1)
    }

    // ------------------------------------------------------------------
    // RectangularAllocations（4977–5057）
    // ------------------------------------------------------------------

    /// C# `RectangularAllocations`（4977–5057）。
    pub fn rectangular_allocations(method: SemanticMethod) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let empty_locals: TypeLocals = IndexMap::new();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let predecessors = Self::predecessor_map(&method);
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind else {
                    continue;
                };
                if value.runtime_operation() != Some(RuntimeOperation::ArrayNew)
                    || arguments.len() < 2
                {
                    continue;
                }
                let klass = Arc::new(arguments[0].clone());
                let dims = Arc::new(arguments[1].clone());
                let Some(array_key) = Self::try_type_key(&klass, &definitions, &empty_locals)
                else {
                    continue;
                };
                let rank = ManagedArrayType::rank_of_name(&array_key.name);
                if rank < 2 {
                    continue;
                }
                let Some(start) = FrameAddressSlotFolding::frame_offset(&dims, &definitions, 0)
                else {
                    continue;
                };
                let array_type = TypeConstraint::ManagedReference {
                    ty: Some(array_key),
                    evidence: value.evidence.clone(),
                };
                let mut lengths: Vec<Option<Arc<SemanticExpression>>> = vec![None; rank as usize];
                // 写 dims 和调用之间常隔着类初始化的守卫：顺着唯一前驱往前找。
                let mut walking = block.clone();
                let mut position = index;
                for _ in 0..8 {
                    if lengths.iter().all(|length| length.is_some()) {
                        break;
                    }
                    for earlier in (0..position).rev() {
                        let SemanticStatementKind::StoreIntrinsic {
                            name,
                            arguments: store_arguments,
                            ..
                        } = &walking.statements[earlier].kind
                        else {
                            continue;
                        };
                        for (cell_value, at) in
                            Self::stored_cells(name, store_arguments, &definitions)
                        {
                            if (at - start) % 8 == 0 {
                                let dimension = (at - start) / 8;
                                if dimension >= 0 && (dimension as usize) < rank as usize {
                                    let slot = &mut lengths[dimension as usize];
                                    if slot.is_none() {
                                        *slot = Some(cell_value);
                                    }
                                }
                            }
                        }
                    }
                    let Some(sources) = predecessors.get(&walking.id) else {
                        break;
                    };
                    if sources.len() != 1 {
                        break;
                    }
                    let only = sources[0].clone();
                    walking = only;
                    position = walking.statements.len();
                }
                if lengths.iter().any(|length| length.is_none()) {
                    continue;
                }
                let Some(element_constraint) = ManagedArrayType::try_element(&array_type) else {
                    continue;
                };
                let Some(element_key) = ManagedArrayType::key_of(&element_constraint) else {
                    continue;
                };
                let first_length = lengths[0].clone().unwrap();
                let extra: Vec<SemanticExpression> = lengths[1..]
                    .iter()
                    .map(|length| (*length.clone().unwrap()).clone())
                    .collect();
                let created = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewArray {
                        element_type: element_key,
                        length: first_length,
                        extra_lengths: Arc::from(extra),
                        elements: Arc::from(Vec::<SemanticExpression>::new()),
                        raw_byte_elements: Arc::from(Vec::<u8>::new()),
                    },
                    ty: array_type,
                    evidence: value.evidence.clone(),
                });
                let source = rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone());
                let mut statements: Vec<SemanticStatement> = source.statements.to_vec();
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: created,
                    },
                    evidence: statement.evidence.clone(),
                };
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        source.exception_successors.clone(),
                    ),
                );
            }
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `PredecessorMap`（5059–5076）。
    fn predecessor_map(method: &SemanticMethod) -> IndexMap<i32, Vec<SemanticBlock>> {
        let mut map: IndexMap<i32, Vec<SemanticBlock>> = IndexMap::new();
        for block in &method.blocks {
            let mut successors = SemanticReachability::successors(block);
            successors.sort_unstable();
            successors.dedup();
            for successor in successors {
                map.entry(successor).or_default().push(block.clone());
            }
        }
        map
    }

    /// C# `StoredCells`（5079–5095）。
    fn stored_cells(
        name: &Arc<str>,
        arguments: &Arc<[SemanticExpression]>,
        definitions: &Definitions,
    ) -> Vec<(Arc<SemanticExpression>, i64)> {
        let mut cells = Vec::new();
        if name.as_ref() == "store.unknown" && arguments.len() >= 2 {
            let displacement: Option<&SemanticExpression> = if arguments.len() == 3 {
                Some(&arguments[2])
            } else {
                None
            };
            if let Some(at) = Self::stored_at(&arguments[1], displacement, definitions) {
                cells.push((Arc::new(arguments[0].clone()), at));
            }
        } else if name.as_ref() == "store.compound" && arguments.len() >= 3 {
            let displacement: Option<&SemanticExpression> = if arguments.len() == 4 {
                Some(&arguments[3])
            } else {
                None
            };
            if let Some(at) = Self::stored_at(&arguments[2], displacement, definitions) {
                cells.push((Arc::new(arguments[0].clone()), at));
                cells.push((Arc::new(arguments[1].clone()), at + 8));
            }
        }
        cells
    }

    /// C# `StoredAt`（5097–5103）。
    fn stored_at(
        address: &SemanticExpression,
        displacement: Option<&SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<i64> {
        let offset = match displacement {
            None => 0,
            Some(displacement) => SemanticConstants::try_int64(displacement)?,
        };
        FrameAddressSlotFolding::frame_offset(address, definitions, 0).map(|base| base + offset)
    }

    // ------------------------------------------------------------------
    // HasParentUnsafe 簇（684–707 入口、2516–2555、3536–3886）：
    // TryHasParentUnsafeBoolean / TryHasParentUnsafePair /
    // FinishHasParentPair / TryResolveTypeKey / MentionsTypeDepth /
    // TypeIsTest / TypeIsNotTest / TryHierarchyObject / TryDepthPredicate /
    // TryHierarchyPredicate / PeelDefined / TryTypeKeyFromTypeName /
    // TryTypeKeyFromFullName / NamesMatch，及 FoldHasParentUnsafeExpressions。
    // ------------------------------------------------------------------

    /// C# `TryFoldHasParentUnsafe`（684–691）。
    pub fn try_fold_has_parent_unsafe(
        expression: &Arc<SemanticExpression>,
        method: &SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let definitions = SemanticDefinitions::collect(method);
        let type_locals = Self::collect_type_info_locals(method, &definitions);
        Self::try_has_parent_unsafe_boolean(expression, &definitions, &type_locals, layout)
    }

    /// C# `HasParentUnsafeFolder`（697–707）：全方法的定义表与 TypeInfo 局部
    /// 只算一次，返回逐个表达式试折的闭包。Rust 侧以 `(definitions, typeLocals)`
    /// 对呈现（调用方持有一次计算的结果），判据与 C# 逐式一致。
    pub fn has_parent_unsafe_folder<'a>(
        definitions: &'a Definitions,
        type_locals: &'a TypeLocals,
        layout: Option<&'a dyn IStaticFieldLookup>,
    ) -> impl Fn(&Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> + 'a {
        move |expression| {
            Self::try_has_parent_unsafe_boolean(expression, definitions, type_locals, layout)
        }
    }

    /// C# `FoldHasParentUnsafeExpressions`（2516–2555）。
    fn fold_has_parent_unsafe_expressions(
        method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
        type_locals: &TypeLocals,
        folded: &mut i32,
    ) -> SemanticMethod {
        if layout.is_none_or(|layout| {
            layout.type_hierarchy_displacement().is_none()
                || layout.type_hierarchy_depth_displacement().is_none()
                || layout.pointer_size().is_none_or(|size| size <= 0)
        }) {
            return method;
        }
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::rewrite_is_inst_statement(
                    statement,
                    &definitions,
                    type_locals,
                    layout,
                    folded,
                );
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `TryHasParentUnsafeBoolean`（3536–3605）。内联 `HasParentUnsafe` 的
    /// 布尔形：`depth(obj) >= depth(T) && hierarchy[T.depth-1] == T` → `o is T`。
    fn try_has_parent_unsafe_boolean(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        layout: Option<&dyn IStaticFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let hierarchy = layout.and_then(|l| l.type_hierarchy_displacement())?;
        let depth = layout.and_then(|l| l.type_hierarchy_depth_displacement())?;
        let pointer_size = layout.and_then(|l| l.pointer_size())?;
        if pointer_size <= 0 {
            return None;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "&&" | "&" | "and" | "||" | "|" | "or")
        {
            let conjunction = matches!(operator.as_ref(), "&&" | "&" | "and");
            if let Some((obj, ty, is_match)) = Self::try_has_parent_unsafe_pair(
                left,
                right,
                conjunction,
                definitions,
                type_locals,
                depth,
                hierarchy,
                pointer_size,
            ) {
                return Some(if is_match {
                    Self::type_is_test(&obj, &ty, &expression.evidence)
                } else {
                    Self::type_is_not_test(&obj, &ty, &expression.evidence)
                });
            }
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        let test = Arc::new(arguments[0].clone());
        let when_true = Arc::new(arguments[1].clone());
        let when_false = Arc::new(arguments[2].clone());
        let (obj, type_name, deep_is_true) =
            Self::try_depth_predicate(&test, definitions, type_locals, depth)?;
        let ty =
            Self::try_type_key_from_type_name(&test, definitions, type_locals, depth, &type_name)?;
        if Self::is_primitive(&ty) {
            return None;
        }
        if deep_is_true
            && let Some((select_obj, select_type, eq_is_true)) = Self::try_hierarchy_predicate(
                &when_true,
                definitions,
                type_locals,
                hierarchy,
                pointer_size,
            )
            && eq_is_true
            && type_name == select_type
            && Self::same_object(&obj, &select_obj, definitions)
            && Self::is_zero_constant(&when_false)
        {
            return Some(Self::type_is_test(&obj, &ty, &expression.evidence));
        }
        if !deep_is_true
            && Self::is_zero_constant(&when_true)
            && let Some((select_obj, select_type, eq_is_true)) = Self::try_hierarchy_predicate(
                &when_false,
                definitions,
                type_locals,
                hierarchy,
                pointer_size,
            )
            && eq_is_true
            && type_name == select_type
            && Self::same_object(&obj, &select_obj, definitions)
        {
            return Some(Self::type_is_test(&obj, &ty, &expression.evidence));
        }
        None
    }

    /// C# `TryHasParentUnsafePair`（3611–3664）。
    #[allow(clippy::too_many_arguments)]
    fn try_has_parent_unsafe_pair(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        conjunction: bool,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        depth_offset: i64,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> Option<(Arc<SemanticExpression>, TypeKey, bool)> {
        if let Some((depth_obj, depth_type, deep_enough)) =
            Self::try_depth_predicate(left, definitions, type_locals, depth_offset)
            && let Some((hier_obj, hier_type, equal)) = Self::try_hierarchy_predicate(
                right,
                definitions,
                type_locals,
                hierarchy_offset,
                pointer_size,
            )
            && depth_type == hier_type
            && Self::same_object(&depth_obj, &hier_obj, definitions)
            && let Some(ty) = Self::try_resolve_type_key(
                left,
                right,
                definitions,
                type_locals,
                depth_offset,
                &depth_type,
            )
        {
            let is_match = Self::finish_has_parent_pair(conjunction, deep_enough, equal)?;
            return Some((depth_obj, ty, is_match));
        }
        if let Some((depth_obj, depth_type, deep_enough)) =
            Self::try_depth_predicate(right, definitions, type_locals, depth_offset)
            && let Some((hier_obj, hier_type, equal)) = Self::try_hierarchy_predicate(
                left,
                definitions,
                type_locals,
                hierarchy_offset,
                pointer_size,
            )
            && depth_type == hier_type
            && Self::same_object(&depth_obj, &hier_obj, definitions)
            && let Some(ty) = Self::try_resolve_type_key(
                left,
                right,
                definitions,
                type_locals,
                depth_offset,
                &depth_type,
            )
        {
            let is_match = Self::finish_has_parent_pair(conjunction, deep_enough, equal)?;
            return Some((depth_obj, ty, is_match));
        }
        if let Some((hier_obj, hier_type, equal)) = Self::try_hierarchy_predicate(
            left,
            definitions,
            type_locals,
            hierarchy_offset,
            pointer_size,
        ) && Self::mentions_type_depth(right, definitions, type_locals, depth_offset, &hier_type)
            && let Some(ty) = Self::try_resolve_type_key(
                right,
                left,
                definitions,
                type_locals,
                depth_offset,
                &hier_type,
            )
        {
            let is_match = Self::finish_has_parent_pair(conjunction, conjunction, equal)?;
            return Some((hier_obj, ty, is_match));
        }
        if let Some((hier_obj, hier_type, equal)) = Self::try_hierarchy_predicate(
            right,
            definitions,
            type_locals,
            hierarchy_offset,
            pointer_size,
        ) && Self::mentions_type_depth(left, definitions, type_locals, depth_offset, &hier_type)
            && let Some(ty) = Self::try_resolve_type_key(
                left,
                right,
                definitions,
                type_locals,
                depth_offset,
                &hier_type,
            )
        {
            let is_match = Self::finish_has_parent_pair(conjunction, conjunction, equal)?;
            return Some((hier_obj, ty, is_match));
        }
        None
    }

    /// C# `FinishHasParentPair`（3666–3676）：合取要深度够且槽相等，析取两边皆假。
    fn finish_has_parent_pair(conjunction: bool, depth_ok: bool, equal: bool) -> Option<bool> {
        if conjunction {
            let is_match = depth_ok && equal;
            return is_match.then_some(is_match);
        }
        (!depth_ok && !equal).then_some(false)
    }

    /// C# `TryResolveTypeKey`（3678–3689）。
    fn try_resolve_type_key(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        depth_offset: i64,
        type_name: &str,
    ) -> Option<TypeKey> {
        let ty = Self::try_type_key_from_type_name(
            left,
            definitions,
            type_locals,
            depth_offset,
            type_name,
        )
        .or_else(|| {
            Self::try_type_key_from_type_name(
                right,
                definitions,
                type_locals,
                depth_offset,
                type_name,
            )
        })
        .or_else(|| Self::try_type_key_from_full_name(type_name))?;
        (!Self::is_primitive(&ty)).then_some(ty)
    }

    /// C# `MentionsTypeDepth`（3691–3708）。
    fn mentions_type_depth(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        depth_offset: i64,
        type_name: &str,
    ) -> bool {
        let current = Self::peel_defined(&Self::peel_conversions(expression), definitions);
        let SemanticExpressionKind::Binary { left, right, .. } = &current.kind else {
            return Self::try_offset_load(&current, depth_offset, definitions).is_some_and(
                |basis| {
                    Self::try_type_name(&basis, definitions, type_locals)
                        .is_some_and(|name| name == type_name)
                },
            );
        };
        Self::mentions_type_depth(left, definitions, type_locals, depth_offset, type_name)
            || Self::mentions_type_depth(right, definitions, type_locals, depth_offset, type_name)
    }

    /// C# `TypeIsTest`（3710–3722）。
    fn type_is_test(
        obj: &Arc<SemanticExpression>,
        ty: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Self::type_test(obj, ty, "!=", evidence)
    }

    /// C# `TypeIsNotTest`（3724–3736）。
    fn type_is_not_test(
        obj: &Arc<SemanticExpression>,
        ty: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Self::type_test(obj, ty, "==", evidence)
    }

    fn type_test(
        obj: &Arc<SemanticExpression>,
        ty: &TypeKey,
        operator: &str,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let as_type = TypeConstraint::ManagedReference {
            ty: Some(ty.clone()),
            evidence: evidence.clone(),
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(operator),
                left: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("as"),
                        operand: obj.clone(),
                    },
                    ty: as_type.clone(),
                    evidence: evidence.clone(),
                }),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::Null,
                        written_to_register: false,
                    },
                    ty: as_type,
                    evidence: evidence.clone(),
                }),
            },
            ty: TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: evidence.clone(),
        })
    }

    /// C# `TryHierarchyObject`（3742–3763）：深度 / typeHierarchy 读的基址
    /// 是 `obj->klass`，或 klass 已被剥掉后的对象本身；TypeInfo 侧不算对象。
    pub(crate) fn try_hierarchy_object(
        basis: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(obj) = Self::is_klass_load(basis, definitions, type_locals) {
            return Some(obj);
        }
        if Self::try_type_name(basis, definitions, type_locals).is_some() {
            return None;
        }
        let obj = Self::peel_conversions(&SemanticDefinitions::deref(basis, definitions));
        if matches!(obj.kind, SemanticExpressionKind::Constant { .. })
            || Self::is_integer_zero(&obj)
            || matches!(obj.kind, SemanticExpressionKind::Unknown { .. })
        {
            return None;
        }
        Some(obj)
    }

    /// C# `TryDepthPredicate`（3766–3812）。
    fn try_depth_predicate(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        depth_offset: i64,
    ) -> Option<(Arc<SemanticExpression>, String, bool)> {
        let condition = Self::peel_defined(&Self::peel_conversions(expression), definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(
            operator.as_ref(),
            "<" | ">" | "lt" | "gt" | "<=" | ">=" | "le" | "ge"
        ) {
            return None;
        }
        let left = Self::peel_conversions(left);
        let right = Self::peel_conversions(right);
        let left_basis = Self::try_offset_load(&left, depth_offset, definitions)?;
        let right_basis = Self::try_offset_load(&right, depth_offset, definitions)?;
        let left_type = Self::try_type_name(&left_basis, definitions, type_locals);
        let right_type = Self::try_type_name(&right_basis, definitions, type_locals);
        let (obj, type_name, obj_shallower_is_true) = match (&left_type, &right_type) {
            (Some(left_type), None) => {
                let obj = Self::try_hierarchy_object(&right_basis, definitions, type_locals)?;
                let shallower = matches!(operator.as_ref(), ">" | "gt" | ">=" | "ge");
                (obj, left_type.clone(), shallower)
            }
            (None, Some(right_type)) => {
                let obj = Self::try_hierarchy_object(&left_basis, definitions, type_locals)?;
                let shallower = matches!(operator.as_ref(), "<" | "lt" | "<=" | "le");
                (obj, right_type.clone(), shallower)
            }
            _ => return None,
        };
        Some((obj, type_name, !obj_shallower_is_true))
    }

    /// C# `TryHierarchyPredicate`（3814–3831）。
    fn try_hierarchy_predicate(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> Option<(Arc<SemanticExpression>, String, bool)> {
        let peeled = Self::peel_defined(expression, definitions);
        Self::try_hierarchy_condition(
            &peeled,
            definitions,
            type_locals,
            hierarchy_offset,
            pointer_size,
        )
    }

    /// C# `PeelDefined`（3833–3842）。
    fn peel_defined(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let peeled = Self::peel_conversions(expression);
        if let SemanticExpressionKind::Local { id, .. } = &peeled.kind
            && let Some(definition) = definitions.get(id)
        {
            return Self::peel_conversions(definition);
        }
        peeled
    }

    /// C# `TryTypeKeyFromTypeName`（3844–3867）。
    fn try_type_key_from_type_name(
        hint: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        depth_offset: i64,
        type_name: &str,
    ) -> Option<TypeKey> {
        let peeled = Self::peel_defined(&Self::peel_conversions(hint), definitions);
        if let SemanticExpressionKind::Binary { left, right, .. } = &peeled.kind {
            for side in [left, right] {
                let side = Self::peel_conversions(side);
                if let Some(basis) = Self::try_offset_load(&side, depth_offset, definitions)
                    && let Some(ty) = Self::try_type_key(&basis, definitions, type_locals)
                    && Self::names_match(&ty, type_name)
                {
                    return Some(ty);
                }
            }
        }
        Self::try_type_key_from_full_name(type_name)
    }

    /// C# `TryTypeKeyFromFullName`（3869–3879）：`FactDbVirtualDispatchResolver
    /// .TypeKeyFromFullName("", ..)` 在 Rust 侧即 `type_key_from_full_name`。
    fn try_type_key_from_full_name(type_name: &str) -> Option<TypeKey> {
        type_key_from_full_name("", type_name)
    }

    /// C# `NamesMatch`（3881–3886）。
    fn names_match(ty: &TypeKey, type_name: &str) -> bool {
        let full = format!("{}.{}", ty.namespace, ty.name);
        full.trim_start_matches('.') == type_name.trim_start_matches('.')
            || ty.name.as_ref() == type_name
    }

    // ------------------------------------------------------------------
    // 深度/层级助手：TryDepthTest（1681–1732）/ TryHierarchyTest
    // （1735–1758）/ TryHierarchyCondition（1761–1800）/
    // PeelConditionCode（1806–1830）/ TryOffsetLoad（3194–3215）/
    // ContainsOffsetLoad（3217–3248）/ ContainsNegativePointerLoad
    // （3250–3287）/ TryFindHierarchyObject（3289–3364）。
    // ------------------------------------------------------------------

    /// C# `TryDepthTest`（1681–1732）；条件形参由分支条件给出（C# 取
    /// `branch.Condition` 与真/假块）。
    fn try_depth_test(
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        depth_offset: i64,
    ) -> Option<(Arc<SemanticExpression>, String, i32, i32)> {
        let condition = Self::peel_conversions(condition);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(
            operator.as_ref(),
            "<" | ">" | "lt" | "gt" | "<=" | ">=" | "le" | "ge"
        ) {
            return None;
        }
        let left = Self::peel_conversions(left);
        let right = Self::peel_conversions(right);
        let left_basis = Self::try_offset_load(&left, depth_offset, definitions)?;
        let right_basis = Self::try_offset_load(&right, depth_offset, definitions)?;
        let left_type = Self::try_type_name(&left_basis, definitions, type_locals);
        let right_type = Self::try_type_name(&right_basis, definitions, type_locals);
        let (obj, type_name, obj_shallower_is_true) = match (&left_type, &right_type) {
            (Some(left_type), None) => {
                let obj = Self::try_hierarchy_object(&right_basis, definitions, type_locals)?;
                let shallower = matches!(operator.as_ref(), ">" | "gt" | ">=" | "ge");
                (obj, left_type.clone(), shallower)
            }
            (None, Some(right_type)) => {
                let obj = Self::try_hierarchy_object(&left_basis, definitions, type_locals)?;
                let shallower = matches!(operator.as_ref(), "<" | "lt" | "<=" | "le");
                (obj, right_type.clone(), shallower)
            }
            _ => return None,
        };
        let shallow_block = if obj_shallower_is_true {
            true_block
        } else {
            false_block
        };
        let deep_block = if obj_shallower_is_true {
            false_block
        } else {
            true_block
        };
        Some((obj, type_name, deep_block, shallow_block))
    }

    /// C# `TryHierarchyTest`（1735–1758）。
    fn try_hierarchy_test(
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> Option<(Arc<SemanticExpression>, String, i32, i32)> {
        let (obj, type_name, equal_is_true) = Self::try_hierarchy_condition(
            condition,
            definitions,
            type_locals,
            hierarchy_offset,
            pointer_size,
        )?;
        let mismatch_block = if equal_is_true {
            false_block
        } else {
            true_block
        };
        let equal_block = if equal_is_true {
            true_block
        } else {
            false_block
        };
        Some((obj, type_name, equal_block, mismatch_block))
    }

    /// C# `TryHierarchyCondition`（1761–1800）。
    fn try_hierarchy_condition(
        condition: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> Option<(Arc<SemanticExpression>, String, bool)> {
        let peeled = Self::peel_conversions(condition);
        let condition = Self::peel_condition_code(&peeled, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
            return None;
        }
        let left = Self::peel_conversions(left);
        let right = Self::peel_conversions(right);
        let left_type = Self::try_type_name(&left, definitions, type_locals);
        let right_type = Self::try_type_name(&right, definitions, type_locals);
        if left_type.is_some() == right_type.is_some() {
            return None;
        }
        let (type_name, slot) = match (&left_type, &right_type) {
            (Some(name), None) => (name.clone(), right),
            (None, Some(name)) => (name.clone(), left),
            _ => return None,
        };
        if !Self::contains_offset_load(&slot, hierarchy_offset, definitions, 0)
            || !Self::contains_negative_pointer_load(&slot, pointer_size, definitions, 0)
        {
            return None;
        }
        let obj =
            Self::try_find_hierarchy_object(&slot, hierarchy_offset, definitions, type_locals)?;
        let equal_is_true = matches!(operator.as_ref(), "==" | "eq");
        Some((obj, type_name, equal_is_true))
    }

    /// C# `PeelConditionCode`（1806–1830）：`arm64.condition.eq(nzcv)` 折成比较。
    fn peel_condition_code(
        condition: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &condition.kind
        else {
            return condition.clone();
        };
        if !matches!(name.as_ref(), "arm64.condition.eq" | "arm64.condition.ne")
            || arguments.len() != 1
        {
            return condition.clone();
        }
        let flags = Arc::new(arguments[0].clone());
        let compare = if let SemanticExpressionKind::Local { id, .. } = &flags.kind
            && let Some(definition) = definitions.get(id)
        {
            definition.clone()
        } else {
            flags
        };
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &compare.kind
        else {
            return condition.clone();
        };
        if operator.as_ref() != "compare" {
            return condition.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if name.as_ref().ends_with(".eq") {
                    "=="
                } else {
                    "!="
                }),
                left: left.clone(),
                right: right.clone(),
            },
            ty: TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: condition.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: condition.evidence.clone(),
        })
    }

    /// C# `TryOffsetLoad`（3194–3215）。
    pub(crate) fn try_offset_load(
        expression: &Arc<SemanticExpression>,
        field_offset: i64,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let current = Self::peel_conversions(&derefed);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound")
            || arguments.len() < 2
            || SemanticConstants::try_int64(&arguments[arguments.len() - 1]) != Some(field_offset)
        {
            return None;
        }
        Some(Self::peel_conversions(&Arc::new(arguments[0].clone())))
    }

    /// C# `ContainsOffsetLoad`（3217–3248）。
    fn contains_offset_load(
        expression: &Arc<SemanticExpression>,
        field_offset: i64,
        definitions: &Definitions,
        depth: i32,
    ) -> bool {
        if depth > 10 {
            return false;
        }
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let current = Self::peel_conversions(&derefed);
        match &current.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::contains_offset_load(left, field_offset, definitions, depth + 1)
                    || Self::contains_offset_load(right, field_offset, definitions, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() >= 2
                    && SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                        == Some(field_offset)
                {
                    return true;
                }
                arguments.iter().any(|argument| {
                    Self::contains_offset_load(
                        &Arc::new(argument.clone()),
                        field_offset,
                        definitions,
                        depth + 1,
                    )
                })
            }
            _ => false,
        }
    }

    /// C# `ContainsNegativePointerLoad`（3250–3287）。
    fn contains_negative_pointer_load(
        expression: &Arc<SemanticExpression>,
        pointer_size: i64,
        definitions: &Definitions,
        depth: i32,
    ) -> bool {
        if depth > 10 {
            return false;
        }
        if Il2CppClassFacts::try_hierarchy_slot(expression, definitions).is_some() {
            return true;
        }
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let current = Self::peel_conversions(&derefed);
        match &current.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::contains_negative_pointer_load(left, pointer_size, definitions, depth + 1)
                    || Self::contains_negative_pointer_load(
                        right,
                        pointer_size,
                        definitions,
                        depth + 1,
                    )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() >= 2
                    && SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                        == Some(-pointer_size)
                {
                    return true;
                }
                arguments.iter().any(|argument| {
                    Self::contains_negative_pointer_load(
                        &Arc::new(argument.clone()),
                        pointer_size,
                        definitions,
                        depth + 1,
                    )
                })
            }
            _ => false,
        }
    }

    /// C# `TryFindHierarchyObject`（3289–3364）。
    fn try_find_hierarchy_object(
        expression: &Arc<SemanticExpression>,
        hierarchy_offset: i64,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> Option<Arc<SemanticExpression>> {
        Self::try_find_hierarchy_object_depth(
            expression,
            hierarchy_offset,
            definitions,
            type_locals,
            0,
        )
    }

    fn try_find_hierarchy_object_depth(
        expression: &Arc<SemanticExpression>,
        hierarchy_offset: i64,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 10 {
            return None;
        }
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let current = Self::peel_conversions(&derefed);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() >= 2
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                == Some(hierarchy_offset)
            && let Some(obj) = Self::try_hierarchy_object(
                &Arc::new(arguments[0].clone()),
                definitions,
                type_locals,
            )
        {
            return Some(obj);
        }
        match &current.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::try_find_hierarchy_object_depth(
                    left,
                    hierarchy_offset,
                    definitions,
                    type_locals,
                    depth + 1,
                )
                .or_else(|| {
                    Self::try_find_hierarchy_object_depth(
                        right,
                        hierarchy_offset,
                        definitions,
                        type_locals,
                        depth + 1,
                    )
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    if let Some(obj) = Self::try_find_hierarchy_object_depth(
                        &Arc::new(argument.clone()),
                        hierarchy_offset,
                        definitions,
                        type_locals,
                        depth + 1,
                    ) {
                        return Some(obj);
                    }
                }
                None
            }
            _ => None,
        }
    }

    // ------------------------------------------------------------------
    // 跳板/φ 拷贝助手（2558–2975 的其余部分）：IsZeroConstant /
    // SameObjectValue / RetypeNullArm / RetypeZeroAssignments /
    // TryJoinThroughCopy / TryNullArm / TryFallbackArm / SameFallback /
    // TryNullTest / FailuresConverge / TryPhiCopy / SameCopies /
    // SameCopyValue / ResolveThroughTrampolines / IsPureAssignment /
    // TryTypeKeyFromName。
    // ------------------------------------------------------------------

    /// C# `IsZeroConstant`（2558–2562）：`0` / `0f` / `null`。
    pub(crate) fn is_zero_constant(expression: &Arc<SemanticExpression>) -> bool {
        if matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) {
            return true;
        }
        if SemanticConstants::try_int64(expression) == Some(0) {
            return true;
        }
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(v),
                ..
            } if *v == 0.0
        ) || matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(v),
                ..
            } if *v == 0.0
        )
    }

    /// C# `SameObjectValue`（2568–2593）。
    /// NOTE(port): 末尾的 `StructuredEquality.Same`（Structuring 层）在 Rust
    /// 无对应端口，降级为 `SemanticDefinitions::structurally_equal`（只会漏认，
    /// 不会误认）。
    fn same_object_value(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let mut right = Self::peel_conversions(right);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &right.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(0)
        {
            right = Arc::new(arguments[0].clone());
        }
        if Self::same_object(left, &right, definitions) {
            return true;
        }
        let left_value = {
            let peeled = Self::peel_conversions(left);
            if let SemanticExpressionKind::Local { id, .. } = &peeled.kind
                && let Some(definition) = definitions.get(id)
            {
                definition.clone()
            } else {
                left.clone()
            }
        };
        let right_value = if let SemanticExpressionKind::Local { id, .. } = &right.kind
            && let Some(definition) = definitions.get(id)
        {
            definition.clone()
        } else {
            right.clone()
        };
        SemanticDefinitions::structurally_equal(
            &Self::peel_conversions(&left_value),
            &Self::peel_conversions(&right_value),
        )
    }

    /// C# `RetypeNullArm`（2596–2624）：把空臂的 `r = 0` 改成 `r = null`。
    fn retype_null_arm(
        block_id: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        target: &Arc<SemanticExpression>,
        as_type: &TypeConstraint,
        rewritten: &mut IndexMap<i32, SemanticBlock>,
    ) {
        let target_id = match &target.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return,
        };
        let resolved = Self::resolve_through_trampolines(block_id, blocks);
        if rewritten.contains_key(&resolved) {
            return;
        }
        let Some(block) = blocks.get(&resolved) else {
            return;
        };
        if block.statements.len() != 2 {
            return;
        }
        let SemanticStatementKind::Assign {
            target: assigned_target,
            value: _zero_value,
        } = &block.statements[0].kind
        else {
            return;
        };
        let SemanticExpressionKind::Local { id, .. } = &assigned_target.kind else {
            return;
        };
        if *id != target_id {
            return;
        }
        let mut new_target = (**assigned_target).clone();
        new_target.ty = as_type.clone();
        let new_first = SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(new_target),
                value: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::Null,
                        written_to_register: false,
                    },
                    ty: as_type.clone(),
                    evidence: block.statements[0].evidence.clone(),
                }),
            },
            evidence: block.statements[0].evidence.clone(),
        };
        rewritten.insert(
            resolved,
            SemanticBlock::with_exception_successors(
                resolved,
                vec![new_first, block.statements[1].clone()],
                block.exception_successors.clone(),
            ),
        );
    }

    /// C# `RetypeZeroAssignments`（2627–2658）。
    pub(crate) fn retype_zero_assignments(
        method: &SemanticMethod,
        target: &Arc<SemanticExpression>,
        as_type: &TypeConstraint,
        rewritten: &mut IndexMap<i32, SemanticBlock>,
    ) {
        let target_id = match &target.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return,
        };
        for original in &method.blocks {
            let block = rewritten
                .get(&original.id)
                .cloned()
                .unwrap_or_else(|| original.clone());
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for statement in statements.iter_mut() {
                let SemanticStatementKind::Assign {
                    target: assigned_target,
                    value,
                } = &statement.kind
                else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &assigned_target.kind else {
                    continue;
                };
                if *id != target_id || !Self::is_zero_constant(value) {
                    continue;
                }
                let mut new_target = (**assigned_target).clone();
                new_target.ty = as_type.clone();
                statement.kind = SemanticStatementKind::Assign {
                    target: Arc::new(new_target),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::Null,
                            written_to_register: false,
                        },
                        ty: as_type.clone(),
                        evidence: statement.evidence.clone(),
                    }),
                };
                changed = true;
            }
            if changed {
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
    }

    /// C# `TryJoinThroughCopy`（2664–2692）：恒真；给出真正汇合局部与汇合块。
    /// `predecessors` 是每块的前驱计数表（C# `IReadOnlyDictionary<int, int>`）。
    fn try_join_through_copy(
        join: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        source: &Arc<SemanticExpression>,
        predecessors: &IndexMap<i32, i32>,
    ) -> (Arc<SemanticExpression>, i32) {
        let source_id = match &source.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        };
        let mut join_local = source.clone();
        let mut real_join = Self::resolve_through_trampolines(join, blocks);
        if let Some(source_id) = source_id
            && let Some(copy) = blocks.get(&real_join)
            && copy.statements.len() == 2
            && copy.exception_successors.is_empty()
            && predecessors.get(&real_join) == Some(&1)
            && let SemanticStatementKind::Assign {
                target: copied_target,
                value: from_value,
            } = &copy.statements[0].kind
            && let SemanticExpressionKind::Local { id: copied_id, .. } = &copied_target.kind
            && let SemanticExpressionKind::Local { id: from_id, .. } = &from_value.kind
            && *from_id == source_id
            && *copied_id != source_id
            && let SemanticStatementKind::Branch { target_block } = &copy.statements[1].kind
        {
            join_local = copied_target.clone();
            real_join = Self::resolve_through_trampolines(*target_block, blocks);
        }
        (join_local, real_join)
    }

    /// C# `TryNullArm`（2698–2724）。
    fn try_null_arm(
        block_id: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        target: &Arc<SemanticExpression>,
    ) -> Option<i32> {
        Self::try_assign_arm(block_id, blocks, target, false, None)
    }

    /// C# `TryFallbackArm`（2729–2756）。
    fn try_fallback_arm(
        block_id: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        target: &Arc<SemanticExpression>,
        fallback: &Arc<SemanticExpression>,
    ) -> Option<i32> {
        Self::try_assign_arm(block_id, blocks, target, true, Some(fallback))
    }

    fn try_assign_arm(
        block_id: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        target: &Arc<SemanticExpression>,
        fallback: bool,
        fallback_value: Option<&Arc<SemanticExpression>>,
    ) -> Option<i32> {
        let target_id = match &target.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };
        let resolved = Self::resolve_through_trampolines(block_id, blocks);
        let block = blocks.get(&resolved)?;
        if block.statements.len() < 2 {
            return None;
        }
        let SemanticStatementKind::Branch { target_block } =
            &block.statements[block.statements.len() - 1].kind
        else {
            return None;
        };
        let head = &block.statements[..block.statements.len() - 1];
        if !head.iter().all(Self::is_pure_assignment) {
            return None;
        }
        let found = head.iter().any(|statement| {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return false;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                return false;
            };
            *id == target_id
                && if fallback {
                    match fallback_value {
                        Some(fallback_value) => Self::same_fallback(value, fallback_value),
                        None => false,
                    }
                } else {
                    Self::is_zero_constant(value)
                }
        });
        if !found {
            return None;
        }
        Some(Self::resolve_through_trampolines(*target_block, blocks))
    }

    /// C# `SameFallback`（2758–2775）。
    fn same_fallback(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        if Self::is_zero_constant(left) && Self::is_zero_constant(right) {
            return true;
        }
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    /// C# `TryNullTest`（2778–2820）；条件与真/假块由分支语句给出。
    fn try_null_test(
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i32, i32)> {
        let peeled = Self::peel_conversions(condition);
        let peeled = Self::peel_condition_code(&peeled, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
            return None;
        }
        let candidate = if SemanticConstants::try_int64(right) == Some(0) {
            left.clone()
        } else if SemanticConstants::try_int64(left) == Some(0) {
            right.clone()
        } else {
            return None;
        };
        if !matches!(
            candidate.ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::Unknown { .. }
        ) {
            return None;
        }
        let null_is_true = matches!(operator.as_ref(), "==" | "eq");
        let null_block = if null_is_true {
            true_block
        } else {
            false_block
        };
        let non_null_block = if null_is_true {
            false_block
        } else {
            true_block
        };
        Some((candidate, null_block, non_null_block))
    }

    /// C# `FailuresConverge`（2826–2840）。
    fn failures_converge(left: i32, right: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
        if Self::resolve_through_trampolines(left, blocks)
            == Self::resolve_through_trampolines(right, blocks)
        {
            return true;
        }
        let (Some((left_join, left_copies)), Some((right_join, right_copies))) = (
            Self::try_phi_copy(left, blocks),
            Self::try_phi_copy(right, blocks),
        ) else {
            return false;
        };
        left_join == right_join && Self::same_copies(&left_copies, &right_copies)
    }

    /// C# `TryPhiCopy`（2842–2876）。
    fn try_phi_copy(
        block_id: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
    ) -> Option<(i32, Vec<SemanticStatement>)> {
        let resolved = Self::resolve_through_trampolines(block_id, blocks);
        let block = blocks.get(&resolved)?;
        if !block.exception_successors.is_empty() || block.statements.len() < 2 {
            return None;
        }
        let SemanticStatementKind::Branch { target_block } =
            &block.statements[block.statements.len() - 1].kind
        else {
            return None;
        };
        for statement in &block.statements[..block.statements.len() - 1] {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return None;
            };
            if !matches!(target.kind, SemanticExpressionKind::Local { .. })
                || !matches!(
                    value.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Unknown { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. }
                )
            {
                return None;
            }
        }
        Some((
            Self::resolve_through_trampolines(*target_block, blocks),
            block.statements[..block.statements.len() - 1].to_vec(),
        ))
    }

    /// C# `SameCopies`（2878–2899）。
    fn same_copies(left: &[SemanticStatement], right: &[SemanticStatement]) -> bool {
        if left.len() != right.len() {
            return false;
        }
        for (first, second) in left.iter().zip(right.iter()) {
            let (
                SemanticStatementKind::Assign {
                    target: first_target,
                    value: first_value,
                },
                SemanticStatementKind::Assign {
                    target: second_target,
                    value: second_value,
                },
            ) = (&first.kind, &second.kind)
            else {
                return false;
            };
            let (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) = (&first_target.kind, &second_target.kind)
            else {
                return false;
            };
            if a != b || !Self::same_copy_value(first_value, second_value) {
                return false;
            }
        }
        true
    }

    /// C# `SameCopyValue`（2901–2914）。
    fn same_copy_value(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) if a == b => {
                return true;
            }
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) if a == b => {
                return true;
            }
            (SemanticExpressionKind::Unknown { .. }, SemanticExpressionKind::Unknown { .. }) => {
                return true;
            }
            (SemanticExpressionKind::Constant { .. }, SemanticExpressionKind::Constant { .. }) => {
                if let (Some(a), Some(b)) = (
                    SemanticConstants::try_int64(left),
                    SemanticConstants::try_int64(right),
                ) && a == b
                {
                    return true;
                }
            }
            _ => {}
        }
        left == right
    }

    /// C# `ResolveThroughTrampolines`（2916–2929）。
    fn resolve_through_trampolines(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> i32 {
        let mut current = block_id;
        let mut visited: HashSet<i32> = HashSet::new();
        while visited.insert(current) {
            let Some(block) = blocks.get(&current) else {
                break;
            };
            if block.statements.len() != 1 {
                break;
            }
            let SemanticStatementKind::Branch { target_block } = &block.statements[0].kind else {
                break;
            };
            current = *target_block;
        }
        current
    }

    /// C# `IsPureAssignment`（2931–2943）。
    fn is_pure_assignment(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }
        SemanticExpressionWalk::all(Some(value))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. } => {
                    false
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    name.starts_with("load.")
                        || name.starts_with("metadata.")
                        || name.starts_with("arm64.")
                        || name.starts_with("ptr.")
                        || name.as_ref() == "ssa.select"
                }
                _ => true,
            })
    }

    /// C# `TryTypeKeyFromName`（2945–2975）；条件由深度比较的分支给出。
    fn try_type_key_from_name(
        condition: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        depth_offset: i64,
        type_name: &str,
    ) -> Option<TypeKey> {
        let peeled = Self::peel_conversions(condition);
        if let SemanticExpressionKind::Binary { left, right, .. } = &peeled.kind {
            for side in [left, right] {
                let side = Self::peel_conversions(side);
                if let Some(basis) = Self::try_offset_load(&side, depth_offset, definitions)
                    && let Some(ty) = Self::try_type_key(&basis, definitions, type_locals)
                {
                    let full = format!("{}.{}", ty.namespace, ty.name);
                    if full.trim_start_matches('.') == type_name.trim_start_matches('.') {
                        return Some(ty);
                    }
                }
            }
        }
        type_key_from_full_name("", type_name)
    }

    // ------------------------------------------------------------------
    // BlockDefinitions / ScopedTypeLocals / ReachingTypeLocals
    // （5215–5399）。
    // ------------------------------------------------------------------

    /// C# `BlockDefinitions`（5224–5243）：全局定义表叠上块内赋值
    /// （只收未在全局表里、且非递推的局部）。
    pub(crate) fn block_definitions(
        definitions: &Definitions,
        block: &SemanticBlock,
    ) -> Definitions {
        let mut overlay: Option<Definitions> = None;
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if definitions.contains_key(id) || SemanticDefinitions::is_recurrence(*id, value) {
                continue;
            }
            overlay
                .get_or_insert_with(|| definitions.clone())
                .insert(*id, value.clone());
        }
        overlay.unwrap_or_else(|| definitions.clone())
    }

    /// C# `ScopedTypeLocals(block, typeLocals)`（5215–5218）。
    #[allow(dead_code)]
    fn scoped_type_locals(block: &SemanticBlock, type_locals: &TypeLocals) -> TypeLocals {
        Self::scoped_type_locals_in(block, type_locals, None)
    }

    /// C# `ScopedTypeLocals(block, typeLocals, reaching)`（5249–5284）。
    pub(crate) fn scoped_type_locals_in(
        block: &SemanticBlock,
        type_locals: &TypeLocals,
        reaching: Option<&TypeLocals>,
    ) -> TypeLocals {
        let mut scoped: Option<TypeLocals> = None;
        if let Some(reaching) = reaching
            && !reaching.is_empty()
        {
            let mut map = type_locals.clone();
            for (id, name) in reaching.iter() {
                map.insert(*id, name.clone());
            }
            scoped = Some(map);
        }
        let empty = Definitions::new();
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            let peeled = Self::peel_type_coercion(value, &empty);
            if let Some(name) = Self::try_parse_type_info_name(&peeled) {
                scoped
                    .get_or_insert_with(|| type_locals.clone())
                    .insert(*id, Arc::from(name.as_str()));
            } else if let Some(scoped) = scoped.as_mut() {
                // 同块里随后又被别的值覆盖：从这句起它不再是那个 TypeInfo。
                scoped.shift_remove(id);
            }
        }
        scoped.unwrap_or_else(|| type_locals.clone())
    }

    /// C# `ReachingTypeLocals`（5291–5399）：每块入口处确定装着哪个
    /// TypeInfo 的局部，沿 CFG 前向传播，汇合点只留一致项。
    pub(crate) fn reaching_type_locals(method: &SemanticMethod) -> IndexMap<i32, TypeLocals> {
        let definitions = SemanticDefinitions::collect(method);
        let mut blocks: IndexMap<i32, &SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            blocks.insert(block.id, block);
        }
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                predecessors.entry(successor).or_default().push(block.id);
            }
        }
        let mut outs: IndexMap<i32, TypeLocals> = IndexMap::new();
        let mut entries: IndexMap<i32, TypeLocals> = IndexMap::new();
        let mut worklist: VecDeque<i32> = VecDeque::new();
        let mut queued: HashSet<i32> = HashSet::new();
        let enqueue = |id: i32, worklist: &mut VecDeque<i32>, queued: &mut HashSet<i32>| {
            if queued.insert(id) {
                worklist.push_back(id);
            }
        };
        enqueue(method.entry_block_id, &mut worklist, &mut queued);
        for block in &method.blocks {
            enqueue(block.id, &mut worklist, &mut queued);
        }
        let mut iterations = 0;
        while let Some(id) = worklist.pop_front() {
            iterations += 1;
            if iterations >= 50_000 {
                break;
            }
            queued.remove(&id);
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            let mut entry: Option<TypeLocals> = None;
            if let Some(preds) = predecessors.get(&id) {
                for pred in preds.iter() {
                    let Some(pred_out) = outs.get(pred) else {
                        continue;
                    };
                    let Some(current) = entry.as_mut() else {
                        entry = Some(pred_out.clone());
                        continue;
                    };
                    let removals: Vec<i32> = current
                        .iter()
                        .filter(|(key, value)| pred_out.get(*key) != Some(*value))
                        .map(|(key, _)| *key)
                        .collect();
                    for key in removals {
                        current.shift_remove(&key);
                    }
                }
            }
            let entry = entry.unwrap_or_default();
            let mut exit = entry.clone();
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                let peeled = Self::peel_type_coercion(value, &definitions);
                if let Some(name) = Self::try_parse_type_info_name(&peeled) {
                    exit.insert(*id, Arc::from(name.as_str()));
                } else {
                    exit.shift_remove(id);
                }
            }
            entries.insert(id, entry);
            if outs.get(&id) == Some(&exit) {
                continue;
            }
            outs.insert(id, exit);
            for successor in SemanticReachability::successors(block) {
                enqueue(successor, &mut worklist, &mut queued);
            }
        }
        entries
    }

    // ------------------------------------------------------------------
    // CastClass 簇：FoldInlinedClassCast（1182–1240）/ ApplyProvenCastClasses
    // （1247–1550）/ FoldInlinedIsInstClass（1563–1649）+ AsSelect
    // （1652–1678）/ FoldInlinedIsInstSelect（1847–2152）及其助手
    // （2154–2510）/ TryInlinedClassCastSuccess 簇（2977–3192）/
    // TryCastClassSuccess 簇（4200–4643）/ MatchesInvalidCast（5175–5208）。
    // NOTE(port): C# 的 `s_traceIsInst`（IL2CPP_TRACE_ISINST 环境开关）只写
    // stderr 诊断，整段省略（与 ClassChecks 姊妹文件的 trace 降级一致）。
    // NOTE(port): `TryObjectNullTest`（ClassChecks.cs 138–159）在姊妹文件里是
    // 私有固有方法、跨模块不可见，此处就地以 `try_object_null_test_branch`
    // 呈现（判据逐式一致；与中心文件的 `TryNullTest` 2778–2820 不是同一函数）。
    // ------------------------------------------------------------------

    /// C# `FoldInlinedClassCast`（1182–1240）。
    fn fold_inlined_class_cast(
        method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
        type_locals: &TypeLocals,
        pairs: &mut HashSet<(i32, String)>,
        proven_casts: &mut Vec<ProvenCast>,
        folded: &mut i32,
    ) -> SemanticMethod {
        let Some(hierarchy) = layout.and_then(|l| l.type_hierarchy_displacement()) else {
            return method;
        };
        let Some(depth) = layout.and_then(|l| l.type_hierarchy_depth_displacement()) else {
            return method;
        };
        let Some(pointer_size) = layout.and_then(|l| l.pointer_size()) else {
            return method;
        };
        if pointer_size <= 0 {
            return method;
        }
        let definitions = SemanticDefinitions::collect(&method);
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let reaching = Self::reaching_type_locals(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let Some(last) = block.statements.last().cloned() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            else {
                continue;
            };
            let (condition, true_block, false_block) =
                (condition.clone(), *true_block, *false_block);
            let last_evidence = last.evidence.clone();
            let scoped = Self::scoped_type_locals_in(block, type_locals, reaching.get(&block.id));
            let block_definitions = Self::block_definitions(&definitions, block);
            let Some((success, cast_obj, cast_type)) = Self::try_inlined_class_cast_success(
                &condition,
                true_block,
                false_block,
                &blocks,
                &block_definitions,
                &scoped,
                pairs,
                depth,
                hierarchy,
                pointer_size,
            ) else {
                continue;
            };
            if let (Some(obj), Some(ty)) = (cast_obj, cast_type) {
                proven_casts.push(ProvenCast {
                    block_id: block.id,
                    success_block_id: success,
                    obj,
                    target_type: ty,
                });
            }
            *folded += 1;
            let mut statements: Vec<SemanticStatement> =
                block.statements[..block.statements.len() - 1].to_vec();
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: success,
                },
                evidence: last_evidence,
            });
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `TryInlinedClassCastSuccess`（2977–3032）。
    #[allow(clippy::too_many_arguments)]
    fn try_inlined_class_cast_success(
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        pairs: &mut HashSet<(i32, String)>,
        depth_offset: i64,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> Option<(i32, Option<Arc<SemanticExpression>>, Option<TypeKey>)> {
        let condition = Self::peel_conversions(condition);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        let (operator, left, right) = (
            operator.clone(),
            Self::peel_conversions(left),
            Self::peel_conversions(right),
        );
        if let Some(found) = Self::try_depth_compare(
            &operator,
            &left,
            &right,
            true_block,
            false_block,
            blocks,
            definitions,
            type_locals,
            pairs,
            depth_offset,
        ) {
            return Some(found);
        }
        Self::try_hierarchy_compare(
            &operator,
            &left,
            &right,
            true_block,
            false_block,
            blocks,
            definitions,
            type_locals,
            pairs,
            hierarchy_offset,
            pointer_size,
        )
    }

    /// C# `TryDepthCompare`（3034–3119）。
    #[allow(clippy::too_many_arguments)]
    fn try_depth_compare(
        op: &Arc<str>,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        pairs: &mut HashSet<(i32, String)>,
        depth_offset: i64,
    ) -> Option<(i32, Option<Arc<SemanticExpression>>, Option<TypeKey>)> {
        if !matches!(op.as_ref(), "<" | ">" | "lt" | "gt") {
            return None;
        }
        let left_basis = Self::try_offset_load(left, depth_offset, definitions)?;
        let right_basis = Self::try_offset_load(right, depth_offset, definitions)?;
        let left_type = Self::try_type_name(&left_basis, definitions, type_locals);
        let right_type = Self::try_type_name(&right_basis, definitions, type_locals);
        let (obj, type_side, type_name, obj_shallower_is_true) = match (&left_type, &right_type) {
            (Some(left_type), None) => {
                let obj = Self::try_hierarchy_object(&right_basis, definitions, type_locals)?;
                (
                    obj,
                    left_basis.clone(),
                    left_type.clone(),
                    matches!(op.as_ref(), ">" | "gt"),
                )
            }
            (None, Some(right_type)) => {
                let obj = Self::try_hierarchy_object(&left_basis, definitions, type_locals)?;
                (
                    obj,
                    right_basis.clone(),
                    right_type.clone(),
                    matches!(op.as_ref(), "<" | "lt"),
                )
            }
            _ => return None,
        };
        let throw_block = if obj_shallower_is_true {
            true_block
        } else {
            false_block
        };
        let ok_block = if obj_shallower_is_true {
            false_block
        } else {
            true_block
        };
        if throw_block == ok_block
            || !Self::is_cast_class_helper_block(
                throw_block,
                blocks,
                definitions,
                type_locals,
                &type_name,
                &obj,
            )
        {
            return None;
        }
        Self::remember_pair(pairs, &obj, &type_name, definitions);
        let (cast_obj, cast_type) = match Self::try_type_key(&type_side, definitions, type_locals) {
            Some(key) => (Some(obj.clone()), Some(key)),
            None => (None, None),
        };
        Some((ok_block, cast_obj, cast_type))
    }

    /// C# `TryHierarchyCompare`（3121–3192）。
    #[allow(clippy::too_many_arguments)]
    fn try_hierarchy_compare(
        op: &Arc<str>,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        pairs: &mut HashSet<(i32, String)>,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> Option<(i32, Option<Arc<SemanticExpression>>, Option<TypeKey>)> {
        if !matches!(op.as_ref(), "==" | "!=" | "eq" | "ne") {
            return None;
        }
        let left_type = Self::try_type_name(left, definitions, type_locals);
        let right_type = Self::try_type_name(right, definitions, type_locals);
        if left_type.is_some() == right_type.is_some() {
            return None;
        }
        let (type_name, type_side, slot) = match (&left_type, &right_type) {
            (Some(name), None) => (name.clone(), left.clone(), right.clone()),
            (None, Some(name)) => (name.clone(), right.clone(), left.clone()),
            _ => return None,
        };
        if !Self::contains_offset_load(&slot, hierarchy_offset, definitions, 0)
            || !Self::contains_negative_pointer_load(&slot, pointer_size, definitions, 0)
        {
            return None;
        }
        let obj =
            Self::try_find_hierarchy_object(&slot, hierarchy_offset, definitions, type_locals)?;
        let mismatch_is_true = matches!(op.as_ref(), "!=" | "ne");
        let throw_block = if mismatch_is_true {
            true_block
        } else {
            false_block
        };
        let ok_block = if mismatch_is_true {
            false_block
        } else {
            true_block
        };
        if throw_block == ok_block
            || !Self::is_cast_class_helper_block(
                throw_block,
                blocks,
                definitions,
                type_locals,
                &type_name,
                &obj,
            )
        {
            return None;
        }
        Self::remember_pair(pairs, &obj, &type_name, definitions);
        let (cast_obj, cast_type) = match Self::try_type_key(&type_side, definitions, type_locals) {
            Some(key) => (Some(obj.clone()), Some(key)),
            None => (None, None),
        };
        Some((ok_block, cast_obj, cast_type))
    }

    /// C# `TryCastClassSuccess`（4200–4278）。
    #[allow(clippy::too_many_arguments)]
    fn try_cast_class_success(
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        site: &mut CastClassSite,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        pairs: &mut HashSet<(i32, String)>,
    ) -> Option<(i32, Option<Arc<SemanticExpression>>, Option<TypeKey>)> {
        let condition = Self::peel_conversions(condition);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
            return None;
        }
        let (operator, left, right) = (
            operator.clone(),
            Self::peel_conversions(left),
            Self::peel_conversions(right),
        );
        if let Some(success) = Self::try_is_inst_failure(
            &operator,
            &left,
            &right,
            true_block,
            false_block,
            site,
            definitions,
            type_locals,
            pairs,
        ) {
            return Some((success, None, None));
        }
        let left_type = Self::try_type_name(&left, definitions, type_locals);
        let right_type = Self::try_type_name(&right, definitions, type_locals);
        if left_type.is_some() == right_type.is_some() {
            return None;
        }
        let (expected, type_side, object_side) = match (&left_type, &right_type) {
            (Some(name), None) => (name.clone(), left.clone(), right.clone()),
            (None, Some(name)) => (name.clone(), right.clone(), left.clone()),
            _ => return None,
        };
        let obj = Self::is_klass_load(&object_side, definitions, type_locals)?;
        let mismatch_is_true = matches!(operator.as_ref(), "!=" | "ne");
        let throw_block = if mismatch_is_true {
            true_block
        } else {
            false_block
        };
        let ok_block = if mismatch_is_true {
            false_block
        } else {
            true_block
        };
        if throw_block == ok_block
            || !Self::is_cast_class_helper_block(
                throw_block,
                site.blocks,
                definitions,
                type_locals,
                &expected,
                &obj,
            )
        {
            return None;
        }
        Self::remember_pair(pairs, &obj, &expected, definitions);
        let (cast_obj, cast_type) = match Self::try_type_key(&type_side, definitions, type_locals) {
            Some(key) => (Some(obj.clone()), Some(key)),
            None => (None, None),
        };
        Some((ok_block, cast_obj, cast_type))
    }

    /// C# `TryIsInstFailure`（4285–4352）。
    #[allow(clippy::too_many_arguments)]
    fn try_is_inst_failure(
        op: &Arc<str>,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        site: &mut CastClassSite,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        pairs: &mut HashSet<(i32, String)>,
    ) -> Option<i32> {
        let result = if Self::is_null(right) {
            left.clone()
        } else if Self::is_null(left) {
            right.clone()
        } else {
            return None;
        };
        // 写屏障让 il2cpp 把 `f = (T)x` 的 Castclass 求值两遍，第二遍的结果与空臂的 0 汇合成同一个局部。
        let defining = site.defining_assign(&result);
        let mut found = Self::try_is_inst_value(&result, definitions, type_locals);
        if found.is_none()
            && let Some(stmt) = &defining
            && let SemanticStatementKind::Assign { value, .. } = &stmt.kind
            && Self::is_unknown_call(value)
        {
            found = Self::try_is_inst_call(value, definitions, type_locals);
        }
        let (obj, type_name) = found?;
        let failure_is_true = matches!(op.as_ref(), "==" | "eq");
        let throw_block = if failure_is_true {
            true_block
        } else {
            false_block
        };
        let ok_block = if failure_is_true {
            false_block
        } else {
            true_block
        };
        if throw_block == ok_block {
            return None;
        }
        let known_pair = Self::try_local_id(&Self::peel_klass_load(&obj, definitions), definitions)
            .is_some_and(|object_id| pairs.contains(&(object_id, type_name.clone())));
        if !known_pair
            && !Self::is_cast_class_helper_block(
                throw_block,
                site.blocks,
                definitions,
                type_locals,
                &type_name,
                &obj,
            )
        {
            return None;
        }
        if let Some(stmt) = &defining
            && let SemanticStatementKind::Assign { value, .. } = &stmt.kind
            && Self::is_unknown_call(value)
            && Self::try_is_inst_call(value, definitions, type_locals).is_some()
            && !site.cast_results.contains(stmt)
        {
            site.cast_results.push(stmt.clone());
        }
        Self::remember_pair(pairs, &obj, &type_name, definitions);
        Some(ok_block)
    }

    /// C# `IsCastClassHelperBlock`（4434–4541）。
    fn is_cast_class_helper_block(
        start_id: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        expected_type: &str,
        obj: &Arc<SemanticExpression>,
    ) -> bool {
        let mut aliases_obj: HashSet<i32> = HashSet::new();
        let mut aliases_type: HashSet<i32> = HashSet::new();
        if let Some(object_id) =
            Self::try_local_id(&Self::peel_klass_load(obj, definitions), definitions)
        {
            aliases_obj.insert(object_id);
        }
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current_id = start_id;
        for _ in 0..8 {
            if !visited.insert(current_id) {
                return false;
            }
            let Some(block) = blocks.get(&current_id).cloned() else {
                return false;
            };
            let mut call: Option<Arc<SemanticExpression>> = None;
            let mut next: Option<i32> = None;
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Branch { target_block } => {
                        next = Some(*target_block);
                    }
                    SemanticStatementKind::Throw { .. } => {}
                    SemanticStatementKind::Assign { value, .. }
                        if matches!(value.kind, SemanticExpressionKind::Unknown { .. }) => {}
                    SemanticStatementKind::Assign { target, value } => {
                        // C# switch 顺序：helper 拷贝、未知调用、纯赋值依次判；
                        // 未知调用赋值的 Value 是 RuntimeIntrinsic，不会是拷贝源。
                        if Self::is_helper_copy(
                            statement,
                            obj,
                            expected_type,
                            &aliases_obj,
                            &aliases_type,
                            definitions,
                            type_locals,
                        ) {
                            Self::remember_helper_copy(
                                statement,
                                obj,
                                expected_type,
                                &mut aliases_obj,
                                &mut aliases_type,
                                definitions,
                                type_locals,
                            );
                            continue;
                        }
                        if call.is_none() && Self::is_unknown_call(value) {
                            call = Some(value.clone());
                            continue;
                        }
                        let _ = target;
                        let SemanticExpressionKind::Local { id: pure_id, .. } = &target.kind else {
                            return false;
                        };
                        if call.is_none()
                            && Self::is_pure_assignment(statement)
                            && !type_locals.contains_key(pure_id)
                            && !aliases_obj.contains(pure_id)
                            && !aliases_type.contains(pure_id)
                        {
                            continue;
                        }
                        return false;
                    }
                    SemanticStatementKind::Expression { value }
                        if call.is_none() && Self::is_unknown_call(value) =>
                    {
                        call = Some(value.clone());
                    }
                    _ => return false,
                }
            }
            if let Some(call) = &call
                && Self::matches_invalid_cast(
                    call,
                    definitions,
                    type_locals,
                    expected_type,
                    &aliases_obj,
                    &aliases_type,
                )
            {
                return true;
            }
            // helper 识别之后常已写成 `throw new InvalidCastException()` 等。
            if Self::is_direct_exception_throw(&block, "InvalidCastException")
                || Self::is_direct_exception_throw(&block, "NullReferenceException")
            {
                return true;
            }
            let Some(target) = next else {
                return false;
            };
            current_id = target;
        }
        false
    }

    /// C# `IsDirectExceptionThrow`（4543–4572）。
    fn is_direct_exception_throw(block: &SemanticBlock, exception_name: &str) -> bool {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Throw { value, .. } = &statement.kind else {
                continue;
            };
            if let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind
                && object_type.name.as_ref() == exception_name
            {
                return true;
            }
            if let SemanticExpressionKind::Local { id: thrown_id, .. } = &value.kind {
                for assign in block.statements.iter() {
                    if let SemanticStatementKind::Assign {
                        target,
                        value: created_value,
                    } = &assign.kind
                        && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                        && *target_id == *thrown_id
                        && let SemanticExpressionKind::NewObject { object_type, .. } =
                            &created_value.kind
                        && object_type.name.as_ref() == exception_name
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// C# `IsHelperCopy`（4574–4591）。
    fn is_helper_copy(
        assign: &SemanticStatement,
        obj: &Arc<SemanticExpression>,
        expected_type: &str,
        aliases_obj: &HashSet<i32>,
        aliases_type: &HashSet<i32>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> bool {
        if Self::is_identity_copy(assign, obj, expected_type, definitions, type_locals) {
            return true;
        }
        let SemanticStatementKind::Assign { target, value } = &assign.kind else {
            return false;
        };
        matches!(target.kind, SemanticExpressionKind::Local { .. })
            && Self::try_local_id(value, definitions).is_some_and(|source| {
                aliases_obj.contains(&source) || aliases_type.contains(&source)
            })
    }

    /// C# `RememberHelperCopy`（4593–4621）。
    #[allow(clippy::too_many_arguments)]
    fn remember_helper_copy(
        assign: &SemanticStatement,
        obj: &Arc<SemanticExpression>,
        expected_type: &str,
        aliases_obj: &mut HashSet<i32>,
        aliases_type: &mut HashSet<i32>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) {
        let SemanticStatementKind::Assign { target, value } = &assign.kind else {
            return;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            return;
        };
        let target_id = *target_id;
        if Self::same_object(value, obj, definitions)
            || Self::try_local_id(value, definitions)
                .is_some_and(|source| aliases_obj.contains(&source))
        {
            aliases_obj.insert(target_id);
        }
        if (Self::try_type_name(value, definitions, type_locals)
            .is_some_and(|name| name == expected_type))
            || Self::try_local_id(value, definitions)
                .is_some_and(|source| aliases_type.contains(&source))
        {
            aliases_type.insert(target_id);
        }
    }

    /// C# `IsIdentityCopy`（4623–4638）。
    fn is_identity_copy(
        assign: &SemanticStatement,
        obj: &Arc<SemanticExpression>,
        expected_type: &str,
        definitions: &Definitions,
        type_locals: &TypeLocals,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &assign.kind else {
            return false;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }
        Self::same_object(value, obj, definitions)
            || Self::try_type_name(value, definitions, type_locals)
                .is_some_and(|name| name == expected_type)
    }

    /// C# `MatchesInvalidCast`（5175–5208）。
    fn matches_invalid_cast(
        call: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        expected_type: &str,
        _aliases_obj: &HashSet<i32>,
        aliases_type: &HashSet<i32>,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
            return false;
        };
        let mut types = 0i32;
        let mut objects = 0i32;
        let mut actual = String::new();
        for argument in arguments.iter() {
            let arc = Arc::new(argument.clone());
            let type_name = Self::try_type_name(&arc, definitions, type_locals);
            let is_alias_type = Self::try_local_id(&arc, definitions)
                .is_some_and(|type_id| aliases_type.contains(&type_id));
            if type_name.is_some() || is_alias_type {
                types += 1;
                actual = match type_name {
                    Some(name) if !name.is_empty() => name,
                    _ => expected_type.to_string(),
                };
                continue;
            }
            if matches!(
                SemanticDefinitions::deref(&arc, definitions).kind,
                SemanticExpressionKind::Unknown { .. }
            ) {
                continue;
            }
            objects += 1;
        }
        types == 1 && objects >= 1 && actual == expected_type
    }

    /// C# `ApplyProvenCastClasses`（1247–1550，包括其局部函数
    /// `SameCastSubject` / `FollowEmptyBranches` / `TryFindNullBypassGuard`）。
    fn apply_proven_cast_classes(
        mut method: SemanticMethod,
        proven_casts: &[ProvenCast],
        layout: Option<&dyn IStaticFieldLookup>,
        folded: &mut i32,
    ) -> SemanticMethod {
        if proven_casts.is_empty() {
            return method;
        }
        // C# `layout as IInstanceFieldLookup`（`IsValueType` 判据）。
        let fields = layout
            .and_then(|layout| layout.instance_fields_lookup())
            .map(|fields| fields as &dyn IInstanceFieldLookup);
        let mut assigned_locals: IndexMap<i32, i32> = IndexMap::new();
        let mut assigned_params: HashSet<i32> = HashSet::new();
        let mut next_local_id: i32 = 1;
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        *assigned_locals.entry(*id).or_default() += 1;
                    }
                    SemanticExpressionKind::Parameter { index, .. } => {
                        assigned_params.insert(*index);
                    }
                    _ => {}
                }
            }
            for expr in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                    && *id < 1_000_000
                    && *id >= next_local_id
                {
                    next_local_id = id + 1;
                }
            }
        }
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let mut by_block: IndexMap<i32, ProvenCast> = IndexMap::new();
        for cast in proven_casts {
            if blocks.contains_key(&cast.block_id) {
                by_block.insert(cast.block_id, cast.clone());
            }
        }
        if by_block.is_empty() {
            return method;
        }
        // 合并连续两步的同 (obj, T) 检查链（如 depth 检查块 → hierarchy 检查块）。
        let mut consumed_as_continuation: HashSet<i32> = HashSet::new();
        for cast in by_block.values() {
            if let Some(next_cast) = by_block.get(&cast.success_block_id)
                && Self::same_cast_subject(&cast.obj, &next_cast.obj)
                && TypeKey::same_definition(&cast.target_type, &next_cast.target_type)
            {
                consumed_as_continuation.insert(next_cast.block_id);
            }
        }
        let mut chains: Vec<(i32, i32, i32, Arc<SemanticExpression>, TypeKey)> = Vec::new();
        for cast in by_block.values() {
            if consumed_as_continuation.contains(&cast.block_id) {
                continue;
            }
            let mut last_check = cast.block_id;
            let mut exit = cast.success_block_id;
            let mut guard = 0;
            while guard < 4 {
                guard += 1;
                let Some(next_cast) = by_block.get(&exit).cloned() else {
                    break;
                };
                if !(Self::same_cast_subject(&cast.obj, &next_cast.obj)
                    && TypeKey::same_definition(&cast.target_type, &next_cast.target_type))
                {
                    break;
                }
                last_check = next_cast.block_id;
                exit = next_cast.success_block_id;
            }
            chains.push((
                cast.block_id,
                last_check,
                exit,
                cast.obj.clone(),
                cast.target_type.clone(),
            ));
        }
        let mut changed_any = false;
        for (entry_block_id, last_check_block_id, exit_block_id, raw_obj, target_type) in chains {
            let obj = Self::peel_conversions(&raw_obj);
            if !matches!(
                obj.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) || target_type.name.is_empty()
                || (target_type.namespace.as_ref() == "System"
                    && target_type.name.as_ref() == "Object")
                || SharedGenericUseFolding::is_type_parameter(&target_type)
                || fields
                    .is_some_and(|fields| fields.is_value_type(&target_type, None) == Some(true))
            {
                continue;
            }
            let assigned_too_much = match &obj.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    assigned_locals.get(id).copied().unwrap_or(0) > 1
                }
                SemanticExpressionKind::Parameter { index, .. } => assigned_params.contains(index),
                _ => false,
            };
            if assigned_too_much {
                continue;
            }
            if let TypeConstraint::ManagedReference {
                ty: Some(already), ..
            } = &obj.ty
                && TypeKey::same_definition(already, &target_type)
            {
                continue;
            }
            let current_blocks: IndexMap<i32, SemanticBlock> =
                method.blocks.iter().map(|b| (b.id, b.clone())).collect();
            if !current_blocks.contains_key(&entry_block_id) {
                continue;
            }
            let preds = SemanticFlow::predecessors(&method, true, None);
            let (anchor_block_id, target_next_block_id) = match Self::try_find_null_bypass_guard(
                entry_block_id,
                exit_block_id,
                &obj,
                &current_blocks,
                &preds,
            ) {
                Some((null_guard_block_id, join_block_id)) => (null_guard_block_id, join_block_id),
                None => (last_check_block_id, exit_block_id),
            };
            let Some(anchor_block) = current_blocks.get(&anchor_block_id).cloned() else {
                continue;
            };
            if anchor_block.statements.is_empty() {
                continue;
            }
            let last_kind = &anchor_block.statements[anchor_block.statements.len() - 1].kind;
            if !matches!(
                last_kind,
                SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. }
            ) {
                continue;
            }
            let cast_constraint = TypeConstraint::ManagedReference {
                ty: Some(target_type.clone()),
                evidence: obj.evidence.clone(),
            };
            let preferred_name = match &obj.kind {
                SemanticExpressionKind::Local { preferred_name, .. } => preferred_name.clone(),
                _ => None,
            };
            let mut cast_local = (*obj).clone();
            cast_local.kind = SemanticExpressionKind::Local {
                id: next_local_id,
                preferred_name,
                ssa_identity: 0,
            };
            next_local_id += 1;
            cast_local.ty = cast_constraint.clone();
            let cast_local = Arc::new(cast_local);
            let cast_assign = SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: cast_local.clone(),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("cast"),
                            operand: obj.clone(),
                        },
                        ty: cast_constraint.clone(),
                        evidence: obj.evidence.clone(),
                    }),
                },
                evidence: obj.evidence.clone(),
            };
            // 预演锚点改写与可达裁剪，核验锚点严格支配区域里确实存在对 obj 的读取后再提交。
            let mut trial_statements: Vec<SemanticStatement> =
                anchor_block.statements[..anchor_block.statements.len() - 1].to_vec();
            trial_statements.push(cast_assign);
            trial_statements.push(SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: target_next_block_id,
                },
                evidence: anchor_block
                    .statements
                    .last()
                    .map(|s| s.evidence.clone())
                    .unwrap_or_else(|| obj.evidence.clone()),
            });
            let mut trial_rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            trial_rewritten.insert(
                anchor_block_id,
                SemanticBlock::with_exception_successors(
                    anchor_block_id,
                    trial_statements,
                    anchor_block.exception_successors.clone(),
                ),
            );
            let trial_method = SemanticReachability::keep_reachable(&method, &trial_rewritten);
            let dominators = SemanticDominators::compute(&trial_method);
            let mut replaced_in_dominated: IndexMap<i32, SemanticBlock> = IndexMap::new();
            // `map_statement` 的回调只要求 `Fn`，计数走 Cell（本文件既有约定）。
            let read_replacements = std::cell::Cell::new(0i32);
            for block in trial_method.blocks.iter() {
                if block.id == anchor_block_id || !dominators.dominates(anchor_block_id, block.id) {
                    continue;
                }
                let mut block_changed = false;
                let stmts: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        let next_stmt =
                            SemanticExpressionMap::map_statement(statement, &|expression| {
                                if Self::same_cast_subject(&expression, &obj) {
                                    read_replacements.set(read_replacements.get() + 1);
                                    cast_local.clone()
                                } else {
                                    expression
                                }
                            });
                        if next_stmt != *statement {
                            block_changed = true;
                        }
                        next_stmt
                    })
                    .collect();
                if block_changed {
                    replaced_in_dominated.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            stmts,
                            block.exception_successors.clone(),
                        ),
                    );
                }
            }
            if read_replacements.get() == 0 {
                continue;
            }
            method = SemanticReachability::keep_reachable(&trial_method, &replaced_in_dominated);
            *folded += 1;
            changed_any = true;
        }
        let _ = changed_any;
        method
    }

    /// C# `SameCastSubject`（1470–1476）。
    fn same_cast_subject(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    /// C# `FollowEmptyBranches`（1478–1495）。
    fn follow_empty_branches(
        start_block_id: i32,
        all_blocks: &IndexMap<i32, SemanticBlock>,
    ) -> i32 {
        let mut cur = start_block_id;
        for _ in 0..4 {
            if let Some(blk) = all_blocks.get(&cur)
                && blk.statements.len() == 1
                && let SemanticStatementKind::Branch { target_block: next } =
                    &blk.statements[0].kind
                && *next != cur
            {
                cur = *next;
                continue;
            }
            break;
        }
        cur
    }

    /// C# `TryFindNullBypassGuard`（1497–1549）。
    fn try_find_null_bypass_guard(
        check_entry_block_id: i32,
        check_exit_block_id: i32,
        obj: &Arc<SemanticExpression>,
        all_blocks: &IndexMap<i32, SemanticBlock>,
        preds: &IndexMap<i32, Vec<i32>>,
    ) -> Option<(i32, i32)> {
        let mut cur = check_entry_block_id;
        for _ in 0..3 {
            let incoming = preds.get(&cur)?;
            if incoming.len() != 1 {
                return None;
            }
            let pred_id = incoming[0];
            let pred_block = all_blocks.get(&pred_id)?;
            if pred_block.statements.len() == 1
                && let SemanticStatementKind::Branch { target_block: next } =
                    &pred_block.statements[0].kind
                && *next == cur
            {
                cur = pred_id;
                continue;
            }
            let Some(last) = pred_block.statements.last() else {
                return None;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            else {
                return None;
            };
            let (tested, when_null, when_not_null) =
                Self::try_object_null_test_branch(condition, *true_block, *false_block)?;
            if when_not_null != cur
                || !Self::same_cast_subject(&Self::peel_conversions(&tested), obj)
            {
                return None;
            }
            let null_dest = Self::follow_empty_branches(when_null, all_blocks);
            let ok_dest = Self::follow_empty_branches(check_exit_block_id, all_blocks);
            if null_dest != ok_dest {
                return None;
            }
            return Some((pred_id, null_dest));
        }
        None
    }

    /// C# `TryObjectNullTest`（ClassChecks.cs 138–159）；姊妹文件里的私有
    /// 同名方法跨模块不可见，故就地呈现（与 `try_null_test` 2778 不同）。
    fn try_object_null_test_branch(
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
    ) -> Option<(Arc<SemanticExpression>, i32, i32)> {
        let peeled = Self::peel_conversions(condition);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let (candidate, other) = if Self::is_zero_constant(right) {
            (left.clone(), right.clone())
        } else {
            (right.clone(), left.clone())
        };
        let candidate = Self::peel_conversions(&candidate);
        if !Self::is_zero_constant(&other)
            || !matches!(
                candidate.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
        {
            return None;
        }
        let (when_null, when_not_null) = if operator.as_ref() == "==" {
            (true_block, false_block)
        } else {
            (false_block, true_block)
        };
        Some((candidate, when_null, when_not_null))
    }

    /// C# `FoldInlinedIsInstClass`（1563–1649）。
    fn fold_inlined_is_inst_class(
        method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
        method_type_locals: &TypeLocals,
        folded: &mut i32,
    ) -> SemanticMethod {
        let Some(hierarchy) = layout.and_then(|l| l.type_hierarchy_displacement()) else {
            return method;
        };
        let Some(depth) = layout.and_then(|l| l.type_hierarchy_depth_displacement()) else {
            return method;
        };
        let Some(pointer_size) = layout.and_then(|l| l.pointer_size()) else {
            return method;
        };
        if pointer_size <= 0 {
            return method;
        }
        let definitions = SemanticDefinitions::collect(&method);
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let mut predecessors: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                *predecessors.entry(successor).or_default() += 1;
            }
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let reaching = Self::reaching_type_locals(&method);
        for block in &method.blocks {
            let scoped =
                Self::scoped_type_locals_in(block, method_type_locals, reaching.get(&block.id));
            // 多个 catch 子句 / switch 各臂复用同一枚寄存器：本块内最后一次赋值为准。
            let block_definitions = Self::block_definitions(&definitions, block);
            let Some(last) = block.statements.last().cloned() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition: branch_condition,
                true_block: branch_true,
                false_block: branch_false,
            } = &last.kind
            else {
                continue;
            };
            let (branch_condition, branch_true, branch_false) =
                (branch_condition.clone(), *branch_true, *branch_false);
            let Some((obj, type_name, deep_block, shallow_block)) = Self::try_depth_test(
                &branch_condition,
                branch_true,
                branch_false,
                &block_definitions,
                &scoped,
                depth,
            ) else {
                continue;
            };
            if deep_block == shallow_block
                || predecessors.get(&deep_block).copied().unwrap_or(0) != 1
            {
                continue;
            }
            let Some(hierarchy_block) = blocks.get(&deep_block).cloned() else {
                continue;
            };
            if !hierarchy_block.exception_successors.is_empty() {
                continue;
            }
            let Some(hierarchy_last) = hierarchy_block.statements.last().cloned() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition: hierarchy_condition,
                true_block: hierarchy_true,
                false_block: hierarchy_false,
            } = &hierarchy_last.kind
            else {
                continue;
            };
            let (hierarchy_condition, hierarchy_true, hierarchy_false) = (
                hierarchy_condition.clone(),
                *hierarchy_true,
                *hierarchy_false,
            );
            let arm_definitions = Self::block_definitions(&block_definitions, &hierarchy_block);
            let Some((hierarchy_obj, hierarchy_type, ok_block, mismatch_block)) =
                Self::try_hierarchy_test(
                    &hierarchy_condition,
                    hierarchy_true,
                    hierarchy_false,
                    &arm_definitions,
                    &scoped,
                    hierarchy,
                    pointer_size,
                )
            else {
                continue;
            };
            if !Self::failures_converge(shallow_block, mismatch_block, &blocks)
                || ok_block == mismatch_block
                || type_name != hierarchy_type
                || !Self::same_object(&obj, &hierarchy_obj, &arm_definitions)
                || !hierarchy_block.statements[..hierarchy_block.statements.len() - 1]
                    .iter()
                    .all(Self::is_pure_assignment)
            {
                continue;
            }
            let Some(ty) = Self::try_type_key_from_name(
                &branch_condition,
                &block_definitions,
                &scoped,
                depth,
                &type_name,
            ) else {
                continue;
            };
            if Self::is_primitive(&ty) {
                continue;
            }
            let evidence = last.evidence.union(&hierarchy_last.evidence);
            let as_type = TypeConstraint::ManagedReference {
                ty: Some(ty),
                evidence: evidence.clone(),
            };
            // 第二块并进第一块后排在深度检查之前；select 预读按 AsSelect 改写成 as。
            let moved: Vec<SemanticStatement> = hierarchy_block.statements
                [..hierarchy_block.statements.len() - 1]
                .iter()
                .map(|statement| {
                    Self::as_select(
                        statement,
                        &obj,
                        &type_name,
                        &as_type,
                        &arm_definitions,
                        &scoped,
                        hierarchy,
                        pointer_size,
                    )
                })
                .collect();
            let test = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("!="),
                    left: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("as"),
                            operand: obj.clone(),
                        },
                        ty: as_type.clone(),
                        evidence: evidence.clone(),
                    }),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::Null,
                            written_to_register: false,
                        },
                        ty: as_type.clone(),
                        evidence: evidence.clone(),
                    }),
                },
                ty: TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: evidence.clone(),
            });
            let mut statements: Vec<SemanticStatement> =
                block.statements[..block.statements.len() - 1].to_vec();
            statements.extend(moved);
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: test,
                    true_block: ok_block,
                    false_block: shallow_block,
                },
                evidence: evidence.clone(),
            });
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
            *folded += 1;
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `AsSelect`（1652–1678）。
    #[allow(clippy::too_many_arguments)]
    fn as_select(
        statement: &SemanticStatement,
        obj: &Arc<SemanticExpression>,
        type_name: &str,
        as_type: &TypeConstraint,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> SemanticStatement {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return statement.clone();
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return statement.clone();
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return statement.clone();
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return statement.clone();
        }
        let condition = Arc::new(arguments[0].clone());
        let when_true = Arc::new(arguments[1].clone());
        let when_false = Arc::new(arguments[2].clone());
        let Some((tested, tested_type, equal_is_true)) = Self::try_hierarchy_condition(
            &condition,
            definitions,
            type_locals,
            hierarchy_offset,
            pointer_size,
        ) else {
            return statement.clone();
        };
        if tested_type != type_name || !Self::same_object(&tested, obj, definitions) {
            return statement.clone();
        }
        let (selected, other) = if equal_is_true {
            (when_true, when_false)
        } else {
            (when_false, when_true)
        };
        if Self::is_zero_constant(&other) && Self::same_object(&selected, obj, definitions) {
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("as"),
                            operand: obj.clone(),
                        },
                        ty: as_type.clone(),
                        evidence: statement.evidence.clone(),
                    }),
                },
                evidence: statement.evidence.clone(),
            }
        } else {
            statement.clone()
        }
    }

    /// C# `FoldInlinedIsInstSelect`（1847–2152）；`s_traceIsInst` 诊断省略（见簇头 NOTE）。
    fn fold_inlined_is_inst_select(
        mut method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
        method_type_locals: &TypeLocals,
        folded: &mut i32,
    ) -> SemanticMethod {
        let Some(hierarchy) = layout.and_then(|l| l.type_hierarchy_displacement()) else {
            return method;
        };
        let Some(depth) = layout.and_then(|l| l.type_hierarchy_depth_displacement()) else {
            return method;
        };
        let Some(pointer_size) = layout.and_then(|l| l.pointer_size()) else {
            return method;
        };
        if pointer_size <= 0 {
            return method;
        }
        for _round in 0..2 {
            let method_definitions = SemanticDefinitions::collect(&method);
            let blocks: IndexMap<i32, SemanticBlock> =
                method.blocks.iter().map(|b| (b.id, b.clone())).collect();
            let mut predecessors: IndexMap<i32, i32> = IndexMap::new();
            for block in &method.blocks {
                for successor in SemanticReachability::successors(block) {
                    *predecessors.entry(successor).or_default() += 1;
                }
            }
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            let reaching = Self::reaching_type_locals(&method);
            for block in &method.blocks {
                let Some(last) = block.statements.last().cloned() else {
                    continue;
                };
                let SemanticStatementKind::ConditionalBranch {
                    condition: branch_condition,
                    true_block: branch_true,
                    false_block: branch_false,
                } = &last.kind
                else {
                    continue;
                };
                let (branch_condition, branch_true, branch_false) =
                    (branch_condition.clone(), *branch_true, *branch_false);
                let evidence = last.evidence.clone();
                let scoped =
                    Self::scoped_type_locals_in(block, method_type_locals, reaching.get(&block.id));
                let definitions = Self::block_definitions(&method_definitions, block);
                let tail = |statements: &[SemanticStatement]| -> Vec<SemanticStatement> {
                    statements[..statements.len() - 1].to_vec()
                };

                // 第一步：深度比较 + select，空臂即 null → `joinLocal = obj as T`。
                // select 臂的局部经 φ 拷贝块汇合时看穿那一层（TryJoinThroughCopy）。
                if let Some((obj, type_name, deep_block, shallow_block)) = Self::try_depth_test(
                    &branch_condition,
                    branch_true,
                    branch_false,
                    &definitions,
                    &scoped,
                    depth,
                ) && deep_block != shallow_block
                    && predecessors.get(&deep_block).copied().unwrap_or(0) == 1
                    && let Some(select_block) = blocks.get(&deep_block).cloned()
                    && select_block.exception_successors.is_empty()
                {
                    let arm_definitions = Self::block_definitions(&definitions, &select_block);
                    if let Some((target, select_obj, select_type, join, null_fallback)) =
                        Self::try_select_arm(
                            &select_block,
                            &arm_definitions,
                            &scoped,
                            hierarchy,
                            pointer_size,
                        )
                        && Self::is_zero_constant(&null_fallback)
                        && type_name == select_type
                        && Self::same_object(&obj, &select_obj, &arm_definitions)
                    {
                        let (join_local, real_join) =
                            Self::try_join_through_copy(join, &blocks, &target, &predecessors);
                        if let Some(null_join) =
                            Self::try_null_arm(shallow_block, &blocks, &join_local)
                            && null_join == real_join
                            && let Some(ty) = Self::try_type_key_from_name(
                                &branch_condition,
                                &definitions,
                                &scoped,
                                depth,
                                &type_name,
                            )
                            && !Self::is_primitive(&ty)
                        {
                            let as_type = TypeConstraint::ManagedReference {
                                ty: Some(ty),
                                evidence: evidence.clone(),
                            };
                            let mut new_target = (*join_local).clone();
                            new_target.ty = as_type.clone();
                            let mut statements = tail(&block.statements);
                            statements.extend(
                                select_block.statements[..select_block.statements.len() - 2]
                                    .iter()
                                    .cloned(),
                            );
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(new_target),
                                    value: Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::Unary {
                                            operator: Arc::from("as"),
                                            operand: obj.clone(),
                                        },
                                        ty: as_type.clone(),
                                        evidence: evidence.clone(),
                                    }),
                                },
                                evidence: evidence.clone(),
                            });
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Branch {
                                    target_block: real_join,
                                },
                                evidence: evidence.clone(),
                            });
                            rewritten.insert(
                                block.id,
                                SemanticBlock::with_exception_successors(
                                    block.id,
                                    statements,
                                    block.exception_successors.clone(),
                                ),
                            );
                            Self::retype_null_arm(
                                shallow_block,
                                &blocks,
                                &join_local,
                                &as_type,
                                &mut rewritten,
                            );
                            Self::retype_zero_assignments(
                                &method,
                                &join_local,
                                &as_type,
                                &mut rewritten,
                            );
                            *folded += 1;
                            continue;
                        }
                    }
                }

                // 失败臂不是 null，而是同一个后备值：`r = (obj as T) ?? fallback`。
                if let Some((fall_obj, fall_type_name, fall_deep, fall_shallow)) =
                    Self::try_depth_test(
                        &branch_condition,
                        branch_true,
                        branch_false,
                        &definitions,
                        &scoped,
                        depth,
                    )
                    && fall_deep != fall_shallow
                    && predecessors.get(&fall_deep).copied().unwrap_or(0) == 1
                    && let Some(fall_select) = blocks.get(&fall_deep).cloned()
                    && fall_select.exception_successors.is_empty()
                {
                    let arm_definitions = Self::block_definitions(&definitions, &fall_select);
                    if let Some((
                        fall_target,
                        fall_select_obj,
                        fall_select_type,
                        fall_join,
                        fallback,
                    )) = Self::try_select_arm(
                        &fall_select,
                        &arm_definitions,
                        &scoped,
                        hierarchy,
                        pointer_size,
                    ) && !Self::is_zero_constant(&fallback)
                        && fall_type_name == fall_select_type
                        && Self::same_object(&fall_obj, &fall_select_obj, &arm_definitions)
                    {
                        let (fall_join_local, fall_real_join) = Self::try_join_through_copy(
                            fall_join,
                            &blocks,
                            &fall_target,
                            &predecessors,
                        );
                        if let Some(fall_null_join) = Self::try_fallback_arm(
                            fall_shallow,
                            &blocks,
                            &fall_join_local,
                            &fallback,
                        ) && fall_null_join == fall_real_join
                            && let Some(fall_type) = Self::try_type_key_from_name(
                                &branch_condition,
                                &definitions,
                                &scoped,
                                depth,
                                &fall_type_name,
                            )
                            && !Self::is_primitive(&fall_type)
                        {
                            let as_type = TypeConstraint::ManagedReference {
                                ty: Some(fall_type),
                                evidence: evidence.clone(),
                            };
                            let coalesced = Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Binary {
                                    operator: Arc::from("??"),
                                    left: Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::Unary {
                                            operator: Arc::from("as"),
                                            operand: fall_obj.clone(),
                                        },
                                        ty: as_type.clone(),
                                        evidence: evidence.clone(),
                                    }),
                                    right: fallback.clone(),
                                },
                                ty: as_type.clone(),
                                evidence: evidence.clone(),
                            });
                            let mut new_target = (*fall_join_local).clone();
                            new_target.ty = as_type.clone();
                            let mut statements = tail(&block.statements);
                            statements.extend(
                                fall_select.statements[..fall_select.statements.len() - 2]
                                    .iter()
                                    .cloned(),
                            );
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(new_target),
                                    value: coalesced,
                                },
                                evidence: evidence.clone(),
                            });
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Branch {
                                    target_block: fall_real_join,
                                },
                                evidence: evidence.clone(),
                            });
                            rewritten.insert(
                                block.id,
                                SemanticBlock::with_exception_successors(
                                    block.id,
                                    statements,
                                    block.exception_successors.clone(),
                                ),
                            );
                            *folded += 1;
                            continue;
                        }
                    }
                }

                // 布尔形：深度够 → r = (槽 == T) ? 1 : 0，深度不够 → r = 0。
                if let Some((bool_obj, bool_type_name, bool_deep, bool_shallow)) =
                    Self::try_depth_test(
                        &branch_condition,
                        branch_true,
                        branch_false,
                        &definitions,
                        &scoped,
                        depth,
                    )
                    && bool_deep != bool_shallow
                    && predecessors.get(&bool_deep).copied().unwrap_or(0) == 1
                    && let Some(bool_block) = blocks.get(&bool_deep).cloned()
                    && bool_block.exception_successors.is_empty()
                {
                    let arm_definitions = Self::block_definitions(&definitions, &bool_block);
                    if let Some((bool_target, bool_select_obj, bool_select_type, bool_join)) =
                        Self::try_boolean_select_arm(
                            &bool_block,
                            &arm_definitions,
                            &scoped,
                            hierarchy,
                            pointer_size,
                        )
                        && bool_type_name == bool_select_type
                        && Self::same_object(&bool_obj, &bool_select_obj, &arm_definitions)
                    {
                        let (bool_join_local, bool_real_join) = Self::try_join_through_copy(
                            bool_join,
                            &blocks,
                            &bool_target,
                            &predecessors,
                        );
                        if let Some(bool_null_join) =
                            Self::try_null_arm(bool_shallow, &blocks, &bool_join_local)
                            && bool_null_join == bool_real_join
                            && let Some(bool_type) = Self::try_type_key_from_name(
                                &branch_condition,
                                &definitions,
                                &scoped,
                                depth,
                                &bool_type_name,
                            )
                            && !Self::is_primitive(&bool_type)
                        {
                            let mut statements = tail(&block.statements);
                            statements
                                .extend(Self::keep_pure_assigns_except(&bool_block, &bool_target));
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: bool_join_local.clone(),
                                    value: Self::type_is_test(&bool_obj, &bool_type, &evidence),
                                },
                                evidence: evidence.clone(),
                            });
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Branch {
                                    target_block: bool_real_join,
                                },
                                evidence: evidence.clone(),
                            });
                            rewritten.insert(
                                block.id,
                                SemanticBlock::with_exception_successors(
                                    block.id,
                                    statements,
                                    block.exception_successors.clone(),
                                ),
                            );
                            *folded += 1;
                            continue;
                        }
                    }
                }

                // 布尔结果插进了后续用户分支（深度够的块写 dest 后结尾是用户的下一个比较）。
                if let Some((inter_obj, inter_type_name, inter_deep, inter_shallow)) =
                    Self::try_depth_test(
                        &branch_condition,
                        branch_true,
                        branch_false,
                        &definitions,
                        &scoped,
                        depth,
                    )
                    && inter_deep != inter_shallow
                    && predecessors.get(&inter_deep).copied().unwrap_or(0) == 1
                    && let Some(inter_block) = blocks.get(&inter_deep).cloned()
                    && inter_block.exception_successors.is_empty()
                    && let Some(inter_tail) = inter_block.statements.last().cloned()
                    && matches!(
                        inter_tail.kind,
                        SemanticStatementKind::ConditionalBranch { .. }
                    )
                {
                    let arm_definitions = Self::block_definitions(&definitions, &inter_block);
                    let SemanticStatementKind::ConditionalBranch {
                        condition: inter_tail_condition,
                        ..
                    } = &inter_tail.kind
                    else {
                        continue;
                    };
                    let inter_tail_condition = inter_tail_condition.clone();
                    if let Some((inter_target, inter_select_obj, inter_select_type)) =
                        Self::try_boolean_hierarchy_assign(
                            &inter_block,
                            &arm_definitions,
                            &scoped,
                            hierarchy,
                            pointer_size,
                        )
                        && inter_type_name == inter_select_type
                        && Self::same_object(&inter_obj, &inter_select_obj, &arm_definitions)
                        && Self::shallow_region_is_interleaved(
                            inter_shallow,
                            inter_deep,
                            &inter_tail_condition,
                            &blocks,
                            &arm_definitions,
                        )
                        && let Some(inter_type) = Self::try_type_key_from_name(
                            &branch_condition,
                            &definitions,
                            &scoped,
                            depth,
                            &inter_type_name,
                        )
                        && !Self::is_primitive(&inter_type)
                    {
                        let mut statements = tail(&block.statements);
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: inter_target.clone(),
                                value: Self::type_is_test(&inter_obj, &inter_type, &evidence),
                            },
                            evidence: evidence.clone(),
                        });
                        statements.push(inter_tail.clone());
                        rewritten.insert(
                            block.id,
                            SemanticBlock::with_exception_successors(
                                block.id,
                                statements,
                                block.exception_successors.clone(),
                            ),
                        );
                        *folded += 1;
                        continue;
                    }
                }

                // 引用结果插进了后续用户分支：深度够的块写 r = select(槽 == T, obj, null)。
                if let Some((ref_obj, ref_type_name, ref_deep, ref_shallow)) = Self::try_depth_test(
                    &branch_condition,
                    branch_true,
                    branch_false,
                    &definitions,
                    &scoped,
                    depth,
                ) && ref_deep != ref_shallow
                    && predecessors.get(&ref_deep).copied().unwrap_or(0) == 1
                    && let Some(ref_block) = blocks.get(&ref_deep).cloned()
                    && ref_block.exception_successors.is_empty()
                    && let Some(ref_tail) = ref_block.statements.last().cloned()
                    && matches!(
                        ref_tail.kind,
                        SemanticStatementKind::ConditionalBranch { .. }
                    )
                {
                    let arm_definitions = Self::block_definitions(&definitions, &ref_block);
                    if let Some((ref_select, ref_select_obj, ref_select_type)) =
                        Self::try_interleaved_select(
                            &ref_block,
                            &arm_definitions,
                            &scoped,
                            hierarchy,
                            pointer_size,
                        )
                        && ref_type_name == ref_select_type
                        && Self::same_object(&ref_obj, &ref_select_obj, &arm_definitions)
                        && Self::shallow_region_is_interleaved(
                            ref_shallow,
                            ref_deep,
                            match &ref_tail.kind {
                                SemanticStatementKind::ConditionalBranch { condition, .. } => {
                                    condition
                                }
                                _ => unreachable!(),
                            },
                            &blocks,
                            &arm_definitions,
                        )
                        && let Some(ref_type) = Self::try_type_key_from_name(
                            &branch_condition,
                            &definitions,
                            &scoped,
                            depth,
                            &ref_type_name,
                        )
                        && !Self::is_primitive(&ref_type)
                    {
                        let as_type = TypeConstraint::ManagedReference {
                            ty: Some(ref_type),
                            evidence: evidence.clone(),
                        };
                        let SemanticStatementKind::Assign {
                            target: ref_target_source,
                            ..
                        } = &ref_block.statements[ref_select].kind
                        else {
                            continue;
                        };
                        let ref_target = ref_target_source.clone();
                        let mut new_target = (*ref_target).clone();
                        new_target.ty = as_type.clone();
                        let mapped: Vec<SemanticStatement> = ref_block.statements
                            [..ref_block.statements.len() - 1]
                            .iter()
                            .enumerate()
                            .map(|(index, statement)| {
                                if index == ref_select {
                                    SemanticStatement {
                                        kind: SemanticStatementKind::Assign {
                                            target: Arc::new(new_target.clone()),
                                            value: Arc::new(SemanticExpression {
                                                kind: SemanticExpressionKind::Unary {
                                                    operator: Arc::from("as"),
                                                    operand: ref_obj.clone(),
                                                },
                                                ty: as_type.clone(),
                                                evidence: evidence.clone(),
                                            }),
                                        },
                                        evidence: evidence.clone(),
                                    }
                                } else {
                                    statement.clone()
                                }
                            })
                            .collect();
                        let mut statements = tail(&block.statements);
                        statements.extend(mapped);
                        statements.push(ref_tail.clone());
                        rewritten.insert(
                            block.id,
                            SemanticBlock::with_exception_successors(
                                block.id,
                                statements,
                                block.exception_successors.clone(),
                            ),
                        );
                        Self::retype_zero_assignments(
                            &method,
                            &ref_target,
                            &as_type,
                            &mut rewritten,
                        );
                        *folded += 1;
                        continue;
                    }
                }

                // 第二步：`if (obj == null) r = null else r = obj as T` → `r = obj as T`。
                if let Some((tested, null_block, non_null_block)) =
                    Self::try_null_test(&branch_condition, branch_true, branch_false, &definitions)
                    && predecessors.get(&non_null_block).copied().unwrap_or(0) == 1
                    && let Some(as_block) = blocks.get(&non_null_block).cloned()
                    && as_block.exception_successors.is_empty()
                    && as_block.statements.len() >= 2
                {
                    let as_jump = as_block.statements[as_block.statements.len() - 1].clone();
                    let as_assign = as_block.statements[as_block.statements.len() - 2].clone();
                    if let SemanticStatementKind::Branch {
                        target_block: as_jump_target,
                    } = &as_jump.kind
                        && let SemanticStatementKind::Assign {
                            target: as_target,
                            value: as_value,
                        } = &as_assign.kind
                        && matches!(as_target.kind, SemanticExpressionKind::Local { .. })
                        && let SemanticExpressionKind::Unary {
                            operator: as_operator,
                            operand: as_operand,
                        } = &as_value.kind
                        && as_operator.as_ref() == "as"
                        && Self::same_object(&tested, as_operand, &definitions)
                        && as_block.statements[..as_block.statements.len() - 2]
                            .iter()
                            .all(Self::is_pure_assignment)
                    {
                        let as_jump_target = *as_jump_target;
                        let as_target_arc = as_target.clone();
                        let as_value_arc = as_value.clone();
                        let (as_join_local, as_real_join) = Self::try_join_through_copy(
                            as_jump_target,
                            &blocks,
                            &as_target_arc,
                            &predecessors,
                        );
                        if let Some(as_null_join) =
                            Self::try_null_arm(null_block, &blocks, &as_join_local)
                            && as_null_join == as_real_join
                        {
                            let mut new_target = (*as_join_local).clone();
                            new_target.ty = as_value_arc.ty.clone();
                            let mut statements = tail(&block.statements);
                            statements.extend(
                                as_block.statements[..as_block.statements.len() - 2]
                                    .iter()
                                    .cloned(),
                            );
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(new_target),
                                    value: as_value_arc.clone(),
                                },
                                evidence: as_assign.evidence.clone(),
                            });
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Branch {
                                    target_block: as_real_join,
                                },
                                evidence: as_jump.evidence.clone(),
                            });
                            rewritten.insert(
                                block.id,
                                SemanticBlock::with_exception_successors(
                                    block.id,
                                    statements,
                                    block.exception_successors.clone(),
                                ),
                            );
                            let as_join_id = match &as_join_local.kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => -1,
                            };
                            let as_target_id = match &as_target_arc.kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => -1,
                            };
                            if as_join_id != as_target_id {
                                Self::retype_zero_assignments(
                                    &method,
                                    &as_join_local,
                                    &as_value_arc.ty,
                                    &mut rewritten,
                                );
                            }
                            *folded += 1;
                        }
                    }
                }
            }
            if rewritten.is_empty() {
                break;
            }
            method = SemanticReachability::keep_reachable(&method, &rewritten);
        }
        method
    }

    /// C# `TrySelectArm`（2154–2201）。
    fn try_select_arm(
        block: &SemanticBlock,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        String,
        i32,
        Arc<SemanticExpression>,
    )> {
        if block.statements.len() < 2 {
            return None;
        }
        let jump = &block.statements[block.statements.len() - 1].kind;
        let SemanticStatementKind::Branch { target_block: join } = jump else {
            return None;
        };
        let assigned_stmt = &block.statements[block.statements.len() - 2].kind;
        let SemanticStatementKind::Assign { target, value } = assigned_stmt else {
            return None;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        if !block.statements[..block.statements.len() - 2]
            .iter()
            .all(Self::is_pure_assignment)
        {
            return None;
        }
        let condition = Arc::new(arguments[0].clone());
        let when_true = Arc::new(arguments[1].clone());
        let when_false = Arc::new(arguments[2].clone());
        let (hierarchy_obj, type_name, equal_is_true) = Self::try_hierarchy_condition(
            &condition,
            definitions,
            type_locals,
            hierarchy_offset,
            pointer_size,
        )?;
        let (picked, other) = if equal_is_true {
            (when_true, when_false)
        } else {
            (when_false, when_true)
        };
        if !Self::same_object_value(&hierarchy_obj, &picked, definitions) {
            return None;
        }
        Some((target.clone(), hierarchy_obj, type_name, *join, other))
    }

    /// C# `TryInterleavedSelect`（2207–2253）。
    fn try_interleaved_select(
        block: &SemanticBlock,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> Option<(usize, Arc<SemanticExpression>, String)> {
        let mut index: i32 = -1;
        let mut found_obj: Option<Arc<SemanticExpression>> = None;
        let mut found_type = String::new();
        for position in 0..block.statements.len().saturating_sub(1) {
            let statement = &block.statements[position];
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                if !Self::is_pure_assignment(statement) {
                    return None;
                }
                continue;
            };
            let is_select = matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "ssa.select" && arguments.len() == 3)
                && matches!(target.kind, SemanticExpressionKind::Local { .. });
            if is_select {
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind else {
                    unreachable!()
                };
                let condition = Arc::new(arguments[0].clone());
                let when_true = Arc::new(arguments[1].clone());
                let when_false = Arc::new(arguments[2].clone());
                let Some((hierarchy_obj, type_name, equal_is_true)) = Self::try_hierarchy_condition(
                    &condition,
                    definitions,
                    type_locals,
                    hierarchy_offset,
                    pointer_size,
                ) else {
                    return None;
                };
                let (picked, other) = if equal_is_true {
                    (when_true, when_false)
                } else {
                    (when_false, when_true)
                };
                if index >= 0
                    || !Self::same_object_value(&hierarchy_obj, &picked, definitions)
                    || !Self::is_zero_constant(&other)
                {
                    return None;
                }
                index = position as i32;
                found_obj = Some(hierarchy_obj);
                found_type = type_name;
                continue;
            }
            if !Self::is_pure_assignment(statement) {
                return None;
            }
        }
        if index >= 0 {
            Some((index as usize, found_obj?, found_type))
        } else {
            None
        }
    }

    /// C# `TryBooleanSelectArm`（2260–2293）。
    fn try_boolean_select_arm(
        block: &SemanticBlock,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        String,
        i32,
    )> {
        if block.statements.len() < 2 {
            return None;
        }
        let SemanticStatementKind::Branch { target_block: join } =
            &block.statements[block.statements.len() - 1].kind
        else {
            return None;
        };
        if !block.statements[..block.statements.len() - 1]
            .iter()
            .all(Self::is_pure_assignment)
        {
            return None;
        }
        let (target, obj, type_name) = Self::try_boolean_hierarchy_assign(
            block,
            definitions,
            type_locals,
            hierarchy_offset,
            pointer_size,
        )?;
        Some((target, obj, type_name, *join))
    }

    /// C# `TryBooleanHierarchyAssign`（2296–2331）。
    fn try_boolean_hierarchy_assign(
        block: &SemanticBlock,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, String)> {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                continue;
            }
            if let Some((obj, type_name)) = Self::try_boolean_hierarchy_value(
                value,
                definitions,
                type_locals,
                hierarchy_offset,
                pointer_size,
            ) {
                return Some((target.clone(), obj, type_name));
            }
        }
        None
    }

    /// C# `TryBooleanHierarchyValue`（2333–2374）。
    fn try_boolean_hierarchy_value(
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        hierarchy_offset: i64,
        pointer_size: i64,
    ) -> Option<(Arc<SemanticExpression>, String)> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && name.as_ref() == "ssa.select"
            && arguments.len() == 3
            && let Some((obj, type_name, equal_is_true)) = Self::try_hierarchy_condition(
                &Arc::new(arguments[0].clone()),
                definitions,
                type_locals,
                hierarchy_offset,
                pointer_size,
            )
        {
            let (picked, other) = if equal_is_true {
                (
                    Arc::new(arguments[1].clone()),
                    Arc::new(arguments[2].clone()),
                )
            } else {
                (
                    Arc::new(arguments[2].clone()),
                    Arc::new(arguments[1].clone()),
                )
            };
            return if Self::is_integer_one(&picked) && Self::is_zero_constant(&other) {
                Some((obj, type_name))
            } else {
                None
            };
        }
        let (obj, type_name, is_equal) = Self::try_hierarchy_condition(
            value,
            definitions,
            type_locals,
            hierarchy_offset,
            pointer_size,
        )?;
        if is_equal {
            Some((obj, type_name))
        } else {
            None
        }
    }

    /// C# `KeepPureAssignsExcept`（2376–2398）。
    fn keep_pure_assigns_except(
        block: &SemanticBlock,
        dest: &Arc<SemanticExpression>,
    ) -> Vec<SemanticStatement> {
        let dest_id = match &dest.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return Vec::new(),
        };
        let mut kept: Vec<SemanticStatement> = Vec::new();
        for statement in block.statements.iter() {
            if matches!(
                statement.kind,
                SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. }
            ) {
                break;
            }
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && *id == dest_id
            {
                continue;
            }
            if Self::is_pure_assignment(statement) {
                kept.push(statement.clone());
            }
        }
        kept
    }

    /// C# `ShallowRegionIsInterleaved`（2404–2476）；`deepTail` 只用其 Condition。
    fn shallow_region_is_interleaved(
        shallow_id: i32,
        deep_id: i32,
        deep_tail_condition: &Arc<SemanticExpression>,
        blocks: &IndexMap<i32, SemanticBlock>,
        definitions: &Definitions,
    ) -> bool {
        let Some(shallow) = blocks.get(&shallow_id) else {
            return false;
        };
        if !shallow.exception_successors.is_empty() {
            return false;
        }
        let Some(shallow_tail) = shallow.statements.last() else {
            return false;
        };
        let SemanticStatementKind::ConditionalBranch {
            condition: shallow_tail_condition,
            ..
        } = &shallow_tail.kind
        else {
            return false;
        };
        if !shallow.statements[..shallow.statements.len() - 1]
            .iter()
            .all(Self::is_pure_assignment)
            || !Self::try_same_or_inverted_compare(
                deep_tail_condition,
                shallow_tail_condition,
                definitions,
            )
        {
            return false;
        }
        let mut deep_reachable: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![deep_id];
        while let Some(id) = pending.pop() {
            if !deep_reachable.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            for successor in SemanticReachability::successors(block) {
                pending.push(successor);
            }
        }
        let mut exclusive: Vec<i32> = vec![shallow_id];
        let mut seen: HashSet<i32> = HashSet::new();
        while let Some(id) = exclusive.pop() {
            if deep_reachable.contains(&id) || !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if !block.exception_successors.is_empty() {
                return false;
            }
            for statement in block.statements.iter() {
                if matches!(
                    statement.kind,
                    SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                ) {
                    continue;
                }
                if !Self::is_pure_assignment(statement) {
                    return false;
                }
            }
            for successor in SemanticReachability::successors(block) {
                if !deep_reachable.contains(&successor) {
                    exclusive.push(successor);
                }
            }
        }
        true
    }

    /// C# `TrySameOrInvertedCompare`（2478–2497）。
    fn try_same_or_inverted_compare(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let left_peeled = Self::peel_condition_code(&Self::peel_conversions(left), definitions);
        let right_peeled = Self::peel_condition_code(&Self::peel_conversions(right), definitions);
        let (
            SemanticExpressionKind::Binary {
                operator: left_op,
                left: left_left,
                right: left_right,
            },
            SemanticExpressionKind::Binary {
                operator: right_op,
                left: right_left,
                right: right_right,
            },
        ) = (&left_peeled.kind, &right_peeled.kind)
        else {
            return false;
        };
        if !Self::is_equality_operator(left_op) || !Self::is_equality_operator(right_op) {
            return false;
        }
        (Self::same_compare_operand(left_left, right_left, definitions)
            && Self::same_compare_operand(left_right, right_right, definitions))
            || (Self::same_compare_operand(left_left, right_right, definitions)
                && Self::same_compare_operand(left_right, right_left, definitions))
    }

    /// C# `IsEqualityOperator`（2499–2500）。
    fn is_equality_operator(op: &Arc<str>) -> bool {
        matches!(op.as_ref(), "==" | "!=" | "eq" | "ne")
    }

    /// C# `SameCompareOperand`（2502–2510）。
    /// NOTE(port): 末项 `StructuredEquality.Same` 在 Rust 无对应端口，降级为
    /// `SemanticDefinitions::structurally_equal`（与 `same_object_value` 同约定，
    /// 只会漏认不会误认）。
    fn same_compare_operand(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        Self::same_object(left, right, definitions)
            || (Self::is_zero_constant(left) && Self::is_zero_constant(right))
            || SemanticDefinitions::structurally_equal(
                &Self::peel_conversions(left),
                &Self::peel_conversions(right),
            )
    }
}
