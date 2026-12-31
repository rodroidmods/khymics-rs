//! Port of `Khymics.Decompiler/Semantics/HfaValuePacking.cs` (9,868 lines in
//! the wave plan; largest file in the wave).
//!
//! NOTE(port): `fold_leftover_lanes` 的完整引擎已落地（C# 154–1831：
//! `FoldLeftoverLanes`/`RewriteLeftover`/`CollectUntouchedZeroAggregates`/
//! `CollectConstructedAggregateTypes`/`RetypeFrameSpillAssigns` +
//! `FoldLeftoverExpression` 及其叶子助手），`rewrite_constructed` 的准备趟
//! （`SinkConstructionsIntoLaneWrites` 2104–2187、`HoldWholeBeforeLaneReads`/
//! `HoldWholeAcrossJoins` 1803–2096、`CollectDoubledSplatLocals` 1687–1749）
//! 与 census 助手（`CollectLostZeroLanes`/`CollectPackedRegisters`/
//! `CollectWideReadLocals`/`CollectLocalValues`）已落地。表达式改写核心
//! `RewriteConstructedCore`/`Rewrite` 簇（C# 2192–2931 的 Splice、4174–7811 的
//! `RewriteStatement`/`Rewrite`/`RewriteCall`/`RewriteIntrinsic`/
//! `TryPeelInsertedPart`/`TryFoldCompleteInsertNest`/`TrySumInsertedFloatLanes`/
//! `TrySplatInsertNest`/`TryPeelPermute*`/`RewriteBinary`/`RewriteField`/
//! `RewriteLambda`、7812–9376 的 `TryLaneWisePackedArithmetic`/
//! `TryPeelMixedHomogeneous`/`TryHomogeneousArithmetic`/`SimplifyConstructed`/
//! `TryComponentwise*`/`TryLiftFirstLane` 簇）已于本轮按文件顺序搬入并接进
//! `rewrite_constructed`。C# 的 `parts as IOperatorDeclarationLookup` /
//! `parts as IInstanceFieldLookup` 下转经 `IValueTypePartLookup` 的
//! `operator_declarations_lookup` / `instance_fields_lookup` 借用面取回同一对象
//! （`instance_fields_of`），`OperatorResult`/`DeclaresEveryOperator`/`TryPackedLane`/
//! `RewriteNewObject`/`TryHomogeneousWordShift`/`ReprojectFieldReceiver`/`FieldAtUnboxedOffset`
//! 的 lookup 面均已接线。公开签名与已移植的 `try_pack_*`/
//! `componentwise_return` 等保持既有形态
//! （`ImmutableArray<T>` -> `Arc<[T]>` / slices，`out` -> tuple/`Option`）。
//! `IL2CPP_TRACE_HFAPACK` 的逐句 dump 没有 Rust 对应（`semantic_dump` 只有
//! `type_name`），故 tracing 行未搬（不影响语义）。
//!
//! BIT-EXACTNESS: the deferred bodies construct HFA aggregates lane-by-lane
//! in AAPCS64 register order (v0..v3 for `float`/`double` HFA); when they
//! land, lane order and float constant materialisation (`0f` vs `0d`, see
//! `zero`) must be preserved exactly — see report.

use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticAbi, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::instance_offset_fields::InstanceOffsetFields;
use super::lane_inserts::LaneInserts;
use super::operator_declarations::IOperatorDeclarationLookup;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_forwarding::SemanticForwarding;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    AbiLayoutClassifier, IInstanceFieldLookup, IValueTypePartLookup, InstanceFieldBinding,
};
use super::semantic_value_stability::SemanticValueStability;
use super::unknown_store_folding::UnknownStoreFolding;
use super::virtual_dispatch_folding::VirtualDispatchFolding;
use super::wide_access_evidence::WideAccessEvidence;

pub struct HfaValuePacking;

/// C# `parts as IInstanceFieldLookup`：同一适配器对象兼实现两个 trait，
/// 经 `IValueTypePartLookup::instance_fields_lookup` 借用面取回实例字段面。
fn instance_fields_of(
    parts: Option<&dyn IValueTypePartLookup>,
) -> Option<&dyn IInstanceFieldLookup> {
    parts
        .and_then(|parts| parts.instance_fields_lookup())
        .map(|lookup| lookup as &dyn IInstanceFieldLookup)
}

/// C# nested `LaneUses` census: which (local, lane) pairs are read, and which
/// locals are ever read whole.
#[derive(Default)]
pub struct LaneUses {
    reads: HashMap<(i32, i64), i32>,
    whole: HashSet<i32>,
}

impl LaneUses {
    pub fn collect(method: &SemanticMethod) -> Self {
        let mut uses = LaneUses::default();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let roots = SemanticExpressionWalk::roots(statement);
            let assign_target = match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => Some(target.clone()),
                _ => None,
            };
            for root in &roots {
                if let Some(target) = &assign_target
                    && Arc::ptr_eq(root, target)
                {
                    // 赋值目标本身不是读；`t.x = …` 里接收者的子表达式仍按读算。
                    for child in SemanticExpressionWalk::children(root) {
                        uses.visit(&child);
                    }
                    continue;
                }
                uses.visit(root);
            }
        }
        uses
    }

    pub fn is_only_read(&self, local: i32, lane: i64) -> bool {
        !self.whole.contains(&local) && self.reads.get(&(local, lane)).copied().unwrap_or(0) <= 1
    }

    fn visit(&mut self, expression: &SemanticExpression) {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part"
                && arguments.len() >= 2
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. })
                && SemanticConstants::try_int64(&arguments[1]).is_some() =>
            {
                // C# 的 `when` 守卫带 TryInt64：下标非常量时整条不匹配，走下面的通用子表达式遍历。
                let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
                    unreachable!()
                };
                let index = SemanticConstants::try_int64(&arguments[1]).unwrap_or(0);
                *self.reads.entry((*id, index)).or_insert(0) += 1;
                for argument in arguments.iter().skip(1) {
                    self.visit(argument);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "insert.compound_part"
                && arguments.len() == 3
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. }) =>
            {
                self.visit(&arguments[1]);
                self.visit(&arguments[2]);
            }
            SemanticExpressionKind::Local { id, .. } => {
                self.whole.insert(*id);
            }
            _ => {
                for child in SemanticExpressionWalk::children(expression) {
                    self.visit(&child);
                }
            }
        }
    }
}

impl HfaValuePacking {
    pub fn homogeneous_count(ty: &TypeConstraint, abi: Option<&dyn AbiLayoutClassifier>) -> i32 {
        match abi {
            None => 1,
            Some(abi) => {
                let layout = abi.classify(ty);
                if layout.is_homogeneous_floating_aggregate()
                    && layout.homogeneous_element_count > 1
                {
                    layout.homogeneous_element_count
                } else {
                    1
                }
            }
        }
    }

    pub fn element_type(
        declared: &TypeConstraint,
        abi: Option<&dyn AbiLayoutClassifier>,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        use khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind;
        let width = match abi {
            Some(abi)
                if abi.classify(declared).homogeneous_element_kind
                    == Some(Aapcs64TypeKind::Float64) =>
            {
                64
            }
            _ => 32,
        };
        TypeConstraint::Float {
            width,
            evidence: evidence.clone(),
        }
    }

    pub fn zero(element_type: &TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
        let value = if matches!(element_type, TypeConstraint::Float { width: 64, .. }) {
            ConstValue::F64(0.0)
        } else {
            ConstValue::F32(0.0)
        };
        SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value,
                written_to_register: false,
            },
            ty: element_type.clone(),
            evidence: evidence.clone(),
        }
    }

    pub fn is_placeholder_component(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unknown { .. } => true,
            SemanticExpressionKind::Constant { value, .. } => match value {
                ConstValue::I32(v) => *v == 0,
                ConstValue::U32(v) => *v == 0,
                ConstValue::I64(v) => *v == 0,
                ConstValue::U64(v) => *v == 0,
                ConstValue::F32(v) => *v == 0.0,
                ConstValue::F64(v) => *v == 0.0,
                // C# 的 switch 只列了 int/uint/long/ulong/float/double（及字面量 0 同型）；
                // byte/sbyte/short/ushort/char 的 0 不算占位。
                _ => false,
            },
            _ => false,
        }
    }

    pub fn is_packed_value(expression: &SemanticExpression, declared: &TypeConstraint) -> bool {
        let Some(declared_key) = Self::type_key_of(declared) else {
            return false;
        };
        if let SemanticExpressionKind::NewObject { object_type, .. } = &expression.kind
            && khymics_core::model::TypeKey::same_definition(object_type, &declared_key)
        {
            return true;
        }
        Self::type_key_of(&expression.ty).is_some_and(|actual| {
            khymics_core::model::TypeKey::same_definition(&actual, &declared_key)
        }) && !matches!(
            &expression.kind,
            SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Unknown { .. }
        )
    }

    pub fn is_packed_value_with_abi(
        expression: &SemanticExpression,
        declared: &TypeConstraint,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> bool {
        if Self::is_packed_value(expression, declared) {
            return true;
        }
        let source = Self::homogeneous_count(&expression.ty, abi);
        let destination = Self::homogeneous_count(declared, abi);
        // 仅允许 C# 真实存在隐式截取的向量类型（Vector4 → Vector3/Vector2、Vector3 → Vector2）。
        abi.is_some()
            && destination > 1
            && source > destination
            && Self::type_key_of(&expression.ty).is_some_and(|source_key| {
                Self::type_key_of(declared).is_some_and(|declared_key| {
                    Self::is_vector_truncation(&source_key, &declared_key)
                })
            })
    }

    fn is_vector_truncation(
        source: &khymics_core::model::TypeKey,
        destination: &khymics_core::model::TypeKey,
    ) -> bool {
        source.namespace == destination.namespace
            && match source.name.as_ref() {
                "Vector4" => matches!(destination.name.as_ref(), "Vector3" | "Vector2"),
                "Vector3" => destination.name.as_ref() == "Vector2",
                _ => false,
            }
    }

    fn type_key_of(ty: &TypeConstraint) -> Option<khymics_core::model::TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        }
    }

    /// C# overload `FoldLeftoverLanes(method, abi, parts = null)`.
    pub fn fold_leftover_lanes(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> SemanticMethod {
        Self::fold_leftover_lanes_with_retyped(method, abi, parts).0
    }

    /// C# overload with `out int retypedFrameSpills` (Rust has no overloads).
    pub fn fold_leftover_lanes_with_retyped(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> (SemanticMethod, i32) {
        let untouched_zero_aggregates = collect_untouched_zero_aggregates(&method, abi);
        // 一趟里刚拼出的 Vector4 / Quaternion 或任意 2/3/4 路 HFA 结构体，同一趟的 zip/ext 还看不见。
        // 换位链是一层套一层，每趟把新构造交给下一趟，直到不再变化。
        let mut current = method;
        for _round in 0..6 {
            let state = LeftoverState {
                untouched_zero_aggregates: untouched_zero_aggregates.clone(),
                constructed_aggregates: collect_constructed_aggregate_types(&current, abi),
            };
            let next = rewrite_leftover(&current, abi, parts, &state);
            if next.blocks == current.blocks {
                break;
            }
            current = next;
        }
        retype_frame_spill_assigns(current, abi)
    }

    /// C# `RewriteConstructed`。
    pub fn rewrite_constructed(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> SemanticMethod {
        let trace = crate::cached_env!("IL2CPP_TRACE_PASSES") == Some("1");
        let mut last = std::time::Instant::now();
        let mut mark = |name: &str| {
            if trace {
                let now = std::time::Instant::now();
                eprintln!("[hfa {name}] {}ms", now.duration_since(last).as_millis());
                last = now;
            }
        };
        let method = sink_constructions_into_lane_writes(method, abi);
        mark("sink");
        let method = hold_whole_before_lane_reads(method, abi, parts);
        mark("holdWhole");
        // C# `parts as IOperatorDeclarationLookup`。
        let operators = parts
            .and_then(|parts| parts.operator_declarations_lookup())
            .map(|operators| operators as &dyn IOperatorDeclarationLookup);
        // census（C# ConstructedState 构造，1663–1679）。各项按需惰性计算。
        let state = ConstructedState {
            method: &method,
            abi,
            lost_zero_lanes: OnceCell::new(),
            lane_uses: OnceCell::new(),
            packed_registers: OnceCell::new(),
            wide_read_locals: OnceCell::new(),
            local_values: OnceCell::new(),
            operators,
            doubled_splat_locals: OnceCell::new(),
        };
        let result = rewrite_constructed_core(&method, abi, parts, &state);
        mark("core");
        result
    }

    /// C# `ImmutableArray<SemanticExpression>` in/out maps to slice/`Arc<[]>`.
    pub fn peel_leading_homogeneous_argument(
        arguments: &[SemanticExpression],
        lookup: Option<&dyn IInstanceFieldLookup>,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> Arc<[SemanticExpression]> {
        if arguments.len() < 2 {
            return Arc::from(arguments.to_vec());
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &arguments[0].ty else {
            return Arc::from(arguments.to_vec());
        };
        if !arguments
            .iter()
            .skip(1)
            .enumerate()
            .all(|(index, argument)| Self::is_lane_of_owner(argument, owner, index + 1))
        {
            return Arc::from(arguments.to_vec());
        }
        let Some(first) = Self::bind_leading_lane(arguments, owner, lookup, parts) else {
            return Arc::from(arguments.to_vec());
        };
        let mut peeled: Vec<SemanticExpression> = arguments.to_vec();
        peeled[0] = SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: first.key.clone(),
                receiver: Some(Arc::new(arguments[0].clone())),
                is_static: false,
            },
            ty: first.ty.clone(),
            evidence: arguments[0].evidence.clone(),
        };
        Arc::from(peeled)
    }

    fn is_lane_of_owner(
        argument: &SemanticExpression,
        owner: &khymics_core::model::TypeKey,
        index: usize,
    ) -> bool {
        match &argument.kind {
            SemanticExpressionKind::Field {
                key,
                is_static: false,
                ..
            } => khymics_core::model::TypeKey::same_definition(&key.declaring_type, owner),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part" && arguments.len() == 2 => {
                SemanticConstants::try_int64(&arguments[1]) == Some(index as i64)
                    && Self::type_key_of(&arguments[0].ty).is_some_and(|aggregate| {
                        khymics_core::model::TypeKey::same_definition(&aggregate, owner)
                    })
            }
            _ => false,
        }
    }

    fn bind_leading_lane(
        arguments: &[SemanticExpression],
        owner: &khymics_core::model::TypeKey,
        lookup: Option<&dyn IInstanceFieldLookup>,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> Option<super::semantic_resolvers::InstanceFieldBinding> {
        // 闭合实例上直接按实例取（ValueTuple<int, int> 的 Item1 是 int）。
        if owner.is_constructed()
            && (parts
                .and_then(|parts| parts.find_instance_field_by_layout_index(owner, 0, Some(owner)))
                .or_else(|| {
                    lookup.and_then(|lookup| lookup.find_instance_field(owner, 0, Some(owner)))
                })
                .is_some())
        {
            return parts
                .and_then(|parts| parts.find_instance_field_by_layout_index(owner, 0, Some(owner)))
                .or_else(|| {
                    lookup.and_then(|lookup| lookup.find_instance_field(owner, 0, Some(owner)))
                });
        }
        // ARM64 HFA 裸值寄存器总是占据结构体偏移 0，绝不可从 arguments[1] 倒推。
        if let Some(from_owner) = parts
            .and_then(|parts| parts.find_instance_field_by_layout_index(owner, 0, Some(owner)))
            .or_else(|| lookup.and_then(|lookup| lookup.find_instance_field(owner, 0, Some(owner))))
        {
            return Some(from_owner);
        }
        if let SemanticExpressionKind::Field { key, .. } = &arguments[1].kind {
            if let Some(from_declared) = parts
                .and_then(|parts| {
                    parts.find_instance_field_by_layout_index(
                        &key.declaring_type,
                        0,
                        Some(&key.declaring_type),
                    )
                })
                .or_else(|| {
                    lookup.and_then(|lookup| {
                        lookup.find_instance_field(
                            &key.declaring_type,
                            0,
                            Some(&key.declaring_type),
                        )
                    })
                })
            {
                return Some(from_declared);
            }
            let lane_name: Vec<Arc<str>> = vec![key.name.clone()];
            if Self::leading_homogeneous_lane_name(&lane_name).is_some()
                && let Some(adjacent) = lookup.and_then(|lookup| {
                    lookup.find_adjacent_instance_field(
                        &key.declaring_type,
                        &key.name,
                        -1,
                        Some(&key.declaring_type),
                    )
                })
            {
                return Some(adjacent);
            }
        }
        Self::homogeneous_lane_fallback(arguments, owner)
    }

    fn homogeneous_lane_fallback(
        arguments: &[SemanticExpression],
        owner: &khymics_core::model::TypeKey,
    ) -> Option<super::semantic_resolvers::InstanceFieldBinding> {
        let mut names: Vec<Arc<str>> = Vec::new();
        for argument in arguments.iter().skip(1) {
            let SemanticExpressionKind::Field { key, .. } = &argument.kind else {
                return None;
            };
            names.push(key.name.clone());
        }
        let leading = Self::leading_homogeneous_lane_name(&names)?;
        let declaring = match &arguments[1].kind {
            SemanticExpressionKind::Field { key, .. } => key.declaring_type.clone(),
            _ => owner.clone(),
        };
        Some(super::semantic_resolvers::InstanceFieldBinding {
            key: khymics_core::model::FieldKey::new(declaring, leading),
            ty: arguments[1].ty.clone(),
        })
    }

    pub fn leading_homogeneous_lane_name(subsequent: &[Arc<str>]) -> Option<Arc<str>> {
        Self::matches_lane_suffix(&["r", "g", "b", "a"], subsequent)
            .or_else(|| Self::matches_lane_suffix(&["x", "y", "z", "w"], subsequent))
    }

    fn matches_lane_suffix(lanes: &[&str], subsequent: &[Arc<str>]) -> Option<Arc<str>> {
        if subsequent.is_empty() || subsequent.len() >= lanes.len() {
            return None;
        }
        for (index, name) in subsequent.iter().enumerate() {
            if name.as_ref() != lanes[index + 1] {
                return None;
            }
        }
        Some(Arc::from(lanes[0]))
    }

    pub fn constructed_lane(
        field: &SemanticExpression,
        definitions: &IndexMap<i32, SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        Self::try_project_constructor_lane(field, definitions)
    }

    /// 同 `constructed_lane`，定义表用 Arc 版（避免整表深拷贝）。
    pub fn constructed_lane_arc(
        field: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        try_project_constructor_lane(field, definitions).map(Arc::new)
    }

    fn try_project_constructor_lane(
        field: &SemanticExpression,
        definitions: &IndexMap<i32, SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let (index, receiver) = match (&field.kind, Self::try_homogeneous_lane_index(field)) {
            (
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                },
                Some(index),
            ) => (index, receiver.clone()),
            _ => return None,
        };
        let host = Self::deref_value_map(&receiver, definitions);
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &host.kind
        else {
            return None;
        };
        if arguments.len() != Self::homogeneous_constructor_count(&object_type.name)
            || index as usize >= arguments.len()
        {
            return None;
        }
        let lane = Arc::new(arguments[index as usize].clone());
        if matches!(&receiver.kind, SemanticExpressionKind::Local { .. })
            && SemanticExpressionWalk::all(Some(&lane))
                .iter()
                .any(|expr| matches!(&expr.kind, SemanticExpressionKind::Call { .. }))
        {
            return None;
        }
        Some(lane)
    }

    fn try_homogeneous_lane_index(field: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::Field { key, .. } = &field.kind else {
            return None;
        };
        Self::homogeneous_lane_index(&key.name)
    }

    fn homogeneous_lane_index(name: &str) -> Option<i32> {
        match name {
            "x" | "r" => Some(0),
            "y" | "g" => Some(1),
            "z" | "b" => Some(2),
            "w" | "a" => Some(3),
            _ => None,
        }
    }

    fn homogeneous_constructor_count(name: &str) -> usize {
        match name {
            "Vector2" => 2,
            "Vector3" => 3,
            "Vector4" | "Quaternion" | "Color" => 4,
            _ => 0,
        }
    }

    /// 按值定义表看穿局部（值表版本；`SemanticDefinitions::deref` 的 Arc 表等价形）。
    fn deref_value_map(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        let mut seen: HashSet<i32> = HashSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if !seen.insert(*id) {
                break;
            }
            let Some(defined) = definitions.get(id) else {
                break;
            };
            current = Arc::new(defined.clone());
        }
        current
    }

    pub fn collect(method: &SemanticMethod) -> LaneUses {
        LaneUses::collect(method)
    }

    pub fn compound_part(
        aggregate: &SemanticExpression,
        index: i32,
        element: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.compound_part"),
                arguments: Arc::from(vec![
                    (*aggregate).clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(index as i64),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 32,
                            signedness: khymics_core::ir::Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: evidence.clone(),
                    },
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
            ty: element.clone(),
            evidence: evidence.clone(),
        })
    }

    pub fn create(
        declared: &TypeConstraint,
        components: &[SemanticExpression],
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let key = Self::type_key_of(declared)?;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: key,
                arguments: Arc::from(components.to_vec()),
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                members: Arc::from(Vec::new()),
                collection_items: Arc::from(Vec::new()),
            },
            ty: declared.clone(),
            evidence: evidence.clone(),
        }))
    }

    /// 紧跟在已打包 HFA 之后的其余 SIMD 分量实参（load.compound_part / load.register_lane /
    /// 成员读 / 单次赋值局部里的同类式子）。
    pub fn is_trailing_lane_of(
        candidate: &SemanticExpression,
        whole: &SemanticExpression,
        definitions: Option<&IndexMap<i32, SemanticExpression>>,
    ) -> bool {
        fn matches_direct(
            item: &Arc<SemanticExpression>,
            container_whole: &Arc<SemanticExpression>,
        ) -> bool {
            match &item.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.compound_part" | "load.register_lane")
                    && !arguments.is_empty() =>
                {
                    super::semantic_definitions::SemanticDefinitions::structurally_equal(
                        &Arc::new(arguments[0].clone()),
                        container_whole,
                    )
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } => super::semantic_definitions::SemanticDefinitions::structurally_equal(
                    receiver,
                    container_whole,
                ),
                _ => false,
            }
        }

        let candidate_arc = Arc::new(candidate.clone());
        let whole_arc = Arc::new(whole.clone());
        if matches_direct(&candidate_arc, &whole_arc) {
            return true;
        }
        let Some(definitions) = definitions else {
            return false;
        };
        let resolved_candidate = Self::deref_value_map(&candidate_arc, definitions);
        let resolved_whole = Self::deref_value_map(&whole_arc, definitions);
        matches_direct(&resolved_candidate, &whole_arc)
            || matches_direct(&candidate_arc, &resolved_whole)
            || matches_direct(&resolved_candidate, &resolved_whole)
    }

    pub fn try_pack_arguments(
        arguments: &[SemanticExpression],
        parameter_types: &[TypeConstraint],
        abi: Option<&dyn AbiLayoutClassifier>,
        evidence: &EvidenceSet,
        is_lane: Option<&dyn Fn(&SemanticExpression) -> bool>,
        definitions: Option<&IndexMap<i32, SemanticExpression>>,
    ) -> Option<Arc<[SemanticExpression]>> {
        let abi = abi?;
        if parameter_types.is_empty() {
            return None;
        }
        if !parameter_types
            .iter()
            .any(|ty| Self::homogeneous_count(ty, Some(abi)) > 1)
        {
            return None;
        }

        let mut used = vec![false; arguments.len()];
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(parameter_types.len());
        for (index, ty) in parameter_types.iter().enumerate() {
            let count = Self::homogeneous_count(ty, Some(abi));
            let offset = Self::next_unused(&used)?;
            if count <= 1 {
                builder.push(arguments[offset].clone());
                used[offset] = true;
                continue;
            }

            if let Some(already) =
                Self::try_take_packed(arguments, &mut used, ty, Some(abi), is_lane)
            {
                builder.push(already.clone());
                // 形参原样转发：v0 是整颗值，v1、v2 是它的后几条 lane，都已经算在这一颗里了。
                let remaining_params = parameter_types.len() - index - 1;
                let mut remaining_unused = used.iter().filter(|u| !**u).count() as i32;
                let max_trailing = (count - 1).max(0);
                let mut skipped_field_lanes = 0;
                for lane in 0..arguments.len() {
                    if used[lane] {
                        continue;
                    }
                    let lane_arc = Arc::new(arguments[lane].clone());
                    let already_arc = Arc::new(already.clone());
                    let resolved_lane = match definitions {
                        Some(defs) => Self::deref_value_map(&lane_arc, defs),
                        None => lane_arc.clone(),
                    };
                    let resolved_already = match definitions {
                        Some(defs) => Self::deref_value_map(&already_arc, defs),
                        None => already_arc.clone(),
                    };
                    let is_load_lane = if let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments: lane_args,
                        ..
                    } = &resolved_lane.kind
                    {
                        matches!(name.as_ref(), "load.compound_part" | "load.register_lane")
                            && !lane_args.is_empty()
                            && (super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                &Arc::new(lane_args[0].clone()),
                                &already_arc,
                            ) || super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                &Arc::new(lane_args[0].clone()),
                                &resolved_already,
                            ))
                    } else {
                        false
                    };
                    if is_load_lane {
                        used[lane] = true;
                        remaining_unused -= 1;
                    } else if skipped_field_lanes < max_trailing
                        && remaining_unused > remaining_params as i32
                        && Self::is_trailing_lane_of(&arguments[lane], &already, definitions)
                    {
                        used[lane] = true;
                        skipped_field_lanes += 1;
                        remaining_unused -= 1;
                    }
                }
                let extra = (Self::homogeneous_count(&already.ty, Some(abi)) - count).max(0);
                for _skipped in 0..extra {
                    let Some(leftover) = Self::next_unused(&used) else {
                        break;
                    };
                    if !Self::is_placeholder_component(&arguments[leftover]) {
                        break;
                    }
                    used[leftover] = true;
                }
                continue;
            }

            let element = Self::element_type(ty, Some(abi), evidence);
            let mut parts: Vec<SemanticExpression> = Vec::with_capacity(count as usize);
            for _component in 0..count {
                match Self::next_unused(&used) {
                    Some(next) => {
                        parts.push(
                            (*Self::replace_placeholder(
                                &Arc::new(arguments[next].clone()),
                                &element,
                                evidence,
                            ))
                            .clone(),
                        );
                        used[next] = true;
                    }
                    None => parts.push(Self::zero(&element, evidence)),
                }
            }
            let packed = Self::create(ty, &parts, evidence)?;
            builder.push((*packed).clone());
        }

        for (index, argument) in arguments.iter().enumerate() {
            if !used[index] && !Self::is_droppable(argument) {
                return None;
            }
        }
        Some(Arc::from(builder))
    }

    fn next_unused(used: &[bool]) -> Option<usize> {
        used.iter().position(|u| !*u)
    }

    fn try_take_packed(
        arguments: &[SemanticExpression],
        used: &mut [bool],
        ty: &TypeConstraint,
        abi: Option<&dyn AbiLayoutClassifier>,
        is_lane: Option<&dyn Fn(&SemanticExpression) -> bool>,
    ) -> Option<SemanticExpression> {
        let mut fallback_index: Option<usize> = None;
        for (index, argument) in arguments.iter().enumerate() {
            if used[index] || is_lane.is_some_and(|f| f(argument)) {
                continue;
            }
            if Self::is_packed_value(argument, ty) {
                used[index] = true;
                return Some(argument.clone());
            }
            if fallback_index.is_none() && Self::is_packed_value_with_abi(argument, ty, abi) {
                fallback_index = Some(index);
            }
        }
        fallback_index.map(|index| {
            used[index] = true;
            arguments[index].clone()
        })
    }

    /// Cross-family: called by `LaneSplatConstruction`,
    /// `MixedWidthLaneInsertSplitting` (F6-internal) and Session wave.
    pub fn try_insert_scalar_lanes(
        aggregate: &SemanticExpression,
        lanes: &[SemanticExpression],
        declared: &TypeConstraint,
        abi: Option<&dyn AbiLayoutClassifier>,
        evidence: &EvidenceSet,
        zero_is_value: bool,
    ) -> Option<Arc<SemanticExpression>> {
        let count = Self::homogeneous_count(declared, abi);
        if count <= 1 || lanes.is_empty() {
            return None;
        }
        let element = Self::element_type(declared, abi, evidence);
        let aggregate_arc = Arc::new(aggregate.clone());
        let aggregate_local_id = match &aggregate.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        };
        let mut parts: Vec<SemanticExpression> = Vec::with_capacity(count as usize);
        let mut inserted = 0;
        for index in 0..count {
            let lane = lanes.get(index as usize);
            if let Some(lane) = lane
                && Self::is_scalar_lane_insert(lane, aggregate, declared, abi)
            {
                parts.push(
                    (*Self::replace_placeholder(&Arc::new(lane.clone()), &element, evidence))
                        .clone(),
                );
                inserted += 1;
            } else if let Some(lane) = lane
                && let SemanticExpressionKind::Unknown { reason, .. } = &lane.kind
                && let Some(producer) =
                    super::late_hfa_return_element_folding::LateHfaReturnElementFolding::producer(
                        reason,
                    )
                && aggregate_local_id != Some(producer)
            {
                // 这一格记着是另一次调用的返回值元素：不是这颗值的分量。
                parts.push(lane.clone());
                inserted += 1;
            } else if zero_is_value
                && index > 0
                && lane.is_some_and(|lane| {
                    matches!(&lane.kind, SemanticExpressionKind::Constant { .. })
                        && SemanticConstants::try_int64(lane) == Some(0)
                })
            {
                let mut zero = Self::zero(&element, evidence);
                if let SemanticExpressionKind::Constant {
                    written_to_register,
                    ..
                } = &mut zero.kind
                {
                    *written_to_register = true;
                }
                parts.push(zero);
                inserted += 1;
            } else {
                parts.push(
                    (*Self::compound_part(&aggregate_arc, index, &element, evidence)).clone(),
                );
            }
        }
        if inserted == 0 {
            return None;
        }
        Self::create(declared, &parts, evidence)
    }

    pub fn try_pack_register_lanes(
        lanes: &[SemanticExpression],
        declared: &TypeConstraint,
        abi: Option<&dyn AbiLayoutClassifier>,
        evidence: &EvidenceSet,
        zero_is_value: bool,
    ) -> Option<Arc<SemanticExpression>> {
        if lanes.is_empty() {
            return None;
        }
        let first = &lanes[0];
        let first_is_load_of_self = lanes.iter().skip(1).any(|lane| {
            matches!(&lane.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "load.compound_part"
                    && !arguments.is_empty()
                    && super::semantic_definitions::SemanticDefinitions::structurally_equal(&Arc::new(arguments[0].clone()), &Arc::new(first.clone())))
        });
        if matches!(&first.ty, TypeConstraint::Float { .. })
            && !Self::is_packed_value_with_abi(first, declared, abi)
            && Self::homogeneous_count(declared, abi) == lanes.len() as i32
            && lanes.iter().all(|lane| {
                !matches!(&lane.kind, SemanticExpressionKind::Unknown { .. })
                    && Self::homogeneous_count(&lane.ty, abi) <= 1
            })
            && !first_is_load_of_self
        {
            let element = Self::element_type(declared, abi, evidence);
            let parts: Vec<SemanticExpression> = lanes
                .iter()
                .map(|lane| {
                    (*Self::replace_placeholder(&Arc::new(lane.clone()), &element, evidence))
                        .clone()
                })
                .collect();
            return Self::create(declared, &parts, evidence);
        }
        Self::try_insert_scalar_lanes(first, lanes, declared, abi, evidence, zero_is_value)
    }

    pub fn try_replace_packed_return_lanes(
        packed: &SemanticExpression,
        lanes: &[SemanticExpression],
        declared: &TypeConstraint,
        abi: Option<&dyn AbiLayoutClassifier>,
        evidence: &EvidenceSet,
        layout: Option<&dyn IValueTypePartLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        if !Self::is_packed_value_with_abi(packed, declared, abi) {
            return None;
        }
        let count = Self::homogeneous_count(declared, abi);
        if count <= 1 || lanes.is_empty() {
            return None;
        }
        let packed_arc = Arc::new(packed.clone());
        let mut insert: Vec<Option<SemanticExpression>> = vec![None; count as usize];
        let mut any = false;
        for index in 0..count.min(lanes.len() as i32) {
            let lane = &lanes[index as usize];
            if !Self::is_replaced_packed_lane(
                lane, packed, index, declared, abi, None, layout, None,
            ) {
                continue;
            }
            insert[index as usize] = Some(lane.clone());
            any = true;
        }
        if !any {
            return None;
        }
        let element = Self::element_type(declared, abi, evidence);
        let mut parts: Vec<SemanticExpression> = Vec::with_capacity(count as usize);
        for index in 0..count {
            match &insert[index as usize] {
                Some(replaced) => parts.push(Self::as_homogeneous_lane(replaced, &element)),
                None => parts
                    .push((*Self::compound_part(&packed_arc, index, &element, evidence)).clone()),
            }
        }
        Self::create(declared, &parts, evidence)
    }

    pub fn componentwise_return(
        packed: &SemanticExpression,
        lanes: &[SemanticExpression],
        declared: &TypeConstraint,
        abi: Option<&dyn AbiLayoutClassifier>,
        evidence: &EvidenceSet,
        layout: Option<&dyn IValueTypePartLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let count = Self::homogeneous_count(declared, abi);
        if count <= 1 || lanes.len() < count as usize {
            return None;
        }
        let all_packed = (1..count).all(|index| {
            Self::is_packed_return_lane(&lanes[index as usize], packed, index, layout)
                || Self::is_replaced_packed_lane(
                    &lanes[index as usize],
                    packed,
                    index,
                    declared,
                    abi,
                    None,
                    layout,
                    None,
                )
        });
        if all_packed {
            return None;
        }
        let element = Self::element_type(declared, abi, evidence);
        let packed_arc = Arc::new(packed.clone());
        let mut parts: Vec<SemanticExpression> = Vec::with_capacity(count as usize);
        parts.push((*Self::compound_part(&packed_arc, 0, &element, evidence)).clone());
        for index in 1..count {
            let lane = &lanes[index as usize];
            if Self::is_packed_return_lane(lane, packed, index, layout) {
                parts.push((*Self::compound_part(&packed_arc, index, &element, evidence)).clone());
            } else {
                parts.push(Self::as_homogeneous_lane(lane, &element));
            }
        }
        Self::create(declared, &parts, evidence)
    }

    fn is_packed_return_lane(
        lane: &SemanticExpression,
        packed: &SemanticExpression,
        index: i32,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> bool {
        matches!(&lane.kind, SemanticExpressionKind::Unknown { .. })
            || Self::same_source(lane, packed)
            || lane == packed
            || Self::is_lane_of_packed(lane, packed, index, parts)
            || Self::is_identity_float_offset(lane, packed, index)
    }

    #[allow(clippy::too_many_arguments)]
    fn is_replaced_packed_lane(
        lane_in: &SemanticExpression,
        packed: &SemanticExpression,
        index: i32,
        declared: &TypeConstraint,
        abi: Option<&dyn AbiLayoutClassifier>,
        definitions: Option<&IndexMap<i32, SemanticExpression>>,
        parts: Option<&dyn IValueTypePartLookup>,
        local_values: Option<&HashMap<i32, Vec<SemanticExpression>>>,
    ) -> bool {
        let lane_arc = Arc::new(lane_in.clone());
        let lane_owned: SemanticExpression;
        let lane: &SemanticExpression = if index >= 2
            && let Some(defs) = definitions
        {
            lane_owned = (*Self::deref_value_map(&lane_arc, defs)).clone();
            &lane_owned
        } else {
            lane_in
        };

        if Self::is_placeholder_component(lane)
            || Self::same_source(lane, packed)
            || lane == packed
            || matches!(&lane.kind, SemanticExpressionKind::Unknown { .. })
        {
            return false;
        }
        let arithmetic = matches!(
            &lane.kind,
            SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. }
        );
        if !arithmetic && Self::is_packed_value_with_abi(lane, declared, abi) {
            return false;
        }
        if Self::is_lane_of_packed(lane, packed, index, parts)
            || Self::try_part_source(lane, index, None)
                .is_some_and(|from| Self::same_source(&from, packed))
        {
            return false;
        }
        if Self::is_identity_float_offset(lane, packed, index) {
            return false;
        }
        if let SemanticExpressionKind::Local { id, .. } = &lane.kind
            && let Some(local_values) = local_values
            && let Some(assigned) = local_values.get(id)
            && assigned.iter().any(|value| {
                !Self::is_residue_lane(
                    value,
                    packed,
                    index,
                    &mut HashSet::from([*id]),
                    Some(local_values),
                )
            })
        {
            return true;
        }
        if arithmetic
            && index >= 2
            && (matches!(&lane.ty, TypeConstraint::Float { .. })
                || matches!(&lane.kind, SemanticExpressionKind::Binary { operator, .. }
                    if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f" | "+" | "-" | "*" | "/")))
        {
            return true;
        }
        (arithmetic || Self::is_scalar_lane_insert(lane, packed, declared, abi))
            && Self::shares_packed_source(lane, packed, definitions)
    }

    fn is_residue_lane(
        value: &SemanticExpression,
        packed: &SemanticExpression,
        index: i32,
        visited: &mut HashSet<i32>,
        local_values: Option<&HashMap<i32, Vec<SemanticExpression>>>,
    ) -> bool {
        Self::is_placeholder_component(value)
            || matches!(&value.kind, SemanticExpressionKind::Unknown { .. })
            || Self::same_source(value, packed)
            || value == packed
            || Self::try_part_source(value, index, None)
                .is_some_and(|from| Self::same_source(&from, packed))
            || ((if let SemanticExpressionKind::Field { key, .. } = &value.kind {
                Self::homogeneous_lane_index(&key.name) == Some(index)
            } else {
                false
            }) && match &value.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => Self::same_source(receiver, packed),
                _ => false,
            })
            || (if let SemanticExpressionKind::Local { id, .. } = &value.kind {
                !visited.insert(*id)
                    || local_values
                        .and_then(|values| values.get(id))
                        .is_none_or(|nested| {
                            nested.iter().all(|inner| {
                                Self::is_residue_lane(inner, packed, index, visited, local_values)
                            })
                        })
            } else {
                false
            })
    }

    fn is_identity_float_offset(
        lane: &SemanticExpression,
        packed: &SemanticExpression,
        index: i32,
    ) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &lane.kind
        else {
            return false;
        };
        if !matches!(operator.as_ref(), "+" | "+f" | "-" | "-f") {
            return false;
        }
        if !Self::is_placeholder_component(right) && !Self::is_placeholder_component(left) {
            return false;
        }
        let kept = if Self::is_placeholder_component(right) {
            left
        } else {
            right
        };
        Self::same_source(kept, packed)
            || Self::try_part_source(kept, index, None)
                .is_some_and(|from| Self::same_source(&from, packed))
    }

    fn shares_packed_source(
        lane: &SemanticExpression,
        packed: &SemanticExpression,
        definitions: Option<&IndexMap<i32, SemanticExpression>>,
    ) -> bool {
        let root = Self::peel_packed_root(packed);
        Self::mentions_source(lane, packed)
            || Self::mentions_source(lane, &root)
            || Self::load_base(packed, definitions).is_some_and(|packed_base| {
                Self::mentions_load_base(lane, &packed_base, definitions, &mut HashSet::new(), 0)
            })
    }

    fn load_base(
        expression: &SemanticExpression,
        definitions: Option<&IndexMap<i32, SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let mut current = Self::peel_packed_root(expression);
        let mut seen: HashSet<i32> = HashSet::new();
        for _depth in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && seen.insert(*id)
                && let Some(defs) = definitions
                && let Some(defined) = defs.get(id)
            {
                current = Self::peel_packed_root(defined);
                continue;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && matches!(
                    name.as_ref(),
                    "load.compound" | "load.compound_part" | "load.unknown"
                )
                && !arguments.is_empty()
            {
                current = arguments[0].clone();
                continue;
            }
            break;
        }
        match &current.kind {
            SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::RuntimeIntrinsic { .. } => Some(current),
            _ => None,
        }
    }

    fn mentions_load_base(
        expression: &SemanticExpression,
        load_base: &SemanticExpression,
        definitions: Option<&IndexMap<i32, SemanticExpression>>,
        visiting: &mut HashSet<i32>,
        depth: i32,
    ) -> bool {
        if depth > 64 {
            return false;
        }
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && !visiting.insert(*id)
        {
            return Self::mentions_source(expression, load_base);
        }
        if Self::mentions_source(expression, load_base) {
            return true;
        }
        if let Some(inner) = Self::load_base(expression, definitions)
            && Self::same_source(&inner, load_base)
        {
            return true;
        }
        match &expression.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::mentions_load_base(left, load_base, definitions, visiting, depth + 1)
                    || Self::mentions_load_base(right, load_base, definitions, visiting, depth + 1)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::mentions_load_base(operand, load_base, definitions, visiting, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                arguments.iter().any(|argument| {
                    Self::mentions_load_base(argument, load_base, definitions, visiting, depth + 1)
                })
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::mentions_load_base(receiver, load_base, definitions, visiting, depth + 1),
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                arguments,
                ..
            } => {
                Self::mentions_load_base(receiver, load_base, definitions, visiting, depth + 1)
                    || arguments.iter().any(|argument| {
                        Self::mentions_load_base(
                            argument,
                            load_base,
                            definitions,
                            visiting,
                            depth + 1,
                        )
                    })
            }
            _ => false,
        }
    }

    fn peel_packed_root(packed: &SemanticExpression) -> SemanticExpression {
        match &packed.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => (**receiver).clone(),
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } => (**receiver).clone(),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "+f" | "-" | "-f")
                && Self::is_placeholder_component(right) =>
            {
                Self::peel_packed_root(left)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "+f" | "-" | "-f")
                && Self::is_placeholder_component(left) =>
            {
                Self::peel_packed_root(right)
            }
            _ => packed.clone(),
        }
    }

    fn mentions_source(expression: &SemanticExpression, source: &SemanticExpression) -> bool {
        if Self::same_source(expression, source) || expression == source {
            return true;
        }
        match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::mentions_source(receiver, source),
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                receiver
                    .as_ref()
                    .is_some_and(|receiver| Self::mentions_source(receiver, source))
                    || arguments
                        .iter()
                        .any(|argument| Self::mentions_source(argument, source))
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::mentions_source(left, source) || Self::mentions_source(right, source)
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::mentions_source(operand, source),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|argument| Self::mentions_source(argument, source)),
            _ => false,
        }
    }

    fn is_lane_of_packed(
        expression: &SemanticExpression,
        source: &SemanticExpression,
        index: i32,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> bool {
        if Self::try_part_source(expression, index, None)
            .is_some_and(|from| Self::same_source(&from, source))
        {
            return true;
        }
        index > 0
            && match &expression.kind {
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    ..
                } => Self::is_lane_field(key, index, parts) && Self::same_source(receiver, source),
                _ => false,
            }
    }

    fn is_lane_field(
        key: &khymics_core::model::FieldKey,
        index: i32,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> bool {
        let placed = parts.and_then(|parts| {
            parts.find_instance_field_by_layout_index(
                &key.declaring_type,
                index,
                Some(&key.declaring_type),
            )
        });
        match parts.and_then(|parts| {
            parts.find_instance_field_by_layout_index(
                &key.declaring_type,
                0,
                Some(&key.declaring_type),
            )
        }) {
            None => Self::homogeneous_lane_index(&key.name) == Some(index),
            Some(_) => placed.is_some_and(|placed| placed.key.name == key.name),
        }
    }

    fn try_part_source(
        expression: &SemanticExpression,
        expected_index: i32,
        definitions: Option<&IndexMap<i32, SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let current = match definitions {
            None => Arc::new(expression.clone()),
            Some(defs) => Self::deref_value_map(&Arc::new(expression.clone()), defs),
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
            return None;
        }
        if SemanticConstants::try_int64(&arguments[1]) != Some(expected_index as i64) {
            return None;
        }
        Some(arguments[0].clone())
    }

    fn same_source(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    is_static: sa,
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    is_static: sb,
                },
            ) => {
                ka.name == kb.name
                    && sa == sb
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(ra), Some(rb)) => Self::same_source(ra, rb),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    pub fn is_scalar_lane_insert(
        lane: &SemanticExpression,
        aggregate: &SemanticExpression,
        declared: &TypeConstraint,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> bool {
        let arithmetic = matches!(
            &lane.kind,
            SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. }
        );
        if Self::same_source(lane, aggregate)
            || (!arithmetic && Self::is_packed_value_with_abi(lane, declared, abi))
        {
            return false;
        }
        if matches!(&lane.kind, SemanticExpressionKind::Unknown { .. }) {
            return false;
        }
        // s 寄存器复用会把 fadd/fsub 的 Type 标成 Vector3。算术仍是这一 lane。
        if arithmetic {
            return true;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &lane.kind
            && name.as_ref() == "load.compound_part"
            && !arguments.is_empty()
            && Self::same_source(&arguments[0], aggregate)
        {
            return false;
        }
        if matches!(
            &lane.kind,
            SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Field { .. }
        ) {
            return true;
        }
        // 不是常数、不是占位、也不是这颗值自己的分量：寄存器里是读来或算来的真值。
        if !matches!(&lane.kind, SemanticExpressionKind::Constant { .. }) {
            return true;
        }
        // 寄存器里按位写进去的浮点常量（mov w8, #0x446f0000; fmov s1, w8）：SSA 常量带的是位串，类型是浮点。
        if matches!(&lane.ty, TypeConstraint::Float { .. })
            && let SemanticExpressionKind::Constant { value, .. } = &lane.kind
            && !matches!(value, ConstValue::F32(_) | ConstValue::F64(_))
        {
            return true;
        }
        // 浮点字面量常量：写进寄存器过、或不是占位 0。
        if let SemanticExpressionKind::Constant {
            value,
            written_to_register,
        } = &lane.kind
            && matches!(value, ConstValue::F32(_) | ConstValue::F64(_))
        {
            return *written_to_register || !Self::is_placeholder_component(lane);
        }
        false
    }

    pub fn replace_placeholder(
        expression: &Arc<SemanticExpression>,
        element_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if matches!(&expression.kind, SemanticExpressionKind::Unknown { .. }) {
            Arc::new(Self::zero(element_type, evidence))
        } else {
            Arc::new(Self::as_homogeneous_lane(expression, element_type))
        }
    }

    fn as_homogeneous_lane(
        expression: &SemanticExpression,
        element_type: &TypeConstraint,
    ) -> SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. } => {
                SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: element_type.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            _ => expression.clone(),
        }
    }

    fn is_droppable(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Unknown { .. })
    }
}

/// C# `LeftoverState`（`FoldLeftoverLanes` 单趟只读状态）。
struct LeftoverState {
    untouched_zero_aggregates: HashSet<i32>,
    constructed_aggregates: HashMap<i32, TypeConstraint>,
}

/// C# `RewriteLeftover`。
fn rewrite_leftover(
    method: &SemanticMethod,
    abi: Option<&dyn AbiLayoutClassifier>,
    parts: Option<&dyn IValueTypePartLookup>,
    state: &LeftoverState,
) -> SemanticMethod {
    // C# `parts as IOperatorDeclarationLookup`。
    let operators = parts
        .and_then(|parts| parts.operator_declarations_lookup())
        .map(|operators| operators as &dyn IOperatorDeclarationLookup);
    let locals = collect_result_types(method, abi, operators);
    let definitions = SemanticDefinitions::collect(method);
    let multi_lane = collect_multi_lane_locals(method, parts);
    // 投 lane 把局部的定义式拼进使用点：只拼在那一句处重算仍是同一个值的定义。
    let stability = SemanticValueStability::new(method);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut changed = false;
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
        for (index, statement) in block.statements.iter().enumerate() {
            // C# `DefinitionsAt` 返回稳定子集字典；Rust StableDefinitions.iter() 给出同一子集的 (id, value) 列表。
            let stable_view = stability.definitions_at(&definitions, block.id, index as i32);
            let stable_defs: IndexMap<i32, Arc<SemanticExpression>> =
                stable_view.iter().into_iter().collect();
            // 仅在读位置展开 lane 投影（StatementReads 保护赋值目标自身及值类型接收者链）。
            let mut next = SemanticExpressionRewrite::statement_reads(
                statement,
                &|expression| {
                    fold_leftover_expression(
                        expression,
                        abi,
                        &locals,
                        parts,
                        &stable_defs,
                        state,
                        0,
                    )
                },
                false,
            );
            if let SemanticStatementKind::Assign { target, value } = &next.kind
                && let SemanticExpressionKind::Local { .. } = &target.kind
                && (matches!(
                    target.ty,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                ) || (matches!(&target.ty, TypeConstraint::ManagedReference { ty: Some(key), .. } if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object")))
            {
                let retyped = retype_local(target, &locals);
                if !Arc::ptr_eq(&retyped, target) {
                    next = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: retyped,
                            value: value.clone(),
                        },
                        evidence: next.evidence.clone(),
                    };
                }
            }
            next = adapt_scalar_aggregate_use(&next, &locals, &stable_defs, &multi_lane);
            next = expand_wide_read_into_aggregate(&next, abi, &locals, parts);
            changed |= next != *statement;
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
        method.clone()
    } else {
        SemanticReachability::keep_reachable(method, &rewritten)
    }
}

/// C# `CollectUntouchedZeroAggregates`。
fn collect_untouched_zero_aggregates(
    method: &SemanticMethod,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> HashSet<i32> {
    let mut zeros: HashSet<i32> = HashSet::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized")
            )
            && aggregate_lane_count(&target.ty, abi) > 1
        {
            zeros.insert(*id);
        }
    }
    if zeros.is_empty() {
        return zeros;
    }
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && !matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized")
            )
        {
            zeros.remove(id);
        }
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Field {
                receiver: Some(first),
                ..
            } = &target.kind
        {
            let mut current: &SemanticExpression = first;
            while let SemanticExpressionKind::Field {
                receiver: Some(nested),
                ..
            } = &current.kind
            {
                current = nested;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                zeros.remove(id);
            }
        }
        if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
            for argument in arguments.iter() {
                let argument_arc = Arc::new(argument.clone());
                for node in SemanticExpressionWalk::all(Some(&argument_arc)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        zeros.remove(id);
                    }
                }
            }
        }
        for expression in SemanticExpressionWalk::all_statement(statement) {
            match &expression.kind {
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    structure_return,
                    ..
                } => {
                    remove_local_arc(&mut zeros, receiver.as_ref());
                    for argument in arguments.iter() {
                        remove_local(&mut zeros, argument);
                    }
                    remove_local_arc(&mut zeros, structure_return.as_ref());
                }
                SemanticExpressionKind::NewObject { arguments, .. } => {
                    for argument in arguments.iter() {
                        remove_local(&mut zeros, argument);
                    }
                }
                SemanticExpressionKind::AddressOf { target } => {
                    remove_local_arc(&mut zeros, Some(target));
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref().starts_with("call.") => {
                    for argument in arguments.iter() {
                        remove_local(&mut zeros, argument);
                    }
                }
                _ => {}
            }
        }
    }
    zeros
}

fn remove_local(zeros: &mut HashSet<i32>, expression: &SemanticExpression) {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
        zeros.remove(id);
    }
}

fn remove_local_arc(zeros: &mut HashSet<i32>, expression: Option<&Arc<SemanticExpression>>) {
    if let Some(expression) = expression {
        remove_local(zeros, expression);
    }
}

/// C# `CollectConstructedAggregateTypes`。
fn collect_constructed_aggregate_types(
    method: &SemanticMethod,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> HashMap<i32, TypeConstraint> {
    let mut types: HashMap<i32, TypeConstraint> = HashMap::new();
    let mut disqualified: HashSet<i32> = HashSet::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            continue;
        };
        if disqualified.contains(target_id) {
            continue;
        }
        let mut value_owned = SemanticExpression::clone(value);
        if let SemanticExpressionKind::Unary { operator, operand } = &value_owned.kind
            && matches!(operator.as_ref(), "cast" | "float_convert")
        {
            value_owned = operand.as_ref().clone();
        }
        if matches!(
            &value_owned.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized")
        ) {
            continue;
        }
        // 比字段宽的连续浮点读不构成标量冲突（ExpandWideReadIntoAggregate 会展开它）。
        if matches!(&value_owned.kind, SemanticExpressionKind::Field { .. })
            && matches!(&value_owned.ty, TypeConstraint::Float { width: 32, .. })
            && WideAccessEvidence::read(&value_owned.evidence).is_some_and(|(width, _)| width > 4)
        {
            continue;
        }
        let SemanticExpressionKind::NewObject { object_type, .. } = &value_owned.kind else {
            disqualified.insert(*target_id);
            types.remove(target_id);
            continue;
        };
        if !is_hfa_aggregate_key(object_type, abi) || !is_weak_aggregate_type(&target.ty) {
            disqualified.insert(*target_id);
            types.remove(target_id);
            continue;
        }
        if let Some(existing) = types.get(target_id)
            && let TypeConstraint::ManagedValue {
                ty: existing_type, ..
            } = existing
            && !TypeKey::same_definition(existing_type, object_type)
        {
            disqualified.insert(*target_id);
            types.remove(target_id);
            continue;
        }
        types.insert(
            *target_id,
            TypeConstraint::ManagedValue {
                ty: object_type.clone(),
                evidence: value_owned.evidence.clone(),
            },
        );
    }
    types
}

/// C# `IsWeakAggregateType`。
fn is_weak_aggregate_type(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::Unknown { .. }
            | TypeConstraint::Conflict { .. }
            | TypeConstraint::Float { .. }
    ) || matches!(ty, TypeConstraint::ManagedReference { ty: None, .. })
        || matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. } if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object")
}

/// C# `IsHfaAggregateKey`。
fn is_hfa_aggregate_key(key: &TypeKey, abi: Option<&dyn AbiLayoutClassifier>) -> bool {
    let count = aggregate_lane_count(
        &TypeConstraint::ManagedValue {
            ty: key.clone(),
            evidence: EvidenceSet::empty(),
        },
        abi,
    );
    (2..=4).contains(&count)
}

/// C# `AggregateLaneCount`。
fn aggregate_lane_count(ty: &TypeConstraint, abi: Option<&dyn AbiLayoutClassifier>) -> i32 {
    if let Some(abi) = abi {
        let count = HfaValuePacking::homogeneous_count(ty, Some(abi));
        if count > 1 {
            return count;
        }
    }
    match ty {
        TypeConstraint::ManagedValue { ty: key, .. } => match key.name.as_ref() {
            "Vector2" | "float2" => 2,
            "Vector3" | "float3" => 3,
            "Vector4" | "Quaternion" | "Color" | "float4" | "quaternion" => 4,
            _ => 0,
        },
        _ => 0,
    }
}

/// C# `RetypeFrameSpillAssigns`。
fn retype_frame_spill_assigns(
    method: SemanticMethod,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> (SemanticMethod, i32) {
    let mut retyped = 0i32;
    let definitions = SemanticDefinitions::collect(&method);
    let mut hfa_uses: HashMap<i32, TypeConstraint> = HashMap::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && HfaValuePacking::homogeneous_count(&expression.ty, abi) > 1
            {
                hfa_uses.insert(*id, expression.ty.clone());
            }
        }
    }
    if hfa_uses.is_empty() {
        return (method, retyped);
    }
    let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
    for block in &method.blocks {
        let mut changed = false;
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let Some(homogeneous) = hfa_uses.get(id)
                && is_frame_compound_load(value, Some(&definitions))
            {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(with_type(target, homogeneous)),
                        value: Arc::new(with_type(value, homogeneous)),
                    },
                    evidence: statement.evidence.clone(),
                });
                changed = true;
                retyped += 1;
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
        (method, retyped)
    } else {
        let index_map: IndexMap<i32, SemanticBlock> = rewritten.into_iter().collect();
        (
            SemanticReachability::keep_reachable(&method, &index_map),
            retyped,
        )
    }
}

/// C# `WithType`。
fn with_type(expression: &SemanticExpression, ty: &TypeConstraint) -> SemanticExpression {
    let _ = expression;
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Unknown { .. } => SemanticExpression {
            kind: expression.kind.clone(),
            ty: ty.clone(),
            evidence: expression.evidence.clone(),
        },
        _ => expression.clone(),
    }
}

/// C# `IsFrameCompoundLoad`。
fn is_frame_compound_load(
    expression: &SemanticExpression,
    definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
) -> bool {
    let current_arc = Arc::new(expression.clone());
    let current = match definitions {
        None => expression.clone(),
        Some(defs) => (*SemanticDefinitions::deref(&current_arc, defs)).clone(),
    };
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return false;
    };
    if name.as_ref() != "load.compound" || arguments.is_empty() {
        return false;
    }
    let basis_arc = Arc::new(arguments[0].clone());
    let basis = match definitions {
        None => arguments[0].clone(),
        Some(defs) => (*SemanticDefinitions::deref(&basis_arc, defs)).clone(),
    };
    if matches!(
        basis.ty,
        TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedReference { .. }
    ) {
        return false;
    }
    FramePointerAddressFolding::is_lost_stack_allocation(&basis)
        || FramePointerAddressFolding::is_frame_address(&basis)
        || matches!(
            &basis.kind,
            SemanticExpressionKind::Local {
                preferred_name: Some(name),
                ..
            } if matches!(name.as_ref(), "sp" | "wsp" | "fp" | "x29")
        )
}

/// C# `FoldLeftoverExpression`。
fn fold_leftover_expression(
    expression: Arc<SemanticExpression>,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    state: &LeftoverState,
    project_depth: i32,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
        && name.as_ref() == "load.compound_part"
        && let Some(splat) = try_peel_scalar_splat_part(&expression, locals, abi, Some(definitions))
    {
        return Arc::new(splat);
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && name.as_ref() == "load.compound_part"
        && arguments.len() == 2
        && let Some(splat_index) = SemanticConstants::try_int64(&arguments[1])
        && (0..=3).contains(&splat_index)
    {
        let host_arc = Arc::new(arguments[0].clone());
        let host = SemanticDefinitions::deref(&host_arc, definitions);
        if let Some(broadcast) =
            try_lane_splat(&host, locals, &expression.evidence, Some(definitions))
        {
            return Arc::new(broadcast);
        }
    }
    // s0 里是标量，mov v.s[1] 把第二个 float 写进同一 d 寄存器：源码是 Vector2。
    if let Some(pair) = try_float_pair_insert(&expression, locals, definitions, state, abi) {
        return Arc::new(pair);
    }
    if let Some(swapped) = try_rev64_swap(&expression, locals, definitions, state) {
        return Arc::new(swapped);
    }
    // zip/uzp/trn/ext/rev64 只是 128 位寄存器里的 32 位 lane 换位。
    if let Some(shuffled) = try_materialize_vector_shuffle(&expression, locals, definitions, state)
    {
        return Arc::new(shuffled);
    }
    // 结果停在 d/q 寄存器上时，按 lane 读仍然是滑窗后的分量。
    if matches!(
        &expression.kind,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part"
    ) && let Some(ext_lane) =
        try_peel_ext_part(&expression, abi, locals, None, parts, Some(definitions))
    {
        return Arc::new(ext_lane);
    }
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && let Some(constructed_type) = state.constructed_aggregates.get(id)
        && is_weak_aggregate_type(&expression.ty)
    {
        return Arc::new(SemanticExpression {
            kind: expression.kind.clone(),
            ty: constructed_type.clone(),
            evidence: expression.evidence.clone(),
        });
    }
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && matches!(operator.as_ref(), "cast" | "float_convert")
        && matches!(&expression.ty, TypeConstraint::Float { width, .. } if *width <= 64)
    {
        let numeric_operand = (**operand).clone();
        if let Some(numeric_lane) =
            project_scalar_aggregate_lane(&numeric_operand, &expression.evidence, locals)
        {
            if !Arc::ptr_eq(
                &Arc::new(numeric_lane.clone()),
                &Arc::new(numeric_operand.clone()),
            ) {
                return Arc::new(distribute_projected_lane(
                    &numeric_lane,
                    definitions,
                    locals,
                ));
            }
        }
    }
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && operator.as_ref() == "cast"
        && matches!(&expression.ty, TypeConstraint::ManagedValue { ty: cast_type, .. } if is_known_four_lane_cast_type(cast_type))
        && let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &operand.kind
        && arguments.len() == 4
        && is_known_four_lane_cast_type(object_type)
    {
        let cast_type_owned = match &expression.ty {
            TypeConstraint::ManagedValue { ty: cast_type, .. } => cast_type.clone(),
            _ => unreachable!(),
        };
        return Arc::new(new_homogeneous(
            &cast_type_owned,
            arguments,
            &expression.evidence,
        ));
    }
    if let SemanticExpressionKind::Field {
        receiver: Some(receiver),
        ..
    } = &expression.kind
        && let Some(scalar_lane) = try_lane_of_scalar(receiver, &expression, locals)
    {
        return Arc::new(scalar_lane);
    }
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &expression.kind
        && let SemanticExpressionKind::Local { id: zero_id, .. } = &receiver.kind
        && state.untouched_zero_aggregates.contains(zero_id)
        && try_homogeneous_lane_index(&key.name).is_some()
    {
        return Arc::new(SemanticExpression::constant(
            ConstValue::F32(0.0),
            TypeConstraint::Float {
                width: 32,
                evidence: expression.evidence.clone(),
            },
            expression.evidence.clone(),
        ));
    }
    if let SemanticExpressionKind::Field { .. } = &expression.kind
        && let Some(projected) = try_project_constructor_lane(&expression, definitions)
    {
        // 定义里的实参还是折叠前的样子。投出来之后再走一遍，里面的 (q * s).x 才能收成 q.x * s。
        return if project_depth > 6 {
            Arc::new(projected)
        } else {
            rewrite_projected(
                projected,
                abi,
                locals,
                parts,
                definitions,
                state,
                project_depth + 1,
            )
        };
    }
    if let SemanticExpressionKind::Field { .. } = &expression.kind
        && let Some(distributed) = try_project_vector_binary_lane(&expression, definitions, locals)
    {
        return Arc::new(distributed);
    }
    if let SemanticExpressionKind::Field {
        receiver: Some(receiver),
        ..
    } = &expression.kind
        && let Some(realigned) = try_realign_component_binary(receiver, &expression)
    {
        return Arc::new(realigned);
    }
    if let SemanticExpressionKind::NewObject { .. } = &expression.kind {
        if let Some(spilled) = try_recover_spilled_homogeneous(&expression, abi, Some(definitions))
        {
            return Arc::new(spilled);
        }
        let mut created = (*expression).clone();
        if HfaValuePacking::homogeneous_count(&created.ty, abi) > 1
            && let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind
        {
            let narrowed = narrow_homogeneous_arguments(&**arguments);
            if narrowed[..] != arguments[..] {
                if let SemanticExpressionKind::NewObject {
                    object_type,
                    parameter_types,
                    members,
                    collection_items,
                    ..
                } = &created.kind
                {
                    created = SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: narrowed,
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: created.ty.clone(),
                        evidence: created.evidence.clone(),
                    };
                }
            }
        }
        if let Some(scaled) = try_share_missing_lane_factor(&created) {
            return Arc::new(scaled);
        }
        if let Some(split) =
            try_split_repeated_register_lanes(&created, abi, locals, parts, definitions)
        {
            return Arc::new(split);
        }
        return Arc::new(created.clone());
    }
    // ext(q, q, #4*k) 用在标量加减乘除里时，机器只取结果的 lane 0。
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
    {
        let mut new_left = scalarize_vector_operand(left, abi, locals, parts, definitions);
        let mut new_right = scalarize_vector_operand(right, abi, locals, parts, definitions);
        if matches!(&expression.ty, TypeConstraint::Float { width, .. } if *width <= 64) {
            new_left =
                peel_defined_lane_splat(&new_left, locals, definitions, &expression.evidence);
            new_right =
                peel_defined_lane_splat(&new_right, locals, definitions, &expression.evidence);
            new_left = untouched_zero_to_float(&new_left, &expression.evidence, state);
            new_right = untouched_zero_to_float(&new_right, &expression.evidence, state);
            new_left = peel_constructed_lane0(&new_left);
            new_right = peel_constructed_lane0(&new_right);
            new_left = project_scalar_aggregate_lane(&new_left, &expression.evidence, locals)
                .unwrap_or(new_left);
            new_right = project_scalar_aggregate_lane(&new_right, &expression.evidence, locals)
                .unwrap_or(new_right);
            new_left = distribute_projected_lane(&new_left, definitions, locals);
            new_right = distribute_projected_lane(&new_right, definitions, locals);
        }
        if !Arc::ptr_eq(&Arc::new(new_left.clone()), &Arc::new((**left).clone()))
            || !Arc::ptr_eq(&Arc::new(new_right.clone()), &Arc::new((**right).clone()))
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(new_left),
                    right: Arc::new(new_right),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }
    }
    expression
}

fn is_known_four_lane_cast_type(key: &TypeKey) -> bool {
    matches!(
        key.namespace.as_ref(),
        "UnityEngine" | "System.Numerics" | "Unity.Mathematics"
    ) && matches!(key.name.as_ref(), "Quaternion" | "Vector4" | "Color")
}

// ---------------------------------------------------------------------------
// CollectResultTypes 簇（C# 2915–3918）+ 其依赖（ResultType/OperatorResult/
// FloatSelectType/ScalarMathFType + Promote* 四件）
// ---------------------------------------------------------------------------

type DefinitionsMap = IndexMap<i32, Arc<SemanticExpression>>;

/// C# `TypeOf`。
fn type_of(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> TypeConstraint {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && let Some(typed) = locals.get(id)
    {
        return typed.clone();
    }
    expression.ty.clone()
}

/// C# `LocalId`。
fn local_id(expression: &SemanticExpression) -> Option<i32> {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
        Some(*id)
    } else {
        None
    }
}

/// C# `IsSingleLaneDefinition`。
fn is_single_lane_definition(
    local: &SemanticExpression,
    value: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> bool {
    let local_arc = Arc::new(local.clone());
    VirtualDispatchFolding::is_simd_register(&local_arc)
        && !matches!(
            value.kind,
            SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Local { .. }
        )
        && !(matches!(&value.kind, SemanticExpressionKind::Field { .. })
            && WideAccessEvidence::read(&value.evidence).is_some_and(|(width, _)| width > 4))
        && (matches!(
            value.ty,
            TypeConstraint::Float { width: 32, .. } | TypeConstraint::Integer { width: 32, .. }
        ) || matches!(
            &value.ty,
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Single" | "Int32" | "UInt32")
        ))
        && !lane_wise_over_whole_hfa(value, abi)
}

/// C# `LaneWiseOverWholeHfa`。
fn lane_wise_over_whole_hfa(
    value: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> bool {
    match &value.kind {
        SemanticExpressionKind::Binary { left, right, .. } => {
            lane_wise_over_whole_hfa(left, abi) || lane_wise_over_whole_hfa(right, abi)
        }
        SemanticExpressionKind::Unary { operand, .. } => lane_wise_over_whole_hfa(operand, abi),
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
            HfaValuePacking::homogeneous_count(&value.ty, abi) > 1
        }
        _ => false,
    }
}

/// C# `CollectResultTypes`。
fn collect_result_types(
    method: &SemanticMethod,
    abi: Option<&dyn AbiLayoutClassifier>,
    operators: Option<&dyn IOperatorDeclarationLookup>,
) -> HashMap<i32, TypeConstraint> {
    let mut locals: HashMap<i32, TypeConstraint> = HashMap::new();
    let mut conflicted: HashSet<i32> = HashSet::new();
    let mut single_lane: HashSet<i32> = HashSet::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };
        if let SemanticExpressionKind::Local { .. } = &target.kind
            && is_single_lane_definition(target, value, abi)
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            single_lane.insert(*id);
        }
        let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind else {
            continue;
        };
        if conflicted.contains(local_id) || leading_lanes_of_own_type(target, value) {
            continue;
        }
        // 比字段宽的读（`ldr d1, [x19, #curPos.y]` 是 y、z 两条 lane）：字段的类型说不了寄存器。
        if matches!(&target.ty, TypeConstraint::Float { width, .. } if *width > 32)
            && matches!(&value.kind, SemanticExpressionKind::Field { .. })
            && WideAccessEvidence::read(&value.evidence).is_some_and(|(width, _)| width > 4)
        {
            continue;
        }
        let Some(ty) = result_type(value, &locals, operators) else {
            continue;
        };
        // 泛型值类型局部的实参不归这里管：`t = e` 里 e 的类型可能是相同代码折叠记错的实例。
        if let TypeConstraint::ManagedValue { ty: own, .. } = &target.ty
            && own.is_constructed()
            && let TypeConstraint::ManagedValue { ty: assigned, .. } = &ty
            && TypeKey::same_definition(own, assigned)
        {
            continue;
        }
        if let Some(existing) = locals.get(local_id).cloned() {
            if let Some(wider) = wider_homogeneous(&existing, &ty, abi) {
                locals.insert(*local_id, wider);
            } else if type_constraint_shape_same(&existing, &ty) {
                // 两处赋值的类型一致，保留即可。
            } else if matches!(existing, TypeConstraint::Float { .. })
                && matches!(ty, TypeConstraint::Float { .. })
            {
                locals.insert(*local_id, meet_scalar_float(&existing, &ty));
            } else if matches!(&existing, TypeConstraint::Float { width, .. } if *width > 32)
                && HfaValuePacking::homogeneous_count(&ty, abi) > 1
            {
                // 原始向量寄存器（f64/f128）与同局部另一臂的 HFA 类型汇合时，HFA 是该寄存器的语义类型。
                locals.insert(*local_id, ty);
            } else if matches!(&ty, TypeConstraint::Float { width, .. } if *width > 32)
                && HfaValuePacking::homogeneous_count(&existing, abi) > 1
            {
                // 保留已收到的 HFA 语义类型。
            } else if (matches!(&existing, TypeConstraint::Float { width, .. } if *width <= 32)
                && is_homogeneous_lane_type(&ty, abi)
                && abi.is_some_and(|abi| {
                    abi.classify(&ty).homogeneous_element_kind
                        == Some(khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Float32)
                }))
                || (matches!(&ty, TypeConstraint::Float { width, .. } if *width <= 32)
                    && is_homogeneous_lane_type(&existing, abi)
                    && abi.is_some_and(|abi| {
                        abi.classify(&existing).homogeneous_element_kind
                            == Some(
                                khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Float32,
                            )
                    }))
            {
                // 32 位标量与 Float32 HFA 汇合：只保留首 lane 的 32 位 float。
                locals.insert(
                    *local_id,
                    TypeConstraint::Float {
                        width: 32,
                        evidence: existing.evidence().clone(),
                    },
                );
            } else {
                // 两种互不相容的值类型不能用后一个覆盖前一个。
                conflicted.insert(*local_id);
                locals.remove(local_id);
            }
            continue;
        }
        locals.insert(*local_id, ty);
    }

    // 按「首寄存器记整颗」的约定，整颗 HFA 只能从每一处定义都交出整颗的局部上认。
    for id in &single_lane {
        if let Some(whole) = locals.get(id).cloned()
            && is_homogeneous_lane_type(&whole, abi)
            && abi.is_some_and(|abi| {
                abi.classify(&whole).homogeneous_element_kind
                    == Some(khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Float32)
            })
        {
            locals.insert(
                *id,
                TypeConstraint::Float {
                    width: 32,
                    evidence: whole.evidence().clone(),
                },
            );
        }
    }

    let definitions = SemanticDefinitions::collect(method);
    promote_packed_registers(method, &mut locals, abi, &definitions);
    promote_peeled_lane_registers(method, &mut locals, abi);
    promote_returned_homogeneous_locals(method, &mut locals, abi);
    promote_incomplete_insert_locals(method, &mut locals, abi);
    locals
}

/// C# `TypeConstraintShape.Same`。
fn type_constraint_shape_same(left: &TypeConstraint, right: &TypeConstraint) -> bool {
    match (left, right) {
        (TypeConstraint::Unknown { .. }, TypeConstraint::Unknown { .. }) => true,
        (
            TypeConstraint::Integer {
                width: a,
                signedness: sa,
                ..
            },
            TypeConstraint::Integer {
                width: b,
                signedness: sb,
                ..
            },
        ) => a == b && sa == sb,
        (TypeConstraint::Float { width: a, .. }, TypeConstraint::Float { width: b, .. }) => a == b,
        (TypeConstraint::Unknown { .. }, _) | (_, TypeConstraint::Unknown { .. }) => false,
        (
            TypeConstraint::ManagedValue { ty: a, .. },
            TypeConstraint::ManagedValue { ty: b, .. },
        ) => TypeKey::same_definition(a, b),
        _ => left == right,
    }
}

/// C# `LeadingLanesOfOwnType`。
fn leading_lanes_of_own_type(local: &SemanticExpression, value: &SemanticExpression) -> bool {
    let TypeConstraint::ManagedValue { ty: own, .. } = &local.ty else {
        return false;
    };
    if own.namespace.as_ref() == "System" {
        return false;
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
        && matches!(name.as_ref(), "load.unknown" | "load.compound")
        && matches!(&value.ty, TypeConstraint::Float { .. })
        && !arguments.is_empty()
    {
        let TypeConstraint::ManagedValue { ty: source, .. } = &arguments[0].ty else {
            return false;
        };
        let offset_ok =
            arguments.len() == 1 || SemanticConstants::try_int64(&arguments[1]) == Some(0);
        return offset_ok && TypeKey::same_definition(source, own);
    }
    false
}

/// C# `WiderHomogeneous`。
fn wider_homogeneous(
    existing: &TypeConstraint,
    incoming: &TypeConstraint,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> Option<TypeConstraint> {
    let (
        TypeConstraint::ManagedValue { ty: left, .. },
        TypeConstraint::ManagedValue { ty: right, .. },
    ) = (existing, incoming)
    else {
        return None;
    };
    if left == right {
        return None;
    }
    let existing_lanes = HfaValuePacking::homogeneous_count(existing, abi);
    let incoming_lanes = HfaValuePacking::homogeneous_count(incoming, abi);
    if existing_lanes <= 1 || incoming_lanes <= 1 || existing_lanes == incoming_lanes {
        return None;
    }
    if !same_vector_family(left, right) {
        return None;
    }
    if let Some(abi) = abi {
        let left_kind = abi.classify(existing).homogeneous_element_kind;
        let right_kind = abi.classify(incoming).homogeneous_element_kind;
        if left_kind != right_kind {
            return None;
        }
    }
    Some(if existing_lanes > incoming_lanes {
        existing.clone()
    } else {
        incoming.clone()
    })
}

/// C# `SameVectorFamily`。
fn same_vector_family(left: &TypeKey, right: &TypeKey) -> bool {
    if left.namespace != right.namespace {
        return false;
    }
    let left_family = vector_family_of(&left.namespace, &left.name);
    left_family.is_some() && left_family == vector_family_of(&right.namespace, &right.name)
}

/// C# `VectorFamilyOf`。
fn vector_family_of(ns: &str, name: &str) -> Option<&'static str> {
    match (ns, name) {
        ("UnityEngine", "Vector2" | "Vector3" | "Vector4") => Some("UnityVector"),
        ("System.Numerics", "Vector2" | "Vector3" | "Vector4") => Some("NumericsVector"),
        ("Unity.Mathematics", "float2" | "float3" | "float4") => Some("MathFloat"),
        ("Unity.Mathematics", "double2" | "double3" | "double4") => Some("MathDouble"),
        ("Unity.Mathematics", "half2" | "half3" | "half4") => Some("MathHalf"),
        ("Unity.Mathematics", "int2" | "int3" | "int4") => Some("MathInt"),
        ("Unity.Mathematics", "uint2" | "uint3" | "uint4") => Some("MathUInt"),
        _ => None,
    }
}

/// C# `MeetScalarFloat`。
fn meet_scalar_float(existing: &TypeConstraint, incoming: &TypeConstraint) -> TypeConstraint {
    let is_wide =
        |ty: &TypeConstraint| matches!(ty, TypeConstraint::Float { width, .. } if *width > 64);
    let is_narrow =
        |ty: &TypeConstraint| matches!(ty, TypeConstraint::Float { width, .. } if *width <= 32);
    if is_wide(existing) && matches!(incoming, TypeConstraint::Float { width, .. } if *width <= 64)
    {
        return existing.clone();
    }
    if is_wide(incoming) && matches!(existing, TypeConstraint::Float { width, .. } if *width <= 64)
    {
        return incoming.clone();
    }
    if is_narrow(existing)
        && matches!(incoming, TypeConstraint::Float { width, .. } if *width <= 64)
    {
        return existing.clone();
    }
    if is_narrow(incoming)
        && matches!(existing, TypeConstraint::Float { width, .. } if *width <= 64)
    {
        return incoming.clone();
    }
    incoming.clone()
}

/// C# `IsOperatorOverloadType`。
fn is_operator_overload_type(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::ManagedValue { ty: key, .. } if key.namespace.as_ref() != "System")
        || matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. } if key.namespace.as_ref() != "System")
}

/// C# `IsHomogeneousLaneType`。
fn is_homogeneous_lane_type(ty: &TypeConstraint, abi: Option<&dyn AbiLayoutClassifier>) -> bool {
    matches!(ty, TypeConstraint::ManagedValue { ty: key, .. } if key.namespace.as_ref() != "System")
        && (abi.is_none() || HfaValuePacking::homogeneous_count(ty, abi) > 1)
}

/// C# `OperatorResult`（本文件取 `CollectResultTypes` 那条调用：abi / expected 均为默认）。
fn operator_result(
    binary: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    operators: Option<&dyn IOperatorDeclarationLookup>,
) -> Option<TypeConstraint> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "*" | "*f" | "/" | "/f") {
        return None;
    }
    let left_type = type_of(left, locals);
    let right_type = type_of(right, locals);
    let left_overload = is_operator_overload_type(&left_type);
    let right_overload = is_operator_overload_type(&right_type);
    if left_overload == right_overload {
        return None;
    }
    let aggregate = if left_overload {
        left_type.clone()
    } else {
        right_type.clone()
    };
    if matches!(&binary.ty, TypeConstraint::Float { width: 32, .. })
        && HfaValuePacking::homogeneous_count(&aggregate, None) > 1
    {
        // expected 为 None（C# ResultType 调用不传 expected）：整颗提升在此关闭。
        return None;
    }
    let scalar_side = if left_overload { right_type } else { left_type };
    if matches!(operator.as_ref(), "*" | "/")
        && matches!(scalar_side, TypeConstraint::Integer { .. })
    {
        return None;
    }
    // 元数据里该值类型本身没有声明对应的「值类型 × 标量」运算符（例如 Quaternion 没有
    // float * Quaternion / Quaternion * float）时，标量浮点乘除只是取首 lane 参与浮点运算，
    // 结果仍是标量，不能把结果局部误定成该值类型。
    if let Some(operators) = operators
        && let TypeConstraint::ManagedValue { ty: owner, .. } = &aggregate
        && let TypeConstraint::Float { width, .. } = &scalar_side
    {
        let op_name = if matches!(operator.as_ref(), "*" | "*f") {
            "op_Multiply"
        } else {
            "op_Division"
        };
        let exact_operands: [Option<TypeConstraint>; 2] = if left_overload {
            [None, Some(scalar_side.clone())]
        } else {
            [Some(scalar_side.clone()), None]
        };
        let mut declares = operators.declares_operator(owner, op_name, &exact_operands);
        if !declares && *width == 64 && matches!(operator.as_ref(), "*f" | "/f") {
            let narrow = TypeConstraint::Float {
                width: 32,
                evidence: binary.evidence.clone(),
            };
            let narrow_operands: [Option<TypeConstraint>; 2] = if left_overload {
                [None, Some(narrow)]
            } else {
                [Some(narrow), None]
            };
            declares = operators.declares_operator(owner, op_name, &narrow_operands);
        }
        if !declares {
            return None;
        }
    }
    Some(aggregate)
}

/// C# `FloatSelectType`。
fn float_select_type(
    intrinsic: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> Option<TypeConstraint> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &intrinsic.kind
    else {
        return None;
    };
    if name.as_ref() != "ssa.select" || arguments.len() < 3 {
        return None;
    }
    if matches!(&intrinsic.ty, TypeConstraint::Float { .. }) {
        return Some(intrinsic.ty.clone());
    }
    let shape_ok = matches!(&intrinsic.ty, TypeConstraint::Integer { width, .. } if *width >= 32)
        || matches!(&intrinsic.ty, TypeConstraint::Unknown { .. });
    if !shape_ok {
        return None;
    }
    let when_true = &arguments[1];
    let when_false = &arguments[2];
    let true_float = is_float_value(when_true, Some(locals));
    let false_float = is_float_value(when_false, Some(locals));
    if !true_float && !false_float {
        return None;
    }
    let width = if type_of_float(when_true, Some(locals)) == 64
        || type_of_float(when_false, Some(locals)) == 64
    {
        64
    } else {
        32
    };
    Some(TypeConstraint::Float {
        width,
        evidence: intrinsic.evidence.clone(),
    })
}

/// C# `IsFloatValue`。
fn is_float_value(
    expression: &SemanticExpression,
    locals: Option<&HashMap<i32, TypeConstraint>>,
) -> bool {
    let ty = match locals {
        Some(locals) => type_of(expression, locals),
        None => expression.ty.clone(),
    };
    matches!(ty, TypeConstraint::Float { .. })
        || matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(_) | ConstValue::F64(_),
                ..
            }
        )
}

/// C# `TypeOfFloat`。
fn type_of_float(
    expression: &SemanticExpression,
    locals: Option<&HashMap<i32, TypeConstraint>>,
) -> i32 {
    let ty = match locals {
        Some(locals) => type_of(expression, locals),
        None => expression.ty.clone(),
    };
    if matches!(&ty, TypeConstraint::Float { width: 64, .. })
        || matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(_),
                ..
            }
        )
    {
        64
    } else {
        32
    }
}

/// C# `ScalarMathFType`。
fn scalar_math_f_type(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> Option<TypeConstraint> {
    if let SemanticExpressionKind::Call {
        method,
        display_name,
        arguments,
        ..
    } = &expression.kind
        && is_scalar_math_f(method.as_ref().map(|m| &m.declaring_type), display_name)
        && !arguments.is_empty()
        && arguments
            .iter()
            .all(|argument| is_scalar_float32(argument, locals))
    {
        return Some(TypeConstraint::Float {
            width: 32,
            evidence: expression.evidence.clone(),
        });
    }
    None
}

/// C# `IsScalarMathF`。
fn is_scalar_math_f(declaring: Option<&TypeKey>, display_name: &str) -> bool {
    declaring.is_some_and(|key| key.name.as_ref() == "MathF")
        && matches!(display_name, "Abs" | "Max" | "Min")
}

/// C# `IsLaneWiseFloat`。
fn is_lane_wise_float(expression: &SemanticExpression) -> bool {
    if let SemanticExpressionKind::Call { display_name, .. } = &expression.kind {
        matches!(display_name.as_ref(), "Abs" | "Max" | "Min" | "Clamp" | "Clamp01" | "Exp2")
            // smax/smin 收成的 Math.Max(int, int) 不是逐 lane 的 float。
            && !matches!(expression.ty, TypeConstraint::Integer { .. })
    } else {
        false
    }
}

/// C# `ResultType`。
fn result_type(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    operators: Option<&dyn IOperatorDeclarationLookup>,
) -> Option<TypeConstraint> {
    if matches!(&expression.kind, SemanticExpressionKind::Binary { .. })
        && let Some(vector) = operator_result(expression, locals, operators)
    {
        return Some(vector);
    }
    if matches!(
        &expression.kind,
        SemanticExpressionKind::RuntimeIntrinsic { .. }
    ) && let Some(selected) = float_select_type(expression, locals)
    {
        return Some(selected);
    }
    if let Some(math) = scalar_math_f_type(expression, locals) {
        return Some(math);
    }
    // 寄存器宽度的局部接住了值类型字段/调用：随后 new Vector2(local, y) 才能看见第一实参已经是目标类型。
    if let TypeConstraint::ManagedValue { ty: key, .. } = &expression.ty
        && key.namespace.as_ref() != "System"
    {
        return Some(expression.ty.clone());
    }
    // `a.z - b.z` 的局部还停在整数宽度时，后面的 `useZ ? t : 0` 会落成 object / 0UL。
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
    {
        if is_scalar_float32(left, locals) && is_scalar_float32(right, locals) {
            return Some(TypeConstraint::Float {
                width: 32,
                evidence: expression.evidence.clone(),
            });
        }
        return Some(match &expression.ty {
            TypeConstraint::Float { .. } => expression.ty.clone(),
            _ => TypeConstraint::Float {
                width: 32,
                evidence: expression.evidence.clone(),
            },
        });
    }
    // 读一条 lane 不会比 q 还宽。
    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
        && name.as_ref() == "load.compound_part"
        && matches!(&expression.ty, TypeConstraint::Float { width, .. } if *width > 64)
    {
        return Some(TypeConstraint::Float {
            width: 32,
            evidence: expression.evidence.clone(),
        });
    }
    if matches!(&expression.ty, TypeConstraint::Float { .. }) {
        return Some(expression.ty.clone());
    }
    None
}

/// C# `PromotePackedRegisters`。
fn promote_packed_registers(
    method: &SemanticMethod,
    locals: &mut HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: &DefinitionsMap,
) {
    let mut packed: HashSet<i32> = HashSet::new();
    for expression in method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(|statement| SemanticExpressionWalk::all_statement(statement))
    {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.compound_part" | "insert.compound_part")
            && arguments.len() >= 2
            && let Some(index) = SemanticConstants::try_int64(&arguments[1])
            && index > 0
            && let Some(packed_id) = local_id(&arguments[0])
        {
            packed.insert(packed_id);
        }
    }
    if packed.is_empty() {
        return;
    }
    let packed_ids: Vec<i32> = packed.iter().copied().collect();
    for id in &packed_ids {
        if let Some(defined) = definitions.get(id)
            && let Some(source) =
                homogeneous_source_type(defined, locals, abi, definitions, &mut HashSet::new(), 0)
        {
            // C# 构造 `new Local(id, "v", source, source.Evidence)` 只为喂 TryPromote 取 id
            // ——表达式的类型就是 source。
            try_promote(*id, &source, &source, &packed, locals, abi, definitions, false);
        }
    }
    for expression in method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(|statement| SemanticExpressionWalk::all_statement(statement))
    {
        match &expression.kind {
            SemanticExpressionKind::NewObject { arguments, .. }
                if HfaValuePacking::homogeneous_count(&expression.ty, abi) > 1 =>
            {
                for argument in arguments.iter() {
                    // C# `TryPromote(argument, created.Type, …)`。
                    try_promote_expr(
                        argument,
                        &expression.ty,
                        &packed,
                        locals,
                        abi,
                        definitions,
                        true,
                    );
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(
                operator.as_ref(),
                "*" | "*f" | "/" | "/f" | "+" | "+f" | "-" | "-f"
            ) =>
            {
                let left_type = type_of(left, locals);
                let right_type = type_of(right, locals);
                if is_operator_overload_type(&left_type) {
                    try_promote_expr(right, &left_type, &packed, locals, abi, definitions, true);
                }
                if is_operator_overload_type(&right_type) {
                    try_promote_expr(left, &right_type, &packed, locals, abi, definitions, true);
                }
                if let Some(left_host) = try_lane_host(left)
                    && let Some(from_right) = homogeneous_source_type(
                        right,
                        locals,
                        abi,
                        definitions,
                        &mut HashSet::new(),
                        0,
                    )
                {
                    try_promote_expr(
                        &left_host,
                        &from_right,
                        &packed,
                        locals,
                        abi,
                        definitions,
                        true,
                    );
                }
                if let Some(right_host) = try_lane_host(right)
                    && let Some(from_left) = homogeneous_source_type(
                        left,
                        locals,
                        abi,
                        definitions,
                        &mut HashSet::new(),
                        0,
                    )
                {
                    try_promote_expr(
                        &right_host,
                        &from_left,
                        &packed,
                        locals,
                        abi,
                        definitions,
                        true,
                    );
                }
                if let (Some(left_host), Some(right_host)) =
                    (try_lane_host(left), try_lane_host(right))
                {
                    if let Some(left_owner) = homogeneous_source_type(
                        &left_host,
                        locals,
                        abi,
                        definitions,
                        &mut HashSet::new(),
                        0,
                    ) {
                        try_promote_expr(
                            &right_host,
                            &left_owner,
                            &packed,
                            locals,
                            abi,
                            definitions,
                            true,
                        );
                    }
                    if let Some(right_owner) = homogeneous_source_type(
                        &right_host,
                        locals,
                        abi,
                        definitions,
                        &mut HashSet::new(),
                        0,
                    ) {
                        try_promote_expr(
                            &left_host,
                            &right_owner,
                            &packed,
                            locals,
                            abi,
                            definitions,
                            true,
                        );
                    }
                }
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(
                display_name.as_ref(),
                "op_Multiply" | "op_Addition" | "op_Subtraction"
            ) =>
            {
                for argument in arguments.iter() {
                    let ty = type_of(argument, locals);
                    if !is_operator_overload_type(&ty) {
                        continue;
                    }
                    for other in arguments.iter() {
                        try_promote_expr(other, &ty, &packed, locals, abi, definitions, true);
                    }
                }
            }
            _ => {}
        }
    }
}

/// C# `TryLaneHost`（PromotePackedRegisters 用的一版：取 load.compound_part 的宿主）。
fn try_lane_host(expression: &SemanticExpression) -> Option<SemanticExpression> {
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && name.as_ref() == "load.compound_part"
        && !arguments.is_empty()
    {
        return Some(arguments[0].clone());
    }
    None
}

/// C# `HomogeneousSourceType`。
fn homogeneous_source_type(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: &DefinitionsMap,
    visiting: &mut HashSet<i32>,
    depth: i32,
) -> Option<TypeConstraint> {
    if depth > 64 {
        return None;
    }
    let current_arc = Arc::new(expression.clone());
    let current = SemanticDefinitions::deref(&current_arc, definitions);
    let typed = type_of(&current, locals);
    if is_homogeneous_lane_type(&typed, abi) {
        return Some(typed);
    }
    match &current.kind {
        SemanticExpressionKind::Local { id, .. } => {
            if visiting.insert(*id)
                && let Some(defined) = definitions.get(id)
            {
                let defined_clone = (**defined).clone();
                return homogeneous_source_type(
                    &defined_clone,
                    locals,
                    abi,
                    definitions,
                    visiting,
                    depth + 1,
                );
            }
            None
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "insert.compound_part" && !arguments.is_empty() => {
            let first = arguments[0].clone();
            homogeneous_source_type(&first, locals, abi, definitions, visiting, depth + 1)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "load.compound"
            && !arguments.is_empty()
            && (arguments.len() == 1 || SemanticConstants::try_int64(&arguments[1]) == Some(0)) =>
        {
            let first = arguments[0].clone();
            homogeneous_source_type(&first, locals, abi, definitions, visiting, depth + 1)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(
            operator.as_ref(),
            "+" | "+f" | "-" | "-f" | "*" | "*f" | "/" | "/f"
        ) =>
        {
            let left_src =
                homogeneous_source_type(left, locals, abi, definitions, visiting, depth + 1);
            let right_src =
                homogeneous_source_type(right, locals, abi, definitions, visiting, depth + 1);
            if let (Some(left_type), Some(right_type)) = (&left_src, &right_src)
                && let (Some(left_key), Some(right_key)) = (
                    HfaValuePacking::type_key_of(left_type),
                    HfaValuePacking::type_key_of(right_type),
                )
                && TypeKey::same_definition(&left_key, &right_key)
            {
                return left_src;
            }
            left_src.or(right_src)
        }
        _ => {
            if is_homogeneous_lane_type(&current.ty, abi) {
                Some(current.ty.clone())
            } else {
                None
            }
        }
    }
}

/// C# `TryPromote`（按表达式取 id 版）。
fn try_promote_expr(
    expression: &SemanticExpression,
    ty: &TypeConstraint,
    packed: &HashSet<i32>,
    locals: &mut HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: &DefinitionsMap,
    from_usage_context: bool,
) {
    if let Some(id) = local_id(expression) {
        try_promote(
            id,
            &expression.ty,
            ty,
            packed,
            locals,
            abi,
            definitions,
            from_usage_context,
        );
    }
}

/// C# `TryPromote`。
fn try_promote(
    id: i32,
    expression_ty: &TypeConstraint,
    ty: &TypeConstraint,
    packed: &HashSet<i32>,
    locals: &mut HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: &DefinitionsMap,
    from_usage_context: bool,
) {
    if !packed.contains(&id) {
        return;
    }
    if let Some(existing) = locals.get(&id)
        && matches!(existing, TypeConstraint::ManagedValue { .. })
    {
        return;
    }
    // C# `FitsRegister`：一颗 d 寄存器局部（Float64）只有 8 字节，装不下比它大的值。
    // C# 判的是传入表达式自身的类型，故这里收 `expression_ty`，而不是查 `locals`。
    let fits = !matches!(expression_ty, TypeConstraint::Float { width: 64, .. })
        || abi.map_or(true, |abi| abi.classify(ty).size <= 8);
    if !fits {
        return;
    }
    if from_usage_context
        && let Some(defined) = definitions.get(&id)
        && is_managed_layout_owned_definition(defined)
    {
        return;
    }
    locals.insert(id, ty.clone());
}

/// C# `IsManagedLayoutOwnedDefinition`。
fn is_managed_layout_owned_definition(defined: &SemanticExpression) -> bool {
    match &defined.kind {
        SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Field { .. } => true,
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "load.compound" | "load.unknown") && !arguments.is_empty() => {
            matches!(
                &arguments[0].ty,
                TypeConstraint::ManagedReference { ty: Some(_), .. }
            ) || matches!(&arguments[0].ty, TypeConstraint::ManagedValue { .. })
                || matches!(
                    &arguments[0].ty,
                    TypeConstraint::ManagedByRef { ty: Some(_), .. }
                )
        }
        _ => false,
    }
}

/// C# `PromotePeeledLaneRegisters`。
fn promote_peeled_lane_registers(
    method: &SemanticMethod,
    locals: &mut HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
) {
    if abi.is_none() {
        return;
    }
    let mut assignments: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            assignments
                .entry(*id)
                .or_default()
                .push(SemanticExpression::clone(value));
        }
    }
    let mut lifted: HashMap<i32, TypeConstraint> = HashMap::new();
    for (id, values) in &assignments {
        if let Some(existing) = locals.get(id)
            && matches!(existing, TypeConstraint::ManagedValue { .. })
        {
            continue;
        }
        let mut ty: Option<TypeConstraint> = None;
        let mut matches_all = true;
        for value in values {
            let Some(next) = try_assigned_homogeneous(value, abi) else {
                matches_all = false;
                break;
            };
            match &ty {
                None => ty = Some(next),
                Some(already) => {
                    let (Some(already_key), Some(incoming_key)) = (
                        HfaValuePacking::type_key_of(already),
                        HfaValuePacking::type_key_of(&next),
                    ) else {
                        matches_all = false;
                        break;
                    };
                    if !TypeKey::same_definition(&already_key, &incoming_key) {
                        matches_all = false;
                        break;
                    }
                }
            }
        }
        if matches_all && ty.is_some() {
            lifted.insert(*id, ty.unwrap());
        }
    }
    if lifted.is_empty() {
        return;
    }
    let mut homogeneous: HashSet<i32> = HashSet::new();
    let mut scalar: HashSet<i32> = HashSet::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        classify_homogeneous_uses_statement(statement, &lifted, abi, &mut homogeneous, &mut scalar);
    }
    for (id, ty) in lifted {
        if homogeneous.contains(&id) && !scalar.contains(&id) {
            locals.insert(id, ty);
        }
    }
}

/// C# `TryAssignedHomogeneous`（3629–3640）。
fn try_assigned_homogeneous(
    value: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> Option<TypeConstraint> {
    if matches!(&value.ty, TypeConstraint::ManagedValue { .. })
        && HfaValuePacking::homogeneous_count(&value.ty, abi) > 1
    {
        return Some(value.ty.clone());
    }
    try_lift_first_lane(value, None, None, abi).map(|lifted| lifted.ty)
}

/// C# `ClassifyHomogeneousUses`（statement 版）。
fn classify_homogeneous_uses_statement(
    statement: &SemanticStatement,
    lifted: &HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    homogeneous: &mut HashSet<i32>,
    scalar: &mut HashSet<i32>,
) {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            if matches!(target.kind, SemanticExpressionKind::Field { .. })
                && let Some(stored) = local_id(value)
            {
                record_declared_use(stored, &target.ty, lifted, abi, homogeneous, scalar);
            }
            classify_homogeneous_uses_expression(value, lifted, abi, homogeneous, scalar);
        }
        SemanticStatementKind::Expression { value } => {
            classify_homogeneous_uses_expression(value, lifted, abi, homogeneous, scalar);
        }
        SemanticStatementKind::Return { value: Some(value) } => {
            classify_homogeneous_uses_expression(value, lifted, abi, homogeneous, scalar);
        }
        SemanticStatementKind::Throw { value, .. } => {
            classify_homogeneous_uses_expression(value, lifted, abi, homogeneous, scalar);
        }
        SemanticStatementKind::ConditionalBranch { condition, .. } => {
            classify_homogeneous_uses_expression(condition, lifted, abi, homogeneous, scalar);
        }
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
            for argument in arguments.iter() {
                classify_homogeneous_uses_expression(argument, lifted, abi, homogeneous, scalar);
            }
        }
        _ => {}
    }
}

/// C# `ClassifyHomogeneousUses`（expression 版）。
fn classify_homogeneous_uses_expression(
    expression: &SemanticExpression,
    lifted: &HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    homogeneous: &mut HashSet<i32>,
    scalar: &mut HashSet<i32>,
) {
    match &expression.kind {
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            parameter_types,
            display_name,
            ..
        } => {
            classify_call_uses(expression, lifted, abi, homogeneous, scalar);
            if let Some(receiver_expr) = receiver {
                classify_homogeneous_uses_expression(
                    receiver_expr,
                    lifted,
                    abi,
                    homogeneous,
                    scalar,
                );
            }
            for argument in arguments.iter() {
                if !matches!(argument.kind, SemanticExpressionKind::Local { .. }) {
                    classify_homogeneous_uses_expression(
                        argument,
                        lifted,
                        abi,
                        homogeneous,
                        scalar,
                    );
                }
            }
            let _ = (display_name, parameter_types);
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            // `new Vector2(x, y)` 实参个数等于分量数：每个实参都是标量分量。
            let componentwise =
                arguments.len() as i32 >= HfaValuePacking::homogeneous_count(&expression.ty, abi);
            for argument in arguments.iter() {
                if let Some(packed) = local_id(argument) {
                    if componentwise {
                        record_scalar_local(argument, lifted, scalar);
                    } else {
                        record_declared_use(
                            packed,
                            &expression.ty,
                            lifted,
                            abi,
                            homogeneous,
                            scalar,
                        );
                    }
                    continue;
                }
                classify_homogeneous_uses_expression(argument, lifted, abi, homogeneous, scalar);
            }
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            record_scalar_local(left, lifted, scalar);
            record_scalar_local(right, lifted, scalar);
            classify_homogeneous_uses_expression(left, lifted, abi, homogeneous, scalar);
            classify_homogeneous_uses_expression(right, lifted, abi, homogeneous, scalar);
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => {
            if !matches!(receiver.kind, SemanticExpressionKind::Local { .. }) {
                classify_homogeneous_uses_expression(receiver, lifted, abi, homogeneous, scalar);
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => {
            if matches!(name.as_ref(), "load.compound_part" | "insert.compound_part")
                && !arguments.is_empty()
                && let Some(part_id) = local_id(&arguments[0])
                && lifted.contains_key(&part_id)
            {
                homogeneous.insert(part_id);
                return;
            }
            for argument in arguments.iter() {
                record_scalar_local(argument, lifted, scalar);
                if !matches!(argument.kind, SemanticExpressionKind::Local { .. }) {
                    classify_homogeneous_uses_expression(
                        argument,
                        lifted,
                        abi,
                        homogeneous,
                        scalar,
                    );
                }
            }
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            record_scalar_local(operand, lifted, scalar);
            classify_homogeneous_uses_expression(operand, lifted, abi, homogeneous, scalar);
        }
        _ => {}
    }
}

/// C# `ClassifyCallUses`。
fn classify_call_uses(
    call: &SemanticExpression,
    lifted: &HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    homogeneous: &mut HashSet<i32>,
    scalar: &mut HashSet<i32>,
) {
    let SemanticExpressionKind::Call {
        display_name,
        arguments,
        parameter_types,
        ..
    } = &call.kind
    else {
        return;
    };
    for (index, argument) in arguments.iter().enumerate() {
        let Some(id) = local_id(argument) else {
            continue;
        };
        if !lifted.contains_key(&id) {
            continue;
        }
        if !parameter_types.is_empty() && index < parameter_types.len() {
            record_declared_use(
                id,
                &parameter_types[index],
                lifted,
                abi,
                homogeneous,
                scalar,
            );
            continue;
        }
        if parameter_types.is_empty()
            && arguments.len() == 1
            && display_name.len() > 4
            && display_name.starts_with("set_")
        {
            homogeneous.insert(id);
            continue;
        }
        scalar.insert(id);
    }
}

/// C# `RecordDeclaredUse`。
fn record_declared_use(
    id: i32,
    declared: &TypeConstraint,
    lifted: &HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    homogeneous: &mut HashSet<i32>,
    scalar: &mut HashSet<i32>,
) {
    if !lifted.contains_key(&id) {
        return;
    }
    if HfaValuePacking::homogeneous_count(declared, abi) > 1 {
        homogeneous.insert(id);
    } else {
        scalar.insert(id);
    }
}

/// C# `RecordScalarLocal`。
fn record_scalar_local(
    expression: &SemanticExpression,
    lifted: &HashMap<i32, TypeConstraint>,
    scalar: &mut HashSet<i32>,
) {
    if let Some(id) = local_id(expression)
        && lifted.contains_key(&id)
    {
        scalar.insert(id);
    }
}

/// C# `PromoteReturnedHomogeneousLocals`。
fn promote_returned_homogeneous_locals(
    method: &SemanticMethod,
    locals: &mut HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
) {
    if HfaValuePacking::homogeneous_count(&method.return_type, abi) <= 1 {
        return;
    }
    let mut assigns: HashMap<i32, SemanticExpression> = HashMap::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            assigns.insert(*id, (**value).clone());
        }
    }
    let mut seen: HashSet<i32> = HashSet::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind {
            let value_clone = (**value).clone();
            promote_packed_sources(
                &value_clone,
                &method.return_type,
                &assigns,
                locals,
                &mut seen,
            );
        }
    }
}

/// C# `PromoteIncompleteInsertLocals`。
fn promote_incomplete_insert_locals(
    method: &SemanticMethod,
    locals: &mut HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
) {
    if HfaValuePacking::homogeneous_count(&method.return_type, abi) <= 1 {
        return;
    }
    let mut defs_by_local: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
    let mut read_locals: HashSet<i32> = HashSet::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        let mut assign_target: Option<Arc<SemanticExpression>> = None;
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            assign_target = Some(target.clone());
            defs_by_local
                .entry(*id)
                .or_default()
                .push(SemanticExpression::clone(value));
        }
        let assign_target_ref = assign_target.as_ref();
        for node in SemanticExpressionWalk::all_statement(statement) {
            if matches!(&node.kind, SemanticExpressionKind::Local { .. })
                && assign_target_ref.is_none_or(|target| !Arc::ptr_eq(&node, target))
                && let SemanticExpressionKind::Local { id, .. } = &node.kind
            {
                read_locals.insert(*id);
            }
        }
    }
    let mut flows_to_return: HashSet<i32> = HashSet::new();
    let mut queue: std::collections::VecDeque<i32> = std::collections::VecDeque::new();
    let enqueue_locals = |expr: &SemanticExpression,
                          flows: &mut HashSet<i32>,
                          queue: &mut std::collections::VecDeque<i32>| {
        for node in SemanticExpressionWalk::all(Some(&Arc::new(expr.clone()))) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && flows.insert(*id)
            {
                queue.push_back(*id);
            }
        }
    };
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind {
            let value_clone = (**value).clone();
            enqueue_locals(&value_clone, &mut flows_to_return, &mut queue);
        }
    }
    while let Some(id) = queue.pop_front() {
        if let Some(exprs) = defs_by_local.get(&id).cloned() {
            for expr in &exprs {
                enqueue_locals(expr, &mut flows_to_return, &mut queue);
            }
        }
    }
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };
        let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind else {
            continue;
        };
        if (read_locals.contains(local_id) && !flows_to_return.contains(local_id))
            || HfaValuePacking::homogeneous_count(&type_of(target, locals), abi) > 1
            || !is_incomplete_insert_nest(value, abi)
        {
            continue;
        }
        locals.insert(*local_id, method.return_type.clone());
    }
}

/// C# `IsIncompleteInsertNest`。
fn is_incomplete_insert_nest(
    expression: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> bool {
    let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
        return false;
    };
    if name.as_ref() != "insert.compound_part" {
        return false;
    }
    let mut written: HashMap<i64, SemanticExpression> = HashMap::new();
    let _seed = collect_inserted_lanes(expression, &mut written, None);
    if written.is_empty() {
        return false;
    }
    let inferred = infer_homogeneous_type(&written, abi, None, &expression.evidence);
    inferred.is_none()
        || inferred
            .is_some_and(|ty| HfaValuePacking::homogeneous_count(&ty, abi) > written.len() as i32)
}

/// C# `ScalarLaneName`。
fn scalar_lane_name(name: &str) -> Option<&'static str> {
    match name {
        "Vector2" | "Vector3" | "Vector4" | "Quaternion" => Some("x"),
        "Color" => Some("r"),
        _ => None,
    }
}

/// C# `LaneName`。
fn lane_name(type_name_: &str, index: i32) -> Option<&'static str> {
    match (type_name_, index) {
        ("Color", 0) => Some("r"),
        ("Color", 1) => Some("g"),
        ("Color", 2) => Some("b"),
        ("Color", 3) => Some("a"),
        ("Vector2" | "Vector3" | "Vector4" | "Quaternion", 0) => Some("x"),
        ("Vector2" | "Vector3" | "Vector4" | "Quaternion", 1) => Some("y"),
        ("Vector3" | "Vector4" | "Quaternion", 2) => Some("z"),
        ("Vector4" | "Quaternion", 3) => Some("w"),
        _ => None,
    }
}

/// C# `IsLaneName`。
fn is_lane_name(name: &str, index: i32) -> bool {
    match index {
        0 => matches!(name, "x" | "r"),
        1 => matches!(name, "y" | "g"),
        2 => matches!(name, "z" | "b"),
        3 => matches!(name, "w" | "a"),
        _ => false,
    }
}

/// C# `TryHomogeneousLaneIndex`。
fn try_homogeneous_lane_index(name: &str) -> Option<i32> {
    match name {
        "x" | "r" => Some(0),
        "y" | "g" => Some(1),
        "z" | "b" => Some(2),
        "w" | "a" => Some(3),
        _ => None,
    }
}

/// C# `HomogeneousConstructorCount`。
fn homogeneous_constructor_count(name: &str) -> usize {
    match name {
        "Vector2" => 2,
        "Vector3" => 3,
        "Vector4" | "Quaternion" | "Color" => 4,
        _ => 0,
    }
}

/// C# `NewHomogeneous`。
fn new_homogeneous(
    type_key: &TypeKey,
    arguments: &[SemanticExpression],
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: type_key.clone(),
            arguments: Arc::from(arguments.to_vec()),
            parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
            members: Arc::from(Vec::new()),
            collection_items: Arc::from(Vec::new()),
        },
        ty: TypeConstraint::ManagedValue {
            ty: type_key.clone(),
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    }
}

/// well-known 4 路 HFA 键（C# `WellKnownVector2`/`WellKnownVector4`）。
fn well_known_vector2() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Vector2")
}

fn well_known_vector4() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Vector4")
}

/// C# `InsertedLane`。
fn inserted_lane(value: &SemanticExpression, evidence: &EvidenceSet) -> SemanticExpression {
    if let TypeConstraint::ManagedValue { ty: key, .. } = &value.ty
        && let Some(name) = scalar_lane_name(&key.name)
    {
        return SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: FieldKey::new(key.clone(), name),
                receiver: Some(Arc::new(value.clone())),
                is_static: false,
            },
            ty: TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        };
    }
    value.clone()
}

/// C# `IsScalarFloat32`。
fn is_scalar_float32(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> bool {
    if matches!(type_of(expression, locals), TypeConstraint::Float { width, .. } if width <= 32) {
        return true;
    }
    if matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::F32(_),
            ..
        }
    ) {
        return true;
    }
    if matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::F64(v),
            ..
        } if *v == 0.0
    ) {
        return true;
    }
    if matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::F32(v),
            ..
        } if *v == 0.0
    ) {
        return true;
    }
    matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. } if SemanticConstants::try_int64_value(value) == Some(0))
}

/// C# `IsFloatLaneValue`。
fn is_float_lane_value(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> bool {
    if is_scalar_float32(expression, locals) {
        return true;
    }
    if matches!(expression.ty, TypeConstraint::ManagedValue { .. })
        || matches!(
            type_of(expression, locals),
            TypeConstraint::ManagedValue { .. }
        )
    {
        return false;
    }
    matches!(expression.ty, TypeConstraint::Float { .. })
        || matches!(type_of(expression, locals), TypeConstraint::Float { .. })
}

/// C# `NarrowFloat32`。
fn narrow_float32(
    expression: &SemanticExpression,
    evidence: &EvidenceSet,
    locals: &HashMap<i32, TypeConstraint>,
) -> SemanticExpression {
    if is_scalar_float32(expression, locals) {
        return expression.clone();
    }
    SemanticExpression {
        kind: SemanticExpressionKind::Unary {
            operator: Arc::from("float_convert"),
            operand: Arc::new(expression.clone()),
        },
        ty: TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    }
}

/// C# `IsFloatLane`。
fn is_float_lane(expression: &SemanticExpression, locals: &HashMap<i32, TypeConstraint>) -> bool {
    if matches!(&expression.ty, TypeConstraint::Float { width, .. } if *width <= 32) {
        return true;
    }
    match &expression.kind {
        SemanticExpressionKind::Field { .. } | SemanticExpressionKind::Constant { .. } => true,
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(
            operator.as_ref(),
            "+f" | "-f" | "*f" | "/f" | "+" | "-" | "*" | "/"
        ) =>
        {
            is_float_lane(left, locals) && is_float_lane(right, locals)
        }
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(operator.as_ref(), "-" | "neg" | "fneg") =>
        {
            is_float_lane(operand, locals)
        }
        _ => is_scalar_float32(expression, locals),
    }
}

/// C# `IsFloatLaneExpression`。
fn is_float_lane_expression(expression: &SemanticExpression) -> bool {
    matches!(expression.ty, TypeConstraint::Float { .. })
        || matches!(&expression.kind, SemanticExpressionKind::Field { .. } if matches!(expression.ty, TypeConstraint::Float { .. }))
        || matches!(&expression.kind, SemanticExpressionKind::Call { .. } if matches!(expression.ty, TypeConstraint::Float { .. }))
        || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { .. } if matches!(expression.ty, TypeConstraint::Float { .. }))
        || matches!(&expression.kind, SemanticExpressionKind::Binary { .. })
        || matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(_) | ConstValue::F64(_),
                ..
            }
        )
}

/// C# `IsAddOrSub`。
fn is_add_or_sub(op: &str) -> Option<&'static str> {
    match op {
        "+" | "+f" | "add" | "fadd" => Some("+f"),
        "-" | "-f" | "sub" | "fsub" => Some("-f"),
        _ => None,
    }
}

/// C# `IsMulOrDiv`。
fn is_mul_or_div(op: &str) -> Option<&'static str> {
    match op {
        "*" | "*f" | "mul" | "fmul" => Some("*f"),
        "/" | "/f" | "div" | "fdiv" => Some("/f"),
        _ => None,
    }
}

/// C# `TryFloatPairInsert`。
fn try_float_pair_insert(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: &DefinitionsMap,
    state: &LeftoverState,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> Option<SemanticExpression> {
    // Vector2 / Vector4 / Quaternion / Color 的分量都是 32 位 float；显式 64 位 lane 绝不能打包成 Vector2。
    let (insert_access_width, insert_arguments, insert_ty, insert_evidence) =
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
            && name.as_ref() == "insert.compound_part"
        {
            (
                *access_width,
                arguments.clone(),
                expression.ty.clone(),
                expression.evidence.clone(),
            )
        } else {
            return None;
        };
    if insert_access_width > 4 {
        return None;
    }
    if insert_arguments.len() == 3
        && let Some(index) = SemanticConstants::try_int64(&insert_arguments[1])
        && index == 1
    {
        let aggregate = &insert_arguments[0];
        let value = &insert_arguments[2];
        let inserted = inserted_lane(value, &insert_evidence);
        if is_scalar_float32(aggregate, locals) && is_float_lane_value(&inserted, locals) {
            // 若 insert 本身已携带明确的非 UnityEngine 二元浮点值类型，保留之；否则才回落到 WellKnownVector2。
            let pair_type: TypeKey = match &insert_ty {
                TypeConstraint::ManagedValue {
                    ty: explicit_pair, ..
                } if matches!(explicit_pair.name.as_ref(), "float2" | "Vector2") => {
                    explicit_pair.clone()
                }
                TypeConstraint::ManagedValue {
                    ty: custom_pair, ..
                } if *custom_pair != well_known_vector2()
                    && HfaValuePacking::homogeneous_count(&insert_ty, abi) == 2 =>
                {
                    custom_pair.clone()
                }
                _ => well_known_vector2(),
            };
            return Some(new_homogeneous(
                &pair_type,
                &[
                    narrow_float32(aggregate, &insert_evidence, locals),
                    narrow_float32(&inserted, &insert_evidence, locals),
                ],
                &insert_evidence,
            ));
        }
    }
    if insert_arguments.len() == 3
        && let Some(written_index) = SemanticConstants::try_int64(&insert_arguments[1])
        && (0..=3).contains(&written_index)
    {
        let base_aggregate = &insert_arguments[0];
        let written_value = &insert_arguments[2];
        let inserted = inserted_lane(written_value, &insert_evidence);
        if is_float_lane_value(&inserted, locals) {
            let base_arc = Arc::new(base_aggregate.clone());
            let host = SemanticDefinitions::deref(&base_arc, definitions);
            let packed_new: Option<SemanticExpression> = if let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } = &host.kind
                && arguments.len() == 4
                && matches!(
                    object_type.name.as_ref(),
                    "Quaternion" | "Vector4" | "Color" | "float4"
                ) {
                Some((*host).clone())
            } else {
                try_materialize_vector_shuffle(&host, locals, definitions, state)
                        .filter(|shuffled| {
                            matches!(&shuffled.kind, SemanticExpressionKind::NewObject { arguments: args, .. } if args.len() == 4)
                        })
            };
            if let Some(packed) = packed_new
                && let SemanticExpressionKind::NewObject { arguments, .. } = &packed.kind
                && arguments.len() == 4
            {
                let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                new_arguments[written_index as usize] =
                    narrow_float32(&inserted, &insert_evidence, locals);
                if let SemanticExpressionKind::NewObject {
                    object_type,
                    parameter_types,
                    members,
                    collection_items,
                    ..
                } = &packed.kind
                {
                    return Some(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: Arc::from(new_arguments),
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: packed.ty.clone(),
                        evidence: packed.evidence.clone(),
                    });
                }
            }
        }
    }
    let mut written: HashMap<i64, SemanticExpression> = HashMap::new();
    let seed = collect_inserted_lanes(expression, &mut written, Some(definitions));
    if let SemanticExpressionKind::NewObject {
        object_type: seed_type,
        arguments: seed_args,
        ..
    } = &seed.kind
        && seed_args.len() == 2
        && matches!(seed_type.name.as_ref(), "Vector2" | "float2")
        && let Some(z) = written.get(&2)
    {
        let quad_type: TypeKey = match &insert_ty {
            TypeConstraint::ManagedValue {
                ty: explicit_quad, ..
            } if HfaValuePacking::homogeneous_count(&insert_ty, abi) == 4 => explicit_quad.clone(),
            _ if seed_type.name.as_ref() == "float2" => TypeKey {
                assembly: seed_type.assembly.clone(),
                namespace: seed_type.namespace.clone(),
                name: Arc::from("float4"),
                generic_arguments: seed_type.generic_arguments.clone(),
            },
            _ if seed_type.namespace.as_ref() == "System.Numerics" => TypeKey {
                assembly: seed_type.assembly.clone(),
                namespace: seed_type.namespace.clone(),
                name: Arc::from("Vector4"),
                generic_arguments: seed_type.generic_arguments.clone(),
            },
            _ => well_known_vector4(),
        };
        let z_lane = inserted_lane(z, &insert_evidence);
        if let Some(w) = written.get(&3) {
            let w_lane = inserted_lane(w, &insert_evidence);
            if is_float_lane(&z_lane, locals) && is_float_lane(&w_lane, locals) {
                return Some(new_homogeneous(
                    &quad_type,
                    &[
                        seed_args[0].clone(),
                        seed_args[1].clone(),
                        narrow_float32(&z_lane, &insert_evidence, locals),
                        narrow_float32(&w_lane, &insert_evidence, locals),
                    ],
                    &insert_evidence,
                ));
            }
        } else if written.len() == 1 && is_float_lane(&z_lane, locals) {
            // ARM64 上 Vector2 存于 64 位 d 寄存器（高 64 位恒为 0），ins v.s[2], sN 写第 2 路后第 3 路严格为 0f。
            let zero = SemanticExpression::constant(
                ConstValue::F32(0.0),
                TypeConstraint::Float {
                    width: 32,
                    evidence: insert_evidence.clone(),
                },
                insert_evidence.clone(),
            );
            return Some(new_homogeneous(
                &quad_type,
                &[
                    seed_args[0].clone(),
                    seed_args[1].clone(),
                    narrow_float32(&z_lane, &insert_evidence, locals),
                    zero,
                ],
                &insert_evidence,
            ));
        }
    }
    None
}

/// C# `CollectInsertedLanes`。
fn collect_inserted_lanes(
    expression: &SemanticExpression,
    lanes: &mut HashMap<i64, SemanticExpression>,
    definitions: Option<&DefinitionsMap>,
) -> SemanticExpression {
    let mut owned: Option<SemanticExpression>;
    let mut expr_ref: &SemanticExpression = expression;
    for _depth in 0..8 {
        if definitions.is_some() && matches!(expr_ref.kind, SemanticExpressionKind::Local { .. }) {
            let expr_arc = Arc::new(expr_ref.clone());
            let next = SemanticDefinitions::deref(&expr_arc, definitions.expect("checked"));
            if Arc::ptr_eq(&next, &expr_arc) {
                break;
            }
            owned = Some((*next).clone());
            expr_ref = owned.as_ref().expect("just set");
            continue;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expr_ref.kind
        else {
            break;
        };
        if name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
            break;
        }
        let Some(part) = SemanticConstants::try_int64(&arguments[1]) else {
            break;
        };
        if !(0..=7).contains(&part) {
            break;
        }
        lanes.entry(part).or_insert_with(|| arguments[2].clone());
        owned = Some(arguments[0].clone());
        expr_ref = owned.as_ref().expect("just set");
    }
    expr_ref.clone()
}

/// C# `TryRev64Swap`。
fn try_rev64_swap(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: &DefinitionsMap,
    state: &LeftoverState,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != "arm64.rev64" || arguments.is_empty() {
        return None;
    }
    let value = &arguments[0];
    let value_arc = Arc::new(value.clone());
    let mut host = SemanticDefinitions::deref(&value_arc, definitions);
    if let Some(inserted) = try_float_pair_insert(&host, locals, definitions, state, None)
        && matches!(&inserted.kind, SemanticExpressionKind::NewObject { object_type, arguments: args, .. } if object_type.name.as_ref() == "Vector2" && args.len() == 2)
    {
        host = Arc::new(inserted);
    }
    if let SemanticExpressionKind::NewObject { arguments, .. } = &host.kind
        && matches!(&host.kind, SemanticExpressionKind::NewObject { object_type, .. } if object_type.name.as_ref() == "Vector2")
        && arguments.len() == 2
    {
        if let SemanticExpressionKind::NewObject {
            object_type,
            parameter_types,
            members,
            collection_items,
            ..
        } = &host.kind
        {
            return Some(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Arc::from(vec![arguments[1].clone(), arguments[0].clone()]),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: host.ty.clone(),
                evidence: host.evidence.clone(),
            });
        }
    }
    None
}

/// C# `IsFourLaneShuffleType`。
fn is_four_lane_shuffle_type(name: &str) -> bool {
    matches!(
        name,
        "Quaternion" | "Vector4" | "Color" | "float4" | "quaternion"
    )
}

/// C# `TryShuffleSources` 返回的 lane 映射（Rust 无闭包出参，改为 enum 驱动）。
enum ShuffleRead {
    /// ext 窗口：(left, right, shift)
    Ext(SemanticExpression, SemanticExpression, i32),
    /// permute：(mnemonic, left, right)
    Permute(String, SemanticExpression, SemanticExpression),
    /// rev64：value
    Rev64(SemanticExpression),
}

fn try_shuffle_sources(expression: &SemanticExpression) -> Option<ShuffleRead> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() == "arm64.ext"
        && let Some((left, right, shift)) = try_ext_operands(expression, None)
    {
        return Some(ShuffleRead::Ext(left, right, shift));
    }
    if matches!(
        name.as_ref(),
        "arm64.zip1" | "arm64.zip2" | "arm64.uzp1" | "arm64.uzp2" | "arm64.trn1" | "arm64.trn2"
    ) && arguments.len() >= 2
    {
        return Some(ShuffleRead::Permute(
            name.to_string(),
            arguments[0].clone(),
            arguments[1].clone(),
        ));
    }
    if name.as_ref() == "arm64.rev64" && !arguments.is_empty() {
        return Some(ShuffleRead::Rev64(arguments[0].clone()));
    }
    None
}

/// C# `ShuffleResultType`。
fn shuffle_result_type(
    intrinsic: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> Option<TypeKey> {
    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &intrinsic.kind else {
        return None;
    };
    let mut found: Option<TypeKey> = None;
    for argument in arguments.iter() {
        if SemanticConstants::try_int64(argument).is_some() {
            continue;
        }
        let Some(ty) = shuffle_type_of(argument, locals) else {
            continue;
        };
        match &found {
            None => found = Some(ty),
            Some(existing) if TypeKey::same_definition(existing, &ty) => {}
            Some(_) => return None,
        }
    }
    found
}

/// C# `ShuffleTypeOf`。
fn shuffle_type_of(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> Option<TypeKey> {
    if let SemanticExpressionKind::NewObject { object_type, .. } = &expression.kind
        && is_four_lane_shuffle_type(&object_type.name)
    {
        return Some(object_type.clone());
    }
    if let TypeConstraint::ManagedValue { ty: key, .. } = type_of(expression, locals)
        && is_four_lane_shuffle_type(&key.name)
    {
        return Some(key);
    }
    None
}

/// C# `TryMaterializeVectorShuffle`。
fn try_materialize_vector_shuffle(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: &DefinitionsMap,
    state: &LeftoverState,
) -> Option<SemanticExpression> {
    let read = try_shuffle_sources(expression)?;
    let ty = shuffle_result_type(expression, locals).unwrap_or_else(well_known_vector4);
    let mut lanes: Vec<SemanticExpression> = Vec::with_capacity(4);
    for index in 0..4 {
        let mapped = match &read {
            ShuffleRead::Ext(left, right, shift) => {
                let source = index + shift;
                if source > 7 {
                    return None;
                }
                if source < 4 {
                    (left.clone(), source)
                } else {
                    (right.clone(), source - 4)
                }
            }
            ShuffleRead::Permute(mnemonic, left, right) => {
                try_map_permute_lane(mnemonic, index, left, right)?
            }
            ShuffleRead::Rev64(value) => {
                let lane = match index {
                    0 => 1,
                    1 => 0,
                    2 => 3,
                    3 => 2,
                    _ => return None,
                };
                (value.clone(), lane)
            }
        };
        let lane = resolve_shuffle_lane(
            &mapped.0,
            mapped.1,
            locals,
            definitions,
            &expression.evidence,
            0,
            state,
        )?;
        if !is_float_lane(&lane, locals) {
            return None;
        }
        lanes.push(lane);
    }
    Some(new_homogeneous(&ty, &lanes, &expression.evidence))
}

/// C# `ResolveShuffleLane`。
fn resolve_shuffle_lane(
    expression: &SemanticExpression,
    lane: i32,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: &DefinitionsMap,
    evidence: &EvidenceSet,
    depth: i32,
    state: &LeftoverState,
) -> Option<SemanticExpression> {
    if depth > 6 || lane < 0 {
        return None;
    }
    let expression_arc = Arc::new(expression.clone());
    let host = SemanticDefinitions::deref(&expression_arc, definitions);
    if let SemanticExpressionKind::Unary { operator, operand } = &host.kind
        && matches!(operator.as_ref(), "cast" | "float_convert")
        && let SemanticExpressionKind::NewObject { object_type, .. } = &operand.kind
        && matches!(
            object_type.name.as_ref(),
            "Vector2" | "Vector3" | "Vector4" | "Quaternion" | "Color"
        )
    {
        let inner = (**operand).clone();
        return resolve_shuffle_lane(
            &inner,
            lane,
            locals,
            definitions,
            evidence,
            depth + 1,
            state,
        );
    }
    // `dup vd.4s, vn.s[i]` 抬成 lane_splat 之后，换位的每一条 lane 都是同一个分量。
    if lane <= 3
        && let Some(broadcast) = try_lane_splat(&host, locals, evidence, Some(definitions))
    {
        return Some(broadcast);
    }
    if lane <= 3
        && let Some(SemanticExpression {
            kind: SemanticExpressionKind::NewObject { arguments, .. },
            ..
        }) = try_float_pair_insert(&host, locals, definitions, state, None)
    {
        if arguments.len() == 2 {
            return match lane {
                0 => Some(arguments[0].clone()),
                1 => Some(arguments[1].clone()),
                _ => Some(SemanticExpression::constant(
                    ConstValue::F32(0.0),
                    TypeConstraint::Float {
                        width: 32,
                        evidence: evidence.clone(),
                    },
                    evidence.clone(),
                )),
            };
        }
    }
    if let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        ..
    } = &host.kind
        && (is_four_lane_shuffle_type(&object_type.name)
            || matches!(object_type.name.as_ref(), "Vector2" | "Vector3"))
    {
        if (lane as usize) < arguments.len() {
            return Some(arguments[lane as usize].clone());
        }
        return Some(SemanticExpression::constant(
            ConstValue::F32(0.0),
            TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence.clone(),
        ));
    }
    // 标量只占 lane 0。
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && state.untouched_zero_aggregates.contains(id)
    {
        return Some(SemanticExpression::constant(
            ConstValue::F32(0.0),
            TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence.clone(),
        ));
    }
    if lane == 0 && (is_scalar_float32(&host, locals) || is_scalar_float32(expression, locals)) {
        return Some((*host).clone());
    }
    if matches!(
        &host.kind,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "arm64.ext"
    ) && let Some((left, right, shift)) = try_ext_operands(&host, None)
    {
        let source = lane + shift;
        if source > 7 {
            return None;
        }
        let (next, next_lane) = if source < 4 {
            (left, source)
        } else {
            (right, source - 4)
        };
        return resolve_shuffle_lane(
            &next,
            next_lane,
            locals,
            definitions,
            evidence,
            depth + 1,
            state,
        );
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &host.kind
        && matches!(
            name.as_ref(),
            "arm64.zip1" | "arm64.zip2" | "arm64.uzp1" | "arm64.uzp2" | "arm64.trn1" | "arm64.trn2"
        )
        && arguments.len() >= 2
        && let Some((source, source_lane)) =
            try_map_permute_lane(name, lane, &arguments[0], &arguments[1])
    {
        return resolve_shuffle_lane(
            &source,
            source_lane,
            locals,
            definitions,
            evidence,
            depth + 1,
            state,
        );
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &host.kind
        && name.as_ref() == "arm64.rev64"
        && !arguments.is_empty()
        && (0..=3).contains(&lane)
    {
        let mapped = match lane {
            0 => 1,
            1 => 0,
            2 => 3,
            _ => 2,
        };
        let reversed = arguments[0].clone();
        return resolve_shuffle_lane(
            &reversed,
            mapped,
            locals,
            definitions,
            evidence,
            depth + 1,
            state,
        );
    }
    let typed = shuffle_type_of(expression, locals).or_else(|| shuffle_type_of(&host, locals));
    if let Some(key) = typed
        && let Some(name) = lane_name(&key.name, lane)
    {
        return Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: FieldKey::new(key, name),
                receiver: Some(Arc::new(expression.clone())),
                is_static: false,
            },
            ty: TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        });
    }
    None
}

/// C# `TryExtOperands`（返回 (left, right, shift)）。
fn try_ext_operands(
    seed: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> Option<(SemanticExpression, SemanticExpression, i32)> {
    let current_owned: SemanticExpression = match definitions {
        None => seed.clone(),
        Some(defs) => {
            let seed_arc = Arc::new(seed.clone());
            (*SemanticDefinitions::deref(&seed_arc, defs)).clone()
        }
    };
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current_owned.kind
    else {
        return None;
    };
    if name.as_ref() != "arm64.ext" || arguments.len() != 3 {
        return None;
    }
    let bytes = SemanticConstants::try_int64(&arguments[2])?;
    if !matches!(bytes, 4 | 8 | 12) {
        return None;
    }
    Some((
        arguments[0].clone(),
        arguments[1].clone(),
        (bytes / 4) as i32,
    ))
}

/// C# `ExtLane`。
fn ext_lane(
    left: &SemanticExpression,
    right: &SemanticExpression,
    shift: i32,
    index: i32,
    element: &TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    let source = index + shift;
    let (host, lane) = if source < 4 {
        (left.clone(), source)
    } else {
        (right.clone(), source - 4)
    };
    (*HfaValuePacking::compound_part(&host, lane, element, evidence)).clone()
}

/// C# `TryMapPermuteLane`。
fn try_map_permute_lane(
    mnemonic: &str,
    index: i32,
    left: &SemanticExpression,
    right: &SemanticExpression,
) -> Option<(SemanticExpression, i32)> {
    if !(0..=7).contains(&index) {
        return None;
    }
    match mnemonic {
        "arm64.zip1" => Some((
            if index % 2 == 0 {
                left.clone()
            } else {
                right.clone()
            },
            index / 2,
        )),
        "arm64.zip2" => Some((
            if index % 2 == 0 {
                left.clone()
            } else {
                right.clone()
            },
            index / 2 + 2,
        )),
        "arm64.uzp1" => Some((
            if index < 2 {
                left.clone()
            } else {
                right.clone()
            },
            (index % 2) * 2,
        )),
        "arm64.uzp2" => Some((
            if index < 2 {
                left.clone()
            } else {
                right.clone()
            },
            (index % 2) * 2 + 1,
        )),
        "arm64.trn1" => Some((
            if index % 2 == 0 {
                left.clone()
            } else {
                right.clone()
            },
            (index / 2) * 2,
        )),
        "arm64.trn2" => Some((
            if index % 2 == 0 {
                left.clone()
            } else {
                right.clone()
            },
            (index / 2) * 2 + 1,
        )),
        _ => None,
    }
}

/// C# `UntouchedZeroToFloat`。
fn untouched_zero_to_float(
    expression: &SemanticExpression,
    evidence: &EvidenceSet,
    state: &LeftoverState,
) -> SemanticExpression {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && state.untouched_zero_aggregates.contains(id)
    {
        return SemanticExpression::constant(
            ConstValue::F32(0.0),
            TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence.clone(),
        );
    }
    expression.clone()
}

/// C# `PeelConstructedLane0`。
fn peel_constructed_lane0(expression: &SemanticExpression) -> SemanticExpression {
    if let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        ..
    } = &expression.kind
        && matches!(
            object_type.name.as_ref(),
            "Quaternion" | "Vector4" | "Color"
        )
        && !arguments.is_empty()
    {
        return arguments[0].clone();
    }
    expression.clone()
}

/// C# `DistributeProjectedLane`。
fn distribute_projected_lane(
    expression: &SemanticExpression,
    definitions: &DefinitionsMap,
    locals: &HashMap<i32, TypeConstraint>,
) -> SemanticExpression {
    if matches!(&expression.kind, SemanticExpressionKind::Field { .. })
        && let Some(distributed) = try_project_vector_binary_lane(expression, definitions, locals)
    {
        return distributed;
    }
    expression.clone()
}

/// C# `ProjectScalarAggregateLane`。
fn project_scalar_aggregate_lane(
    expression: &SemanticExpression,
    evidence: &EvidenceSet,
    locals: &HashMap<i32, TypeConstraint>,
) -> Option<SemanticExpression> {
    let ty = if matches!(expression.ty, TypeConstraint::ManagedValue { .. }) {
        expression.ty.clone()
    } else {
        type_of(expression, locals)
    };
    let TypeConstraint::ManagedValue { ty: key, .. } = &ty else {
        return None;
    };
    let name = scalar_lane_name(&key.name)?;
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key: FieldKey::new(key.clone(), name),
            receiver: Some(Arc::new(expression.clone())),
            is_static: false,
        },
        ty: TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    })
}

/// C# `TryLaneSplat`。
fn try_lane_splat(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    evidence: &EvidenceSet,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let current_owned: SemanticExpression = match definitions {
        None => expression.clone(),
        Some(defs) => {
            let expr_arc = Arc::new(expression.clone());
            (*SemanticDefinitions::deref(&expr_arc, defs)).clone()
        }
    };
    let broadcast = if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current_owned.kind
        && name.as_ref() == "arm64.lane_splat"
        && arguments.len() == 1
    {
        arguments[0].clone()
    } else {
        return None;
    };
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &broadcast.kind
        && name.as_ref() == "load.compound_part"
        && arguments.len() == 2
        && let Some(part) = SemanticConstants::try_int64(&arguments[1])
        && (0..=3).contains(&part)
        && let Some(key) = shuffle_type_of(&arguments[0], locals)
        && let Some(name) = lane_name(&key.name, part as i32)
    {
        return Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: FieldKey::new(key, name),
                receiver: Some(Arc::new(arguments[0].clone())),
                is_static: false,
            },
            ty: TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        });
    }
    // 解不开的换位 / 抽取留在原处。
    if matches!(
        &broadcast.kind,
        SemanticExpressionKind::RuntimeIntrinsic { .. }
    ) {
        return None;
    }
    if is_float_lane(&broadcast, locals) {
        return Some(broadcast);
    }
    // `dup v.4s, vN.s[0]` 的源是一颗值类型：广播出去的是它的第 0 个分量。
    if matches!(broadcast.ty, TypeConstraint::ManagedValue { .. }) {
        return Some(
            (*HfaValuePacking::compound_part(
                &broadcast,
                0,
                &TypeConstraint::Float {
                    width: 32,
                    evidence: evidence.clone(),
                },
                evidence,
            ))
            .clone(),
        );
    }
    if is_float_lane_value(&broadcast, locals) {
        Some(narrow_float32(&broadcast, evidence, locals))
    } else {
        None
    }
}

/// C# `PeelDefinedLaneSplat`。
fn peel_defined_lane_splat(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: &DefinitionsMap,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    let expr_arc = Arc::new(expression.clone());
    let derefed = SemanticDefinitions::deref(&expr_arc, definitions);
    try_lane_splat(&derefed, locals, evidence, Some(definitions))
        .unwrap_or_else(|| expression.clone())
}

/// C# `TryPackedLane`。
fn try_packed_lane(
    intrinsic: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    expected: Option<&TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &intrinsic.kind
    else {
        return None;
    };
    if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
        return None;
    }
    let index = SemanticConstants::try_int64(&arguments[1])?;
    if !(0..=7).contains(&index) {
        return None;
    }
    if expected.is_some_and(|expected| is_homogeneous_constraint(expected, abi)) {
        return None;
    }
    let aggregate = &arguments[0];
    if let Some((host, displacement)) = try_displaced_slice(aggregate, definitions) {
        let slice_type = type_of(aggregate, locals);
        let host_type = type_of(&host, locals);
        return field_at_unboxed_offset(
            &slice_type,
            &host_type,
            &host,
            displacement,
            index,
            intrinsic,
            parts,
            lookup,
        );
    }
    let mut owner_type = type_of(aggregate, locals);
    if HfaValuePacking::type_key_of(&owner_type).is_none()
        && let Some(defs) = definitions
        && let Some(source) =
            homogeneous_source_type(aggregate, locals, abi, defs, &mut HashSet::new(), 0)
    {
        owner_type = source;
    }
    // 一次取了几条 lane 就不是第 i 个分量。
    if !is_homogeneous_lane_type(&owner_type, abi) {
        return None;
    }
    let owner = HfaValuePacking::type_key_of(&owner_type)?;
    // 第 i 条 lane 是位移 i×元素宽处的叶子。
    if let Some(lookup) = lookup
        && let Some(layout) = abi.map(|abi| abi.classify(&owner_type))
        && layout.is_homogeneous_floating_aggregate()
    {
        let element = if layout.homogeneous_element_kind
            == Some(khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Float64)
        {
            8
        } else {
            4
        };
        let leaf = leaf_at(
            aggregate,
            &owner,
            index * element as i64,
            element,
            lookup,
            &intrinsic.evidence,
        )?;
        let narrowed_ok = !(matches!(&intrinsic.ty, TypeConstraint::Float { width: lane_width, .. } if lane_width != &match &leaf.ty { TypeConstraint::Float { width, .. } => *width, _ => 0 })
            && matches!(&leaf.ty, TypeConstraint::Float { .. }));
        return if narrowed_ok { Some(leaf) } else { None };
    }
    let parts = parts?;
    let bound = parts.find_instance_field_by_layout_index(&owner, index as i32, Some(&owner))?;
    // C#: `intrinsic.Type is Float { Width: var partWidth } && bound.Type is Float { Width: var fieldWidth } && partWidth > fieldWidth`
    // — `matches!` cannot bind them into the trailing guard, so destructure.
    let part_width = match &intrinsic.ty {
        TypeConstraint::Float { width, .. } => Some(*width),
        _ => None,
    };
    let field_width = match &bound.ty {
        TypeConstraint::Float { width, .. } => Some(*width),
        _ => None,
    };
    if let (Some(part_width), Some(field_width)) = (part_width, field_width)
        && part_width > field_width
    {
        return None;
    }
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key: bound.key.clone(),
            receiver: Some(Arc::new(aggregate.clone())),
            is_static: false,
        },
        ty: bound.ty.clone(),
        evidence: intrinsic.evidence.clone(),
    })
}

/// C# `LeafAt`。
fn leaf_at(
    host: &SemanticExpression,
    owner: &TypeKey,
    offset: i64,
    width: i32,
    lookup: &dyn IInstanceFieldLookup,
    evidence: &EvidenceSet,
) -> Option<SemanticExpression> {
    let mut current = host.clone();
    let mut ty = owner.clone();
    let mut relative = offset;
    for _depth in 0..8 {
        if relative < 0 {
            return None;
        }
        let mut covering = lookup.find_instance_field(&ty, relative, Some(&ty));
        let mut start = relative;
        if covering.is_none() {
            let size = lookup.unboxed_instance_size(&ty, Some(&ty))?;
            if relative + width as i64 > size as i64 {
                return None;
            }
            let mut probe = relative - 1;
            while probe >= 0 {
                if let Some(found) = lookup.find_instance_field(&ty, probe, Some(&ty)) {
                    covering = Some(found);
                    start = probe;
                    break;
                }
                probe -= 1;
            }
        }
        let covering = covering?;
        let field = SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: covering.key.clone(),
                receiver: Some(Arc::new(current.clone())),
                is_static: false,
            },
            ty: covering.ty.clone(),
            evidence: evidence.clone(),
        };
        relative -= start;
        if relative == 0
            && lane_matches_field(
                &TypeConstraint::Float {
                    width: width * 8,
                    evidence: evidence.clone(),
                },
                &covering.ty,
                lookup,
            )
        {
            return Some(field);
        }
        let TypeConstraint::ManagedValue { ty: nested, .. } = &covering.ty else {
            return None;
        };
        current = field;
        ty = nested.clone();
    }
    None
}

/// C# `LaneBytes`。
fn lane_bytes_of(ty: &TypeConstraint) -> Option<i32> {
    match ty {
        TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
            Some(width / 8)
        }
        TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(width / 8),
        TypeConstraint::Enum { underlying, .. } => match &**underlying {
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                Some(width / 8)
            }
            _ => None,
        },
        _ => None,
    }
}

/// C# `LaneMatchesField`。
fn lane_matches_field(
    lane: &TypeConstraint,
    field: &TypeConstraint,
    lookup: &dyn IInstanceFieldLookup,
) -> bool {
    let Some(width) = lane_bytes_of(lane) else {
        return false;
    };
    if let Some(field_width) = lane_bytes_of(field) {
        return field_width == width;
    }
    matches!(field, TypeConstraint::ManagedValue { ty: key, .. } if lookup.unboxed_instance_size(key, Some(key)) == Some(width))
}

/// C# `TryDisplacedSlice`。
fn try_displaced_slice(
    aggregate: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> Option<(SemanticExpression, i64)> {
    let mut current = aggregate.clone();
    if let SemanticExpressionKind::Local { id, .. } = &current.kind
        && let Some(defs) = definitions
        && let Some(defined) = defs.get(id)
    {
        current = (**defined).clone();
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() != 2 {
        return None;
    }
    let displacement = SemanticConstants::try_int64(&arguments[1])?;
    if displacement == 0 {
        return None;
    }
    let mut host = arguments[0].clone();
    let mut displacement = displacement;
    // 基址是对象内部的地址时剥到对象本身、位移加上去。
    if definitions.is_some()
        && matches!(host.kind, SemanticExpressionKind::Local { .. })
        && let Some(defs) = definitions
    {
        let host_arc = Arc::new(host.clone());
        let interior = SemanticDefinitions::deref(&host_arc, defs);
        if let Some((owner, inside)) = UnknownStoreFolding::try_address(&interior)
            && inside != 0
            && matches!(owner.ty, TypeConstraint::ManagedReference { .. })
        {
            host = (*owner).clone();
            displacement += inside;
        }
    }
    Some((host, displacement))
}

/// C# `FieldAtUnboxedOffset`。
fn field_at_unboxed_offset(
    slice_type: &TypeConstraint,
    host_type: &TypeConstraint,
    host: &SemanticExpression,
    displacement: i64,
    index: i64,
    intrinsic: &SemanticExpression,
    parts: Option<&dyn IValueTypePartLookup>,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> Option<SemanticExpression> {
    let owner_type = if matches!(host_type, TypeConstraint::ManagedValue { .. })
        && HfaValuePacking::type_key_of(host_type).is_some()
    {
        host_type.clone()
    } else if HfaValuePacking::type_key_of(slice_type).is_some() {
        slice_type.clone()
    } else {
        host_type.clone()
    };
    let owner = HfaValuePacking::type_key_of(&owner_type)?;
    let lookup = lookup?;
    let width = lane_bytes_of(&intrinsic.ty)?;
    let _ = parts;
    if matches!(owner_type, TypeConstraint::ManagedValue { .. }) {
        let leaf = leaf_at(
            host,
            &owner,
            displacement + index * width as i64,
            width,
            lookup,
            &intrinsic.evidence,
        )?;
        return if lane_matches_field(&intrinsic.ty, &leaf.ty, lookup) {
            Some(leaf)
        } else {
            None
        };
    }
    let binding =
        lookup.find_instance_field(&owner, displacement + index * width as i64, Some(&owner))?;
    if lane_matches_field(&intrinsic.ty, &binding.ty, lookup) {
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: binding.key.clone(),
                receiver: Some(Arc::new(host.clone())),
                is_static: false,
            },
            ty: binding.ty.clone(),
            evidence: intrinsic.evidence.clone(),
        })
    } else {
        None
    }
}

/// C# `IsHomogeneousConstraint`（辅助）。
fn is_homogeneous_constraint(ty: &TypeConstraint, abi: Option<&dyn AbiLayoutClassifier>) -> bool {
    HfaValuePacking::homogeneous_count(ty, abi) > 1
}

/// C# `IsFloatConstraint`（辅助）。
fn is_float_constraint(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::Float { .. })
}

/// C# `TryPeelExtPart`。
fn try_peel_ext_part(
    intrinsic: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    expected: Option<&TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    // C# 的 parts 形参是 IValueTypePartLookup?，本函数内被赋给 TryPackedLane 续链的
    // IInstanceFieldLookup 面：经借用面取回同一对象。
    let lookup = instance_fields_of(parts);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &intrinsic.kind
    else {
        return None;
    };
    if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
        return None;
    }
    let index = SemanticConstants::try_int64(&arguments[1])?;
    if !(0..=7).contains(&index) {
        return None;
    }
    let aggregate = &arguments[0];
    let host_owned: SemanticExpression = match definitions {
        None => aggregate.clone(),
        Some(defs) => {
            let agg_arc = Arc::new(aggregate.clone());
            (*SemanticDefinitions::deref(&agg_arc, defs)).clone()
        }
    };
    let (left, right, shift) = try_ext_operands(&host_owned, None)?;
    let element = match expected {
        Some(expected) if matches!(expected, TypeConstraint::Float { .. }) => expected.clone(),
        _ => match &intrinsic.ty {
            TypeConstraint::Float { width, .. } if *width <= 32 => intrinsic.ty.clone(),
            _ => TypeConstraint::Float {
                width: 32,
                evidence: intrinsic.evidence.clone(),
            },
        },
    };
    let mapped = ext_lane(
        &left,
        &right,
        shift,
        index as i32,
        &element,
        &intrinsic.evidence,
    );
    if matches!(
        &mapped.kind,
        SemanticExpressionKind::RuntimeIntrinsic { .. }
    ) {
        Some(
            try_packed_lane(&mapped, abi, locals, None, parts, definitions, lookup)
                .unwrap_or(mapped),
        )
    } else {
        Some(mapped)
    }
}

/// C# `TryLaneOfScalar`。
fn try_lane_of_scalar(
    receiver: &SemanticExpression,
    field: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Field { key, .. } = &field.kind else {
        return None;
    };
    if !matches!(
        key.name.as_ref(),
        "x" | "y" | "z" | "w" | "r" | "g" | "b" | "a"
    ) {
        return None;
    }
    if let Some(splat) = try_float_immediate_splat(receiver) {
        return Some(splat);
    }
    if !matches!(key.name.as_ref(), "x" | "r") {
        return None;
    }
    if matches!(type_of(receiver, locals), TypeConstraint::Float { .. }) {
        return Some(receiver.clone());
    }
    if let SemanticExpressionKind::Binary { left, right, .. } = &receiver.kind
        && is_scalar_float32(left, locals)
        && is_scalar_float32(right, locals)
    {
        return Some(receiver.clone());
    }
    None
}

/// C# `TryFloatImmediateSplat`。
fn try_float_immediate_splat(receiver: &SemanticExpression) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Constant { value, .. } = &receiver.kind else {
        return None;
    };
    if let ConstValue::F32(_) = value {
        return Some(receiver.clone());
    }
    if let ConstValue::F64(v) = value
        && can_narrow_to_float(*v)
    {
        return Some(float32_constant(receiver, *v as f32));
    }
    let bits = SemanticConstants::try_int64_value(value)?;
    if bits < i32::MIN as i64 || bits > u32::MAX as i64 {
        return None;
    }
    let decoded = try_nice_float(bits as u32)?;
    Some(float32_constant(receiver, decoded))
}

/// C# `CanNarrowToFloat`。
fn can_narrow_to_float(value: f64) -> bool {
    value.is_finite() && (value as f32) as f64 == value
}

/// C# `Float32`（常量构造）。
fn float32_constant(original: &SemanticExpression, value: f32) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: ConstValue::F32(value),
            written_to_register: false,
        },
        ty: TypeConstraint::Float {
            width: 32,
            evidence: original.evidence.clone(),
        },
        evidence: original.evidence.clone(),
    }
}

/// C# `ConstantPoolFolding.TryNiceFloat`（本地镜像；Rust 侧 constant_pool_folding 无此出口）。
fn try_nice_float(bits: u32) -> Option<f32> {
    if bits == 0x7F80_0000 {
        return Some(f32::INFINITY);
    }
    if bits == 0xFF80_0000 {
        return Some(f32::NEG_INFINITY);
    }
    let exponent = (bits >> 23) & 0xFF;
    if exponent == 0 || exponent == 255 {
        return None;
    }
    let value = f32::from_bits(bits);
    if !value.is_finite() {
        return None;
    }
    if is_well_known_float(value) {
        return Some(value);
    }
    let magnitude = value.abs();
    if magnitude < 1e-8f32 || magnitude > 1e7f32 {
        return None;
    }
    // C# 用 `value.ToString("R")` 的最短往返写法数有效数字；Rust 的 {} 浮点 Display
    // 给的是最短往返（Ryu），与 "R" 同源，门限一致。
    if significant_digits(&format!("{value}")) <= 6 {
        return Some(value);
    }
    if is_well_known_float(value) || is_simple_ratio_f32(value) {
        Some(value)
    } else {
        None
    }
}

/// C# `SignificantDigits`。
fn significant_digits(text: &str) -> usize {
    let mantissa = text
        .split(['E', 'e'])
        .next()
        .unwrap_or("")
        .trim_start_matches(['-', '+'])
        .replace('.', "");
    mantissa.trim_matches('0').len()
}

fn bits_near(left: i64, right: i64, slack: i64) -> bool {
    let max = if right > i64::MAX - slack {
        i64::MAX
    } else {
        right + slack
    };
    let min = if right < i64::MIN + slack {
        i64::MIN
    } else {
        right - slack
    };
    left >= min && left <= max
}

fn is_well_known_float(value: f32) -> bool {
    let bits = value.to_bits() as i32 as i64;
    const KNOWN: &[f32] = &[
        std::f32::consts::PI,
        -std::f32::consts::PI,
        std::f32::consts::FRAC_PI_2,
        -std::f32::consts::FRAC_PI_2,
        std::f32::consts::PI * 1.5,
        -std::f32::consts::PI * 1.5,
        std::f32::consts::PI * 2.0,
        -std::f32::consts::PI * 2.0,
        std::f32::consts::PI / 180.0,
        180.0 / std::f32::consts::PI,
        0.41421356f32,
        std::f32::consts::SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2,
        0.5522848f32,
        f32::MAX,
        1e-5f32,
        1e-6f32,
        1e-7f32,
    ];
    KNOWN.iter().any(|known| {
        bits_near(bits, known.to_bits() as i32 as i64, 2)
            || bits_near(bits, (-known).to_bits() as i32 as i64, 2)
    })
}

fn is_simple_ratio_f32(value: f32) -> bool {
    let bits = value.to_bits() as i32 as i64;
    for_each_simple_ratio(|numerator, denominator| {
        bits_near(
            bits,
            ((numerator as f32) / (denominator as f32)).to_bits() as i32 as i64,
            1,
        ) || bits_near(
            bits,
            ((-numerator as f32) / (denominator as f32)).to_bits() as i32 as i64,
            1,
        )
    })
}

fn for_each_simple_ratio(mut visit: impl FnMut(i32, i32) -> bool) -> bool {
    for denominator in 2..=360 {
        for numerator in 1..=16 {
            if visit(numerator, denominator) {
                return true;
            }
        }
    }
    for denominator in [512, 1000, 1024] {
        for numerator in 1..=16 {
            if visit(numerator, denominator) {
                return true;
            }
        }
    }
    false
}

/// C# `TryProjectConstructorLane`。
fn try_project_constructor_lane(
    field: &SemanticExpression,
    definitions: &DefinitionsMap,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &field.kind
    else {
        return None;
    };
    let index = try_homogeneous_lane_index(&key.name)? as usize;
    let receiver_arc = receiver.clone();
    let host = SemanticDefinitions::deref(&receiver_arc, definitions);
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        ..
    } = &host.kind
    else {
        return None;
    };
    if arguments.len() != homogeneous_constructor_count(&object_type.name)
        || index >= arguments.len()
    {
        return None;
    }
    let lane = arguments[index].clone();
    if matches!(&receiver.kind, SemanticExpressionKind::Local { .. })
        && SemanticExpressionWalk::all(Some(&Arc::new(lane.clone())))
            .iter()
            .any(|expr| matches!(&expr.kind, SemanticExpressionKind::Call { .. }))
    {
        return None;
    }
    Some(lane)
}

/// C# `RewriteProjected`。
fn rewrite_projected(
    projected: SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: &DefinitionsMap,
    state: &LeftoverState,
    project_depth: i32,
) -> Arc<SemanticExpression> {
    SemanticExpressionRewrite::expression(
        Arc::new(projected),
        &|expression| {
            fold_leftover_expression(
                expression,
                abi,
                locals,
                parts,
                definitions,
                state,
                project_depth,
            )
        },
        false,
    )
}

/// C# `TryProjectVectorBinaryLane`。
fn try_project_vector_binary_lane(
    field: &SemanticExpression,
    definitions: &DefinitionsMap,
    locals: &HashMap<i32, TypeConstraint>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &field.kind
    else {
        return None;
    };
    let index = try_homogeneous_lane_index(&key.name)?;
    let receiver_arc = receiver.clone();
    let host = SemanticDefinitions::deref(&receiver_arc, definitions);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &host.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") {
        return None;
    }
    if is_scalar_float32(left, locals) && is_scalar_float32(right, locals) {
        return None;
    }
    let new_left = vector_lane(left, index, &field.evidence, locals)?;
    let new_right = vector_lane(right, index, &field.evidence, locals)?;
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: operator.clone(),
            left: Arc::new(new_left),
            right: Arc::new(new_right),
        },
        ty: TypeConstraint::Float {
            width: 32,
            evidence: field.evidence.clone(),
        },
        evidence: field.evidence.clone(),
    })
}

/// C# `VectorLane`。
fn vector_lane(
    expression: &SemanticExpression,
    index: i32,
    evidence: &EvidenceSet,
    locals: &HashMap<i32, TypeConstraint>,
) -> Option<SemanticExpression> {
    if is_scalar_float32(expression, locals) {
        return Some(expression.clone());
    }
    if let TypeConstraint::ManagedValue { ty: key, .. } = type_of(expression, locals)
        && let Some(name) = lane_name(&key.name, index)
    {
        return Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: FieldKey::new(key, name),
                receiver: Some(Arc::new(expression.clone())),
                is_static: false,
            },
            ty: TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        });
    }
    if matches!(&type_of(expression, locals), TypeConstraint::Float { width, .. } if *width >= 128)
    {
        return Some(
            (*HfaValuePacking::compound_part(
                expression,
                index,
                &TypeConstraint::Float {
                    width: 32,
                    evidence: evidence.clone(),
                },
                evidence,
            ))
            .clone(),
        );
    }
    None
}

fn field_key_of(expression: &SemanticExpression) -> Option<&FieldKey> {
    if let SemanticExpressionKind::Field { key, .. } = &expression.kind {
        Some(key)
    } else {
        None
    }
}

/// C# `TryRealignComponentBinary`。
fn try_realign_component_binary(
    receiver: &SemanticExpression,
    field: &SemanticExpression,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &receiver.kind
    else {
        return None;
    };
    if !matches!(
        operator.as_ref(),
        "+" | "+f" | "-" | "-f" | "*" | "*f" | "/" | "/f"
    ) {
        return None;
    }
    let (left_field, right_field) = (try_component_field(left)?, try_component_field(right)?);
    let SemanticExpressionKind::Field { key: field_key, .. } = &field.kind else {
        return None;
    };
    let left_key = field_key_of(&left_field)?;
    let right_key = field_key_of(&right_field)?;
    if !same_lane_family(&left_key.name, &field_key.name)
        || !same_lane_family(&right_key.name, &field_key.name)
        || left_key.name != right_key.name
        || !TypeKey::same_definition(&left_key.declaring_type, &field_key.declaring_type)
        || !TypeKey::same_definition(&right_key.declaring_type, &field_key.declaring_type)
    {
        return None;
    }
    if left_key.name == field_key.name {
        return Some(receiver.clone());
    }
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: operator.clone(),
            left: Arc::new(retarget_lane(&left_field, field)),
            right: Arc::new(retarget_lane(&right_field, field)),
        },
        ty: field.ty.clone(),
        evidence: receiver.evidence.clone(),
    })
}

/// C# `RetargetLane`。
fn retarget_lane(
    source: &SemanticExpression,
    requested: &SemanticExpression,
) -> SemanticExpression {
    let SemanticExpressionKind::Field {
        key: requested_key, ..
    } = &requested.kind
    else {
        return source.clone();
    };
    if let SemanticExpressionKind::Field {
        key,
        receiver,
        is_static,
    } = &source.kind
    {
        return SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: FieldKey {
                    declaring_type: key.declaring_type.clone(),
                    name: requested_key.name.clone(),
                    token: requested_key.token,
                },
                receiver: receiver.clone(),
                is_static: *is_static,
            },
            ty: requested.ty.clone(),
            evidence: source.evidence.clone(),
        };
    }
    source.clone()
}

/// C# `TryComponentField`。
fn try_component_field(expression: &SemanticExpression) -> Option<SemanticExpression> {
    if let SemanticExpressionKind::Field { key, .. } = &expression.kind
        && matches!(
            key.name.as_ref(),
            "x" | "y" | "z" | "w" | "r" | "g" | "b" | "a"
        )
    {
        return Some(expression.clone());
    }
    None
}

/// C# `SameLaneFamily`。
fn same_lane_family(left: &str, right: &str) -> bool {
    let xyzw = matches!(left, "x" | "y" | "z" | "w") && matches!(right, "x" | "y" | "z" | "w");
    let rgba = matches!(left, "r" | "g" | "b" | "a") && matches!(right, "r" | "g" | "b" | "a");
    xyzw || rgba
}

/// C# `TryShareMissingLaneFactor`。
fn try_share_missing_lane_factor(created: &SemanticExpression) -> Option<SemanticExpression> {
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        parameter_types,
        members,
        collection_items,
        ..
    } = &created.kind
    else {
        return None;
    };
    if !(3..=4).contains(&arguments.len()) {
        return None;
    }
    let mut factor: Option<SemanticExpression> = None;
    let mut mul: Option<String> = None;
    let mut inner_op: Option<String> = None;
    let mut left_receiver: Option<Arc<SemanticExpression>> = None;
    let mut right_receiver: Option<Arc<SemanticExpression>> = None;
    let mut factored = 0usize;
    let mut bare: i32 = -1;
    for (index, argument) in arguments.iter().enumerate() {
        if let Some((inner, lane_factor, lane_mul)) = try_factored_lane(argument) {
            let Some((add, left_field, right_field)) = try_component_add(&inner) else {
                return None;
            };
            let left_receiver_of = field_receiver(&left_field);
            let right_receiver_of = field_receiver(&right_field);
            if factor.is_none() {
                factor = Some(lane_factor);
                mul = Some(lane_mul);
                inner_op = Some(add.to_string());
                left_receiver = left_receiver_of;
                right_receiver = right_receiver_of;
            } else if mul.as_deref() != Some(lane_mul.as_str())
                || inner_op.as_deref() != Some(add)
                || !same_factor(factor.as_ref().expect("just set"), &lane_factor)
                || !same_receiver(left_receiver.as_deref(), left_receiver_of.as_deref())
                || !same_receiver(right_receiver.as_deref(), right_receiver_of.as_deref())
            {
                return None;
            }
            factored += 1;
            continue;
        }
        if let Some((bare_op, bare_left, bare_right)) = try_component_add(argument) {
            if bare >= 0 {
                return None;
            }
            let bare_left_receiver = field_receiver(&bare_left);
            let bare_right_receiver = field_receiver(&bare_right);
            match &inner_op {
                None => {
                    inner_op = Some(bare_op.to_string());
                    if left_receiver.is_some()
                        && !same_receiver(left_receiver.as_deref(), bare_left_receiver.as_deref())
                    {
                        return None;
                    }
                    if right_receiver.is_some()
                        && !same_receiver(right_receiver.as_deref(), bare_right_receiver.as_deref())
                    {
                        return None;
                    }
                    left_receiver = bare_left_receiver;
                    right_receiver = bare_right_receiver;
                }
                Some(existing) if existing.as_str() == bare_op => {
                    if left_receiver.is_some()
                        && !same_receiver(left_receiver.as_deref(), bare_left_receiver.as_deref())
                    {
                        return None;
                    }
                    if right_receiver.is_some()
                        && !same_receiver(right_receiver.as_deref(), bare_right_receiver.as_deref())
                    {
                        return None;
                    }
                }
                Some(_) => return None,
            }
            bare = index as i32;
            continue;
        }
        return None;
    }
    if factored < 2 || bare < 0 || factor.is_none() || mul.is_none() {
        return None;
    }
    let bare_binary = &arguments[bare as usize];
    let scaled = SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(mul.expect("checked above")),
            left: Arc::new(bare_binary.clone()),
            right: Arc::new(factor.expect("checked above")),
        },
        ty: bare_binary.ty.clone(),
        evidence: bare_binary.evidence.clone(),
    };
    let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
    new_arguments[bare as usize] = scaled;
    Some(SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: object_type.clone(),
            arguments: Arc::from(new_arguments),
            parameter_types: parameter_types.clone(),
            members: members.clone(),
            collection_items: collection_items.clone(),
        },
        ty: created.ty.clone(),
        evidence: created.evidence.clone(),
    })
}

fn field_receiver(field: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    if let SemanticExpressionKind::Field { receiver, .. } = &field.kind {
        receiver.clone()
    } else {
        None
    }
}

/// C# `TryFactoredLane`。
fn try_factored_lane(
    argument: &SemanticExpression,
) -> Option<(SemanticExpression, SemanticExpression, String)> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &argument.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "*" | "*f" | "/" | "/f") {
        return None;
    }
    if matches!(right.kind, SemanticExpressionKind::Constant { .. })
        && matches!(left.kind, SemanticExpressionKind::Binary { .. })
    {
        return Some(((**left).clone(), (**right).clone(), operator.to_string()));
    }
    if matches!(operator.as_ref(), "*" | "*f")
        && matches!(left.kind, SemanticExpressionKind::Constant { .. })
        && matches!(right.kind, SemanticExpressionKind::Binary { .. })
    {
        return Some(((**right).clone(), (**left).clone(), operator.to_string()));
    }
    None
}

/// C# `TryComponentAdd`。
fn try_component_add(
    expression: &SemanticExpression,
) -> Option<(&'static str, SemanticExpression, SemanticExpression)> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "+" | "+f" | "-" | "-f") {
        return None;
    }
    let left_field = try_component_field(left)?;
    let right_field = try_component_field(right)?;
    let SemanticExpressionKind::Field { key: lk, .. } = &left_field.kind else {
        return None;
    };
    let SemanticExpressionKind::Field { key: rk, .. } = &right_field.kind else {
        return None;
    };
    if lk.name != rk.name || !same_lane_family(&lk.name, &rk.name) {
        return None;
    }
    let normalized: &'static str = match operator.as_ref() {
        "+" | "+f" => "+f",
        "-" | "-f" => "-f",
        _ => return None,
    };
    Some((normalized, left_field, right_field))
}

/// C# `SameFactor`。
fn same_factor(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    if let SemanticExpressionKind::Constant { value: lv, .. } = &left.kind
        && let SemanticExpressionKind::Constant { value: rv, .. } = &right.kind
    {
        return *lv == *rv;
    }
    same_receiver(Some(left), Some(right))
}

/// C# `SameReceiver`。
fn same_receiver(left: Option<&SemanticExpression>, right: Option<&SemanticExpression>) -> bool {
    match (left, right) {
        (None, None) => true,
        (
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Local { id: a, .. },
                ..
            }),
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Local { id: b, .. },
                ..
            }),
        ) => a == b,
        (
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Parameter { index: a, .. },
                ..
            }),
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Parameter { index: b, .. },
                ..
            }),
        ) => a == b,
        (
            Some(SemanticExpression {
                kind:
                    SemanticExpressionKind::Field {
                        key: ka,
                        receiver: ra,
                        ..
                    },
                ..
            }),
            Some(SemanticExpression {
                kind:
                    SemanticExpressionKind::Field {
                        key: kb,
                        receiver: rb,
                        ..
                    },
                ..
            }),
        ) => {
            ka.name == kb.name
                && TypeKey::same_definition(&ka.declaring_type, &kb.declaring_type)
                && same_receiver(ra.as_deref(), rb.as_deref())
        }
        _ => false,
    }
}

/// C# `SameSource`（本文件既有 `HfaValuePacking::same_source` 私有实现同名，薄封装转发）。
fn same_source_expr(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    HfaValuePacking::same_source(left, right)
}

/// C# `TrySplitRepeatedRegisterLanes`。
fn try_split_repeated_register_lanes(
    created: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: &DefinitionsMap,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        ..
    } = &created.kind
    else {
        return None;
    };
    if arguments.len() < 3
        || !matches!(
            object_type.name.as_ref(),
            "Quaternion" | "Vector3" | "Vector4" | "Color"
        )
    {
        return None;
    }
    let first = &arguments[0];
    if is_scalar_float32(first, locals) {
        return None;
    }
    let mut repeated = 0usize;
    for argument in arguments.iter().skip(1) {
        if same_register(argument, first) {
            repeated += 1;
        }
    }
    if repeated < 1 {
        return None;
    }
    let mut host = first.clone();
    if HfaValuePacking::type_key_of(&type_of(first, locals)).is_none()
        && matches!(created.ty, TypeConstraint::ManagedValue { .. })
    {
        host = SemanticExpression {
            kind: first.kind.clone(),
            ty: created.ty.clone(),
            evidence: first.evidence.clone(),
        };
    }
    let element = TypeConstraint::Float {
        width: 32,
        evidence: created.evidence.clone(),
    };
    let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
    for index in 0..arguments.len() {
        if index != 0 && !same_register(&arguments[index], first) {
            continue;
        }
        let lane = (*HfaValuePacking::compound_part(
            &host,
            index as i32,
            &element,
            &created.evidence,
        ))
        .clone();
        new_arguments[index] =
            if matches!(&lane.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }) {
                try_packed_lane(
                    &lane,
                    abi,
                    locals,
                    None,
                    parts,
                    Some(definitions),
                    instance_fields_of(parts),
                )
                .unwrap_or(lane)
            } else {
                lane
            };
    }
    if let Some(whole) = try_host_of_all_lanes(&new_arguments) {
        if HfaValuePacking::type_key_of(&whole.ty).is_some() {
            return Some(whole);
        }
        return Some(SemanticExpression {
            kind: whole.kind.clone(),
            ty: created.ty.clone(),
            evidence: whole.evidence.clone(),
        });
    }
    if let SemanticExpressionKind::NewObject {
        parameter_types,
        members,
        collection_items,
        ..
    } = &created.kind
    {
        return Some(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: object_type.clone(),
                arguments: Arc::from(new_arguments),
                parameter_types: parameter_types.clone(),
                members: members.clone(),
                collection_items: collection_items.clone(),
            },
            ty: created.ty.clone(),
            evidence: created.evidence.clone(),
        });
    }
    None
}

/// C# `TryHostOfAllLanes`。
fn try_host_of_all_lanes(arguments: &[SemanticExpression]) -> Option<SemanticExpression> {
    let mut found: Option<SemanticExpression> = None;
    for (index, argument) in arguments.iter().enumerate() {
        let lane_host = try_lane_host_of(argument, index as i32)?;
        match &found {
            None => found = Some(lane_host),
            Some(existing) if same_register(existing, &lane_host) => {}
            Some(_) => return None,
        }
    }
    found
}

/// C# `TryLaneHost`（argument/index 版）。
fn try_lane_host_of(argument: &SemanticExpression, index: i32) -> Option<SemanticExpression> {
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &argument.kind
        && is_lane_name(&key.name, index)
    {
        return Some((**receiver).clone());
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &argument.kind
        && name.as_ref() == "load.compound_part"
        && arguments.len() == 2
        && SemanticConstants::try_int64(&arguments[1]) == Some(index as i64)
    {
        return Some(arguments[0].clone());
    }
    None
}

/// C# `SameRegister`。
fn same_register(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    if left == right {
        return true;
    }
    matches!(
        (&left.kind, &right.kind),
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. }
        ) if a == b
    )
}

/// C# `ScalarizeVectorOperand`。
fn scalarize_vector_operand(
    operand: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: &DefinitionsMap,
) -> SemanticExpression {
    let Some((left, right, shift)) = try_ext_operands(operand, Some(definitions)) else {
        return operand.clone();
    };
    let element = TypeConstraint::Float {
        width: 32,
        evidence: operand.evidence.clone(),
    };
    let lane = ext_lane(&left, &right, shift, 0, &element, &operand.evidence);
    if matches!(&lane.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }) {
        try_packed_lane(
            &lane,
            abi,
            locals,
            None,
            parts,
            Some(definitions),
            instance_fields_of(parts),
        )
        .unwrap_or(lane)
    } else {
        lane
    }
}

/// C# `TryPeelScalarSplatPart`。
fn try_peel_scalar_splat_part(
    intrinsic: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &intrinsic.kind
    else {
        return None;
    };
    if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
        return None;
    }
    let mut aggregate = arguments[0].clone();
    let lane_expr = arguments[1].clone();
    // 基址站在局部上时要看穿定义。
    if let Some(defs) = definitions {
        let agg_arc = Arc::new(aggregate.clone());
        let origin = SemanticDefinitions::deref(&agg_arc, defs);
        if !Arc::ptr_eq(&origin, &agg_arc) && is_float_value(&origin, None) {
            aggregate = (*origin).clone();
        }
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name: nested_name,
        arguments: nested_args,
        ..
    } = &aggregate.kind
        && nested_name.as_ref() == "load.compound_part"
        && nested_args.len() == 2
    {
        let nested_expr = SemanticExpression {
            kind: aggregate.kind.clone(),
            ty: aggregate.ty.clone(),
            evidence: aggregate.evidence.clone(),
        };
        if let Some(inner) = try_peel_scalar_splat_part(&nested_expr, locals, abi, definitions)
            && is_float_value(&inner, None)
        {
            return Some(inner);
        }
    }
    if let Some(widened) = try_first_lane_widened_splat(&aggregate, &lane_expr) {
        return Some(widened);
    }
    if let SemanticExpressionKind::Constant { value, .. } = &aggregate.kind {
        // 整数 / bool 字段的 lane 不是浮点 lane：常量按位切，交给整数切片，不按数值转成 float。
        let integer_lane = matches!(
            intrinsic.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) || (*access_width > 0 && *access_width < 4);
        if integer_lane {
            return None;
        }
        // 8 字节的 double 立即数按 4 字节 lane 读：lane k 是它的第 k 段位（小端），不是广播。
        if let ConstValue::F64(wide) = value
            && matches!(&aggregate.ty, TypeConstraint::Float { width: 64, .. })
            && (*access_width == 4
                || matches!(&intrinsic.ty, TypeConstraint::Float { width: 32, .. }))
            && let Some(lane_index) = SemanticConstants::try_int64(&lane_expr)
            && (lane_index == 0 || lane_index == 1)
        {
            let bits = wide.to_bits();
            return Some(SemanticExpression::constant(
                ConstValue::F32(f32::from_bits((bits >> (32 * lane_index as u32)) as u32)),
                TypeConstraint::Float {
                    width: 32,
                    evidence: intrinsic.evidence.clone(),
                },
                intrinsic.evidence.clone(),
            ));
        }
        if matches!(value, ConstValue::F32(_) | ConstValue::F64(_)) {
            return Some(aggregate.clone());
        }
        let narrowed = narrow_exact_float_constant(&aggregate);
        return if matches!(
            &narrowed.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(_) | ConstValue::F64(_),
                ..
            }
        ) {
            Some(narrowed)
        } else {
            None
        };
    }
    // `float_convert(x)` / `cast` 不会把标量变成打包值：lane 0 读到的就是这个标量本身。
    if let SemanticExpressionKind::Unary {
        operator,
        operand: _,
    } = &aggregate.kind
        && matches!(operator.as_ref(), "float_convert" | "cast")
        && SemanticConstants::try_int64(&lane_expr) == Some(0)
        && is_float_value(&aggregate, Some(locals))
        && HfaValuePacking::homogeneous_count(&type_of(&aggregate, locals), abi) <= 1
    {
        return Some(aggregate.clone());
    }
    if matches!(
        aggregate.kind,
        SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::Binary { .. }
            | SemanticExpressionKind::Call { .. }
    ) {
        let aggregate_is_value = matches!(aggregate.ty, TypeConstraint::ManagedValue { .. });
        let operand_is_value = match &aggregate.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                matches!(left.ty, TypeConstraint::ManagedValue { .. })
                    || matches!(right.ty, TypeConstraint::ManagedValue { .. })
            }
            _ => false,
        };
        if aggregate_is_value || operand_is_value {
            return None;
        }
        // 标量只占第 0 条 lane；比 lane 宽的值的 lane k 是第 k 段位。
        if (is_float_value(&aggregate, Some(locals))
            || matches!(
                &aggregate.kind,
                SemanticExpressionKind::Call { .. } | SemanticExpressionKind::Binary { .. }
            ))
            && SemanticConstants::try_int64(&lane_expr) == Some(0)
            && !wider_than_lane(&aggregate, intrinsic)
        {
            return if HfaValuePacking::homogeneous_count(&type_of(&aggregate, locals), abi) <= 1 {
                Some(aggregate.clone())
            } else {
                None
            };
        }
    }
    None
}

/// C# `WiderThanLane`（`ProposalVerifier.WidthOf` 的 Rust 本地镜像：按类型位宽估值）。
fn wider_than_lane(value: &SemanticExpression, lane: &SemanticExpression) -> bool {
    let value_width = type_bit_width(&value.ty);
    let lane_width = if let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } =
        &lane.kind
        && *access_width > 0
    {
        *access_width * 8
    } else {
        type_bit_width(&lane.ty)
    };
    value_width > 0 && lane_width > 0 && value_width > lane_width
}

fn type_bit_width(ty: &TypeConstraint) -> i32 {
    match ty {
        TypeConstraint::Integer { width, .. } => *width,
        TypeConstraint::Float { width, .. } => *width,
        TypeConstraint::Enum { underlying, .. } => type_bit_width(underlying),
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 64,
        _ => 0,
    }
}

/// C# `TryFirstLaneWidenedSplat`。
fn try_first_lane_widened_splat(
    aggregate: &SemanticExpression,
    lane: &SemanticExpression,
) -> Option<SemanticExpression> {
    if let SemanticExpressionKind::Unary { operator, operand } = &aggregate.kind
        && matches!(operator.as_ref(), "float_convert" | "cast")
    {
        return try_first_lane_widened_splat(operand, lane).or_else(|| {
            if is_scalar_widen_lane(operand) {
                Some((**operand).clone())
            } else {
                None
            }
        });
    }
    if let SemanticExpressionKind::NewObject { arguments, .. } = &aggregate.kind
        && arguments.len() >= 2
        && arguments
            .iter()
            .skip(1)
            .all(|arg| HfaValuePacking::is_placeholder_component(arg))
        && is_scalar_widen_lane(&arguments[0])
    {
        return Some(arguments[0].clone());
    }
    if let SemanticExpressionKind::Field {
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &aggregate.kind
        && let SemanticExpressionKind::NewObject { arguments, .. } = &receiver.kind
        && arguments.len() >= 2
        && arguments
            .iter()
            .skip(1)
            .all(|arg| HfaValuePacking::is_placeholder_component(arg))
        && is_scalar_widen_lane(&arguments[0])
    {
        return Some(arguments[0].clone());
    }
    let _ = lane;
    None
}

/// C# `IsScalarWidenLane`。
fn is_scalar_widen_lane(value: &SemanticExpression) -> bool {
    !matches!(value.ty, TypeConstraint::ManagedValue { .. })
        && (is_float_value(value, None)
            || matches!(
                value.kind,
                SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Call { .. }
            )
            || matches!(
                &value.kind,
                SemanticExpressionKind::Local { .. }
                    if matches!(
                        value.ty,
                        TypeConstraint::Float { .. }
                            | TypeConstraint::Unknown { .. }
                            | TypeConstraint::Integer { .. }
                    )
            ))
}

/// C# `NarrowExactFloatConstant`。
fn narrow_exact_float_constant(expression: &SemanticExpression) -> SemanticExpression {
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return expression.clone();
    };
    if matches!(value, ConstValue::F32(_)) {
        return expression.clone();
    }
    if let ConstValue::F64(v) = value
        && can_narrow_to_float(*v)
    {
        return float32_constant(expression, *v as f32);
    }
    let Some(bits) = SemanticConstants::try_int64_value(value) else {
        return expression.clone();
    };
    // GPR 里搬的常常是 float32 位型（0.75f → 0x3F400000），或 double 位型。
    if (i32::MIN as i64..=u32::MAX as i64).contains(&bits)
        && let Some(from_bits) = try_nice_float(bits as u32)
    {
        return float32_constant(expression, from_bits);
    }
    let decoded = f64::from_bits(bits as u64);
    if decoded.is_finite()
        && can_narrow_to_float(decoded)
        && let Some(from_double_bits) = try_nice_float((decoded as f32).to_bits())
    {
        return float32_constant(expression, from_double_bits);
    }
    // long.MinValue 的绝对值在 long 里放不下（哨兵很常见）。
    if (-(1i64 << 24)..=(1i64 << 24)).contains(&bits) && bits != 0 {
        return float32_constant(expression, bits as f32);
    }
    expression.clone()
}

/// C# `NarrowHomogeneousArguments`。
fn narrow_homogeneous_arguments(arguments: &[SemanticExpression]) -> Arc<[SemanticExpression]> {
    if arguments.is_empty() {
        return Arc::from(Vec::<SemanticExpression>::new());
    }
    let mut builder: Vec<SemanticExpression> = arguments.to_vec();
    let mut changed = false;
    let narrowed: Vec<SemanticExpression> = builder
        .iter()
        .map(|argument| narrow_exact_float_constant(argument))
        .collect();
    for (index, next) in narrowed.into_iter().enumerate() {
        if next != builder[index] {
            changed = true;
        }
        builder[index] = next;
    }
    if changed {
        Arc::from(builder)
    } else {
        Arc::from(arguments.to_vec())
    }
}

/// C# `RetypeLocal`。
fn retype_local(
    local: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Local { id, .. } = &local.kind
        && let Some(ty) = locals.get(id)
        && !type_constraint_shape_same(ty, &local.ty)
    {
        return Arc::new(SemanticExpression {
            kind: local.kind.clone(),
            ty: ty.clone(),
            evidence: local.evidence.clone(),
        });
    }
    Arc::new(local.clone())
}

/// C# `CollectMultiLaneLocals`。
fn collect_multi_lane_locals(
    method: &SemanticMethod,
    parts: Option<&dyn IValueTypePartLookup>,
) -> HashSet<i32> {
    let mut multi_lane: HashSet<i32> = HashSet::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
            && *access_width >= 8
        {
            if let Some(first) = arguments.first()
                && let SemanticExpressionKind::Local { id, .. } = &first.kind
            {
                multi_lane.insert(*id);
            }
            if name.as_ref() == "store.compound"
                && arguments.len() >= 3
                && let SemanticExpressionKind::Local { id, .. } = &arguments[1].kind
            {
                multi_lane.insert(*id);
            }
        }
        for expression in SemanticExpressionWalk::all_statement(statement) {
            match &expression.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "load.compound_part"
                    && arguments.len() >= 2
                    && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
                    && SemanticConstants::try_int64(&arguments[1])
                        .is_some_and(|index| index >= 1) =>
                {
                    if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                        multi_lane.insert(*id);
                    }
                }
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } => {
                    if let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                        && let Some(first) = parts.and_then(|parts| {
                            parts.find_instance_field_by_layout_index(
                                &key.declaring_type,
                                0,
                                Some(&key.declaring_type),
                            )
                        })
                        && first.key.name != key.name
                    {
                        multi_lane.insert(*id);
                    }
                }
                _ => {}
            }
        }
    }
    // 原样拷进多 lane 局部的局部也装着那几条 lane（迭代到不动点）。
    let copies: Vec<(i32, i32)> = method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .filter_map(|statement| {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind
            {
                Some((*target_id, *source_id))
            } else {
                None
            }
        })
        .collect();
    loop {
        let mut changed = false;
        for (target, source) in &copies {
            if multi_lane.contains(target) && multi_lane.insert(*source) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    multi_lane
}

/// C# `IsScalarFloatTarget`。
fn is_scalar_float_target(
    target: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> bool {
    let ty = if matches!(target.ty, TypeConstraint::Float { .. }) {
        target.ty.clone()
    } else {
        type_of(target, locals)
    };
    matches!(ty, TypeConstraint::Float { width, .. } if width <= 64)
}

/// C# `AdaptScalarAggregateValue`。
fn adapt_scalar_aggregate_value(
    value: &SemanticExpression,
    evidence: &EvidenceSet,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: &DefinitionsMap,
) -> SemanticExpression {
    let mut current: SemanticExpression = value.clone();
    if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
        && matches!(operator.as_ref(), "cast" | "float_convert")
        && matches!(&current.ty, TypeConstraint::Float { width, .. } if *width <= 64)
    {
        current = (**operand).clone();
    }
    current = peel_defined_lane_splat(&current, locals, definitions, evidence);
    let projected =
        project_scalar_aggregate_lane(&current, evidence, locals).unwrap_or(current.clone());
    let projected = distribute_projected_lane(&projected, definitions, locals);
    if projected == current && std::ptr::eq(&projected, &current) {
        value.clone()
    } else if projected != current {
        projected
    } else {
        value.clone()
    }
}

/// C# `AdaptScalarAggregateUse`。
fn adapt_scalar_aggregate_use(
    statement: &SemanticStatement,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: &DefinitionsMap,
    multi_lane: &HashSet<i32>,
) -> SemanticStatement {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return statement.clone();
    };
    if !is_scalar_float_target(target, locals) {
        return statement.clone();
    }
    // 64 位的浮点局部也可能装着两条 float lane：读过它后面的 lane 就不是标量。
    if let SemanticExpressionKind::Local { id, .. } = &target.kind
        && multi_lane.contains(id)
    {
        return statement.clone();
    }
    let adapted = adapt_scalar_aggregate_value(value, &statement.evidence, locals, definitions);
    if adapted == **value {
        statement.clone()
    } else {
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: Arc::new(adapted),
            },
            evidence: statement.evidence.clone(),
        }
    }
}

/// C# `ExpandWideReadIntoAggregate`。
fn expand_wide_read_into_aggregate(
    statement: &SemanticStatement,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
) -> SemanticStatement {
    let parts = match parts {
        Some(parts) => parts,
        None => return statement.clone(),
    };
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return statement.clone();
    };
    let SemanticExpressionKind::Local { id: _target_id, .. } = &target.kind else {
        return statement.clone();
    };
    let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
    } = &value.kind
    else {
        return statement.clone();
    };
    if !matches!(&value.ty, TypeConstraint::Float { width: 32, .. }) {
        return statement.clone();
    }
    let Some((width, _offset)) = WideAccessEvidence::read(&value.evidence) else {
        return statement.clone();
    };
    let target_type_full = if matches!(target.ty, TypeConstraint::ManagedValue { .. }) {
        target.ty.clone()
    } else {
        type_of(target, locals)
    };
    let TypeConstraint::ManagedValue { ty: aggregate, .. } = &target_type_full else {
        return statement.clone();
    };
    let aggregate_ty = TypeConstraint::ManagedValue {
        ty: aggregate.clone(),
        evidence: target.evidence.clone(),
    };
    let count = HfaValuePacking::homogeneous_count(&aggregate_ty, abi);
    if !(count >= 2) || count * 4 != width {
        return statement.clone();
    }
    let owner = key.declaring_type.clone();
    let mut start: Option<usize> = None;
    for index in 0..64usize {
        let binding = parts.find_instance_field_by_layout_index(&owner, index as i32, Some(&owner));
        if let Some(binding) = binding
            && binding.key == *key
        {
            start = Some(index);
            break;
        }
    }
    let Some(at) = start else {
        return statement.clone();
    };
    let mut lanes: Vec<SemanticExpression> = Vec::with_capacity(count as usize);
    lanes.push(SemanticExpression::clone(value));
    for lane in 1..count as usize {
        let Some(next) =
            parts.find_instance_field_by_layout_index(&owner, (at + lane) as i32, Some(&owner))
        else {
            return statement.clone();
        };
        if !matches!(&next.ty, TypeConstraint::Float { width: 32, .. }) {
            return statement.clone();
        }
        lanes.push(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: next.key.clone(),
                receiver: Some(receiver.clone()),
                is_static: false,
            },
            ty: next.ty.clone(),
            evidence: value.evidence.clone(),
        });
    }
    SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: target.clone(),
            value: Arc::new(new_homogeneous(aggregate, &lanes, &statement.evidence)),
        },
        evidence: statement.evidence.clone(),
    }
}

/// C# `TryRecoverSpilledHomogeneous`。
fn try_recover_spilled_homogeneous(
    created: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    if HfaValuePacking::homogeneous_count(&created.ty, abi) <= 1 {
        return None;
    }
    let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind else {
        return None;
    };
    if arguments.is_empty() {
        return None;
    }
    let mut found: Option<SemanticExpression> = None;
    for argument in arguments.iter() {
        let Some(spill) = as_frame_homogeneous_spill(argument, &created.ty, definitions) else {
            continue;
        };
        if found.is_some() {
            return None;
        }
        found = Some(spill);
    }
    found
}

/// C# `AsFrameHomogeneousSpill`。
fn as_frame_homogeneous_spill(
    expression: &SemanticExpression,
    homogeneous: &TypeConstraint,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    if !is_frame_compound_load(expression, definitions) {
        return None;
    }
    let mut result = expression.clone();
    result.ty = homogeneous.clone();
    Some(result)
}

/// C# `CollectLocalValues`。
fn collect_local_values(method: &SemanticMethod) -> HashMap<i32, Vec<SemanticExpression>> {
    let mut values: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            values
                .entry(*id)
                .or_default()
                .push(SemanticExpression::clone(value));
        }
    }
    values
}

/// C# `CollectLostZeroLanes`。
fn collect_lost_zero_lanes(method: &SemanticMethod) -> HashSet<i32> {
    let definitions = SemanticDefinitions::collect(method);
    let mut addends: HashSet<i32> = HashSet::new();
    for expression in method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(|statement| SemanticExpressionWalk::all_statement(statement))
    {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            continue;
        };
        if !matches!(operator.as_ref(), "+" | "+f" | "-" | "-f") {
            continue;
        }
        if is_homogeneous_component_field(right)
            && let SemanticExpressionKind::Local { id, .. } = &left.kind
        {
            addends.insert(*id);
        }
        if is_homogeneous_component_field(left)
            && let SemanticExpressionKind::Local { id, .. } = &right.kind
        {
            addends.insert(*id);
        }
    }
    let mut zeros: HashSet<i32> = HashSet::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && addends.contains(id)
            && is_lost_homogeneous_seed(value, Some(&definitions))
        {
            zeros.insert(*id);
        }
    }
    zeros
}

/// C# `IsHomogeneousComponentField`。
fn is_homogeneous_component_field(expression: &SemanticExpression) -> bool {
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &expression.kind
    {
        matches!(
            key.name.as_ref(),
            "x" | "y" | "z" | "w" | "r" | "g" | "b" | "a"
        ) && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
    } else {
        false
    }
}

/// C# `IsLostHomogeneousSeed`。
fn is_lost_homogeneous_seed(
    expression: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> bool {
    let mut current = expression.clone();
    let mut visited: HashSet<i32> = HashSet::new();
    for _depth in 0..6 {
        current = match &current.kind {
            SemanticExpressionKind::Unary { operand, .. } => (**operand).clone(),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "abi.return_cast" | "castclass" | "isinst" | "unbox"
            ) && !arguments.is_empty() =>
            {
                arguments[0].clone()
            }
            _ => current.clone(),
        };
        if matches!(&current.kind, SemanticExpressionKind::Unknown { .. })
            || SemanticAbi::is_placeholder(&current)
            || matches!(
                &current.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized")
            )
        {
            return true;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(
                name.as_ref(),
                "load.unknown" | "load.compound" | "load.compound_part"
            )
            && !arguments.is_empty()
        {
            current = arguments[0].clone();
            continue;
        }
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            return false;
        };
        if !visited.insert(*id) {
            return false;
        }
        match definitions.and_then(|defs| defs.get(id)) {
            None => {
                return matches!(
                    current.ty,
                    TypeConstraint::Unknown { .. } | TypeConstraint::ManagedReference { .. }
                );
            }
            Some(defined) => current = (**defined).clone(),
        }
    }
    false
}

/// C# `FloatLaneType`。
fn float_lane_type(
    local: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    evidence: &EvidenceSet,
) -> TypeConstraint {
    if matches!(
        type_of(local, locals),
        TypeConstraint::Float { width: 64, .. }
    ) {
        TypeConstraint::Float {
            width: 64,
            evidence: evidence.clone(),
        }
    } else {
        TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        }
    }
}

/// C# `CollectPackedRegisters`。
fn collect_packed_registers(method: &SemanticMethod) -> HashSet<i32> {
    let assigns: Vec<(&SemanticExpression, &SemanticExpression)> = method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .filter_map(|statement| {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(target.kind, SemanticExpressionKind::Local { .. })
                && matches!(&target.ty, TypeConstraint::Float { width, .. } if *width >= 64)
            {
                Some((&**target, &**value))
            } else {
                None
            }
        })
        .collect();
    let mut packed: HashSet<i32> = HashSet::new();
    loop {
        let mut changed = false;
        for (target, value) in &assigns {
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if packed.contains(id) {
                continue;
            }
            let is_insert = matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part"
            );
            if is_insert || is_packed_operand(value, &packed) {
                packed.insert(*id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    packed
}

/// C# `IsPackedOperand`。
fn is_packed_operand(operand: &SemanticExpression, packed: &HashSet<i32>) -> bool {
    match &operand.kind {
        SemanticExpressionKind::Local { id, .. } => packed.contains(id),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } => {
            matches!(name.as_ref(), "load.unknown" | "load.compound")
                && matches!(*access_width, 8 | 16)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") => {
            is_packed_operand(left, packed) || is_packed_operand(right, packed)
        }
        _ => false,
    }
}

/// C# `CollectWideReadLocals`。
fn collect_wide_read_locals(method: &SemanticMethod) -> HashSet<i32> {
    method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .filter_map(|statement| {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && matches!(&value.kind, SemanticExpressionKind::Field { .. })
                && WideAccessEvidence::read(&value.evidence).is_some_and(|(width, _)| width >= 8)
            {
                Some(*id)
            } else {
                None
            }
        })
        .collect()
}

/// C# `CollectDoubledSplatLocals`。
fn collect_doubled_splat_locals(
    method: &SemanticMethod,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> HashSet<i32> {
    let mut result: HashSet<i32> = HashSet::new();
    if abi.is_none() {
        return result;
    }
    let mut splat64_locals: HashSet<i32> = HashSet::new();
    let mut copied_pairs: HashSet<(i32, i32)> = HashSet::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            continue;
        };
        if matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup")
        ) && matches!(&value.ty, TypeConstraint::Float { width: 64, .. })
        {
            splat64_locals.insert(*target_id);
        } else if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind
            && source_id != target_id
        {
            copied_pairs.insert((*target_id, *source_id));
        }
    }
    if splat64_locals.is_empty() || copied_pairs.is_empty() {
        return result;
    }
    for expression in method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(|statement| SemanticExpressionWalk::all_statement(statement))
    {
        let SemanticExpressionKind::NewObject { arguments, .. } = &expression.kind else {
            continue;
        };
        if arguments.len() != 4 {
            continue;
        }
        if HfaValuePacking::homogeneous_count(&expression.ty, abi) != 4 {
            continue;
        }
        let is_compound_part_of = |expr: &SemanticExpression, local: i32, expected: i64| -> bool {
            matches!(
                &expr.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, arguments: args, .. }
                    if name.as_ref() == "load.compound_part"
                        && args.len() >= 2
                        && matches!(&args[0].kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                        && SemanticConstants::try_int64(&args[1]) == Some(expected)
            )
        };
        if let (
            SemanticExpressionKind::Local { id: lo_id, .. },
            SemanticExpressionKind::Local { id: hi_id, .. },
        ) = (&arguments[0].kind, &arguments[2].kind)
            && splat64_locals.contains(hi_id)
            && copied_pairs.contains(&(*lo_id, *hi_id))
            && is_compound_part_of(&arguments[1], *lo_id, 1)
            && is_compound_part_of(&arguments[3], *hi_id, 1)
        {
            result.insert(*hi_id);
        }
    }
    result
}

/// C# `SinkConstructionsIntoLaneWrites`（方法级）。
fn sink_constructions_into_lane_writes(
    method: SemanticMethod,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> SemanticMethod {
    let Some(abi) = abi else {
        return method;
    };
    let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
    for block in &method.blocks {
        let sunk = sink_constructions_into_lane_writes_block(&block.statements, abi);
        if !Arc::ptr_eq(&sunk, &block.statements) {
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    sunk,
                    block.exception_successors.clone(),
                ),
            );
        }
    }
    if rewritten.is_empty() {
        method
    } else {
        let mut out = method.clone();
        for block in &mut out.blocks {
            if let Some(new_block) = rewritten.get(&block.id) {
                *block = new_block.clone();
            }
        }
        let index_map: IndexMap<i32, SemanticBlock> = rewritten.into_iter().collect();
        SemanticReachability::keep_reachable(&method, &index_map)
    }
}

/// C# `SinkConstructionsIntoLaneWrites`（块级，含 Mentions/IsEffect 本地函数）。
fn sink_constructions_into_lane_writes_block(
    statements: &Arc<[SemanticStatement]>,
    abi: &dyn AbiLayoutClassifier,
) -> Arc<[SemanticStatement]> {
    // 只有「局部 = 同构聚合 NewObject」才可能被下沉；没有就直接返回原 Arc。
    let has_candidate = statements.iter().any(|stmt| {
        let SemanticStatementKind::Assign { target, value } = &stmt.kind else {
            return false;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }
        let SemanticExpressionKind::NewObject { arguments, .. } = &value.kind else {
            return false;
        };
        let count = HfaValuePacking::homogeneous_count(&value.ty, Some(abi));
        count > 1 && count as usize == arguments.len()
    });
    if !has_candidate {
        return statements.clone();
    }
    let mentions = |expression: &SemanticExpression, id: i32| -> bool {
        expression_mentions_local(expression, id)
    };
    let is_effect = |expression: &SemanticExpression| -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
        ) || matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("call.")
        )
    };
    let mut current: Vec<SemanticStatement> = statements.to_vec();
    let mut any_moved = false;
    let mut index = 0usize;
    while index < current.len() {
        let (constructed_id, created_count, _created_args, created_ty) = {
            let stmt = &current[index];
            let SemanticStatementKind::Assign { target, value } = &stmt.kind else {
                index += 1;
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                index += 1;
                continue;
            };
            let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } = &value.kind
            else {
                index += 1;
                continue;
            };
            let count = HfaValuePacking::homogeneous_count(&value.ty, Some(abi));
            if count <= 1 || count as usize != arguments.len() {
                index += 1;
                continue;
            }
            let _ = object_type;
            (*id, count, arguments.clone(), value.ty.clone())
        };
        let _ = created_ty;
        let created = &current[index];
        let reads: HashSet<i32> = {
            let SemanticStatementKind::Assign { value, .. } = &created.kind else {
                unreachable!()
            };
            SemanticExpressionWalk::all(Some(value))
                .iter()
                .filter_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .collect()
        };
        let mut moved = false;
        for next in index + 1..current.len() {
            let stmt = &current[next];
            if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                && let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    ..
                } = &target.kind
                && let SemanticExpressionKind::Local {
                    id: receiver_id, ..
                } = &receiver.kind
                && *receiver_id == constructed_id
                && let Some(lane_index) = try_homogeneous_lane_index(&key.name)
                && lane_index < created_count
                && !mentions(value, constructed_id)
            {
                // 挪构造到这次 lane 写、把值填进那一路。
                let filled_value = {
                    let SemanticStatementKind::Assign {
                        target: c_target,
                        value: c_value,
                    } = &created.kind
                    else {
                        unreachable!()
                    };
                    let SemanticExpressionKind::NewObject {
                        object_type,
                        arguments,
                        parameter_types,
                        members,
                        collection_items,
                    } = &c_value.kind
                    else {
                        unreachable!()
                    };
                    let mut new_args: Vec<SemanticExpression> = arguments.to_vec();
                    new_args[lane_index as usize] = (**value).clone();
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: c_target.clone(),
                            value: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::NewObject {
                                    object_type: object_type.clone(),
                                    arguments: Arc::from(new_args),
                                    parameter_types: parameter_types.clone(),
                                    members: members.clone(),
                                    collection_items: collection_items.clone(),
                                },
                                ty: c_value.ty.clone(),
                                evidence: c_value.evidence.clone(),
                            }),
                        },
                        evidence: created.evidence.clone(),
                    }
                };
                current[next] = filled_value;
                current.remove(index);
                moved = true;
                break;
            }
            let SemanticStatementKind::Assign {
                target: other,
                value: other_value,
            } = &stmt.kind
            else {
                break;
            };
            let SemanticExpressionKind::Local { id: other_id, .. } = &other.kind else {
                break;
            };
            if *other_id == constructed_id
                || reads.contains(other_id)
                || mentions(other_value, constructed_id)
            {
                break;
            }
            if SemanticExpressionWalk::all(Some(other_value))
                .iter()
                .any(|node| is_effect(node))
            {
                break;
            }
        }
        if moved {
            any_moved = true;
            // C# `index--` 后继续：新构造落在 index 处（原 next-1），从这里再看。
            continue;
        }
        index += 1;
    }
    if !any_moved {
        return statements.clone();
    }
    Arc::from(current)
}

/// 不分配遍历结果的「表达式是否提到该局部」判定。
fn expression_mentions_local(expression: &SemanticExpression, id: i32) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { id: seen, .. } => *seen == id,
        SemanticExpressionKind::Field { receiver, .. } => receiver
            .as_ref()
            .is_some_and(|receiver| expression_mentions_local(receiver, id)),
        SemanticExpressionKind::Binary { left, right, .. } => {
            expression_mentions_local(left, id) || expression_mentions_local(right, id)
        }
        SemanticExpressionKind::Unary { operand, .. } => expression_mentions_local(operand, id),
        SemanticExpressionKind::Call {
            receiver,
            structure_return,
            hidden_method_info,
            arguments,
            ..
        } => {
            receiver
                .as_ref()
                .is_some_and(|receiver| expression_mentions_local(receiver, id))
                || structure_return
                    .as_ref()
                    .is_some_and(|slot| expression_mentions_local(slot, id))
                || hidden_method_info
                    .as_ref()
                    .is_some_and(|info| expression_mentions_local(info, id))
                || arguments
                    .iter()
                    .any(|argument| expression_mentions_local(argument, id))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            structure_return,
            float_registers,
            ..
        } => {
            arguments
                .iter()
                .any(|argument| expression_mentions_local(argument, id))
                || structure_return
                    .as_ref()
                    .is_some_and(|slot| expression_mentions_local(slot, id))
                || float_registers
                    .iter()
                    .any(|register| expression_mentions_local(register, id))
        }
        SemanticExpressionKind::NewObject { arguments, .. } => arguments
            .iter()
            .any(|argument| expression_mentions_local(argument, id)),
        SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } => {
            expression_mentions_local(length, id)
                || extra_lengths
                    .iter()
                    .any(|extra| expression_mentions_local(extra, id))
                || elements
                    .iter()
                    .any(|element| expression_mentions_local(element, id))
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } => {
            expression_mentions_local(array, id)
                || expression_mentions_local(index, id)
                || second
                    .as_ref()
                    .is_some_and(|second| expression_mentions_local(second, id))
                || extra_indices
                    .iter()
                    .any(|extra| expression_mentions_local(extra, id))
        }
        SemanticExpressionKind::StackAlloc { count, .. } => {
            expression_mentions_local(count, id)
        }
        SemanticExpressionKind::Dereference { pointer } => {
            expression_mentions_local(pointer, id)
        }
        SemanticExpressionKind::AddressOf { target } => expression_mentions_local(target, id),
        SemanticExpressionKind::Await { expression } => expression_mentions_local(expression, id),
        SemanticExpressionKind::Lambda { .. } => SemanticExpressionWalk::all(Some(&Arc::new(
            expression.clone(),
        )))
        .iter()
        .any(|item| {
            matches!(&item.kind, SemanticExpressionKind::Local { id: seen, .. } if *seen == id)
        }),
        _ => false,
    }
}

/// C# `HoldWholeBeforeLaneReads`。
fn hold_whole_before_lane_reads(
    method: SemanticMethod,
    abi: Option<&dyn AbiLayoutClassifier>,
    parts: Option<&dyn IValueTypePartLookup>,
) -> SemanticMethod {
    let Some(abi) = abi else {
        return method;
    };
    let mut defined: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && VirtualDispatchFolding::is_simd_register(target)
        {
            defined.entry(*id).or_default().push((**value).clone());
        }
    }
    let is_lane_read = |value: &SemanticExpression| -> bool {
        matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part"
        )
    };
    let is_packed_whole = |value: &SemanticExpression, abi: &dyn AbiLayoutClassifier| -> bool {
        (HfaValuePacking::homogeneous_count(&value.ty, Some(abi)) > 1 && !is_lane_read(value))
            || matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part"
            )
    };
    let mixed: HashSet<i32> = defined
        .iter()
        .filter(|(_, values)| {
            values.len() > 1
                && values.iter().any(|value| is_packed_whole(value, abi))
                && values.iter().any(|value| {
                    !is_packed_whole(value, abi)
                        && (matches!(value.ty, TypeConstraint::Float { .. }) || is_lane_read(value))
                })
        })
        .map(|(id, _)| *id)
        .collect();
    if mixed.is_empty() {
        return method;
    }
    let reads_later_lane = |expression: &SemanticExpression, id: i32| -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part" && arguments.len() >= 2 => {
                matches!(&arguments[0].kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
                    && SemanticConstants::try_int64(&arguments[1]).is_some_and(|index| index >= 1)
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } => {
                matches!(&receiver.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
                    && parts.is_some_and(|parts| {
                        parts
                            .find_instance_field_by_layout_index(
                                &key.declaring_type,
                                0,
                                Some(&key.declaring_type),
                            )
                            .is_some_and(|first| first.key.name != key.name)
                    })
            }
            _ => false,
        }
    };
    let mut next_id = method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(|statement| SemanticExpressionWalk::all_statement(statement))
        .filter_map(|expr| match &expr.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .max()
        .unwrap_or(-1)
        + 1;
    let predecessors = predecessors_of(&method);
    let mut bodies: HashMap<i32, Vec<SemanticStatement>> = method
        .blocks
        .iter()
        .map(|block| (block.id, block.statements.to_vec()))
        .collect();
    let mut touched: HashSet<i32> = HashSet::new();
    for block in &method.blocks {
        let mut index = 0usize;
        while index < bodies.get(&block.id).map(|body| body.len()).unwrap_or(0) {
            let (register_id, whole) = {
                let body = bodies.get(&block.id).expect("body exists");
                let stmt = &body[index];
                let SemanticStatementKind::Assign { target, value } = &stmt.kind else {
                    index += 1;
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    index += 1;
                    continue;
                };
                if !mixed.contains(id) || !is_packed_whole(value, abi) {
                    index += 1;
                    continue;
                }
                (*id, (**value).clone())
            };
            // 从这次赋值往下：同块余下的几句，再沿「唯一后继、且它只有这一个前驱」的直线链往下，
            // 到 L 再被赋值为止。
            let mut span: Vec<(i32, usize)> = Vec::new();
            let mut current_block = block.id;
            let mut position = index + 1;
            let mut redefined = false;
            for _hops in 0..16 {
                if redefined {
                    break;
                }
                let Some(body) = bodies.get(&current_block).cloned() else {
                    break;
                };
                while position < body.len() {
                    if let SemanticStatementKind::Assign { target, .. } = &body[position].kind
                        && let SemanticExpressionKind::Local { id: again, .. } = &target.kind
                        && *again == register_id
                    {
                        redefined = true;
                        break;
                    }
                    span.push((current_block, position));
                    position += 1;
                }
                if redefined || body.is_empty() {
                    break;
                }
                let SemanticStatementKind::Branch {
                    target_block: successor,
                } = &body[body.len() - 1].kind
                else {
                    break;
                };
                let successor = *successor;
                if !bodies.contains_key(&successor) {
                    break;
                }
                let preds = predecessors.get(&successor);
                let unique =
                    preds.is_some_and(|preds| preds.len() == 1 && preds[0] == current_block);
                if !unique {
                    break;
                }
                current_block = successor;
                position = 0;
            }
            let span_reads = span.iter().any(|(site_block, site_position)| {
                let Some(body) = bodies.get(site_block) else {
                    return false;
                };
                SemanticExpressionWalk::all_statement(&body[*site_position])
                    .iter()
                    .any(|expression| reads_later_lane(expression, register_id))
            });
            if !span_reads {
                index += 1;
                continue;
            }
            let held =
                SemanticExpression::local(next_id, None, whole.ty.clone(), whole.evidence.clone());
            next_id += 1;
            for (site_block, site_position) in &span {
                let current_stmt = bodies[site_block][*site_position].clone();
                let replaced = SemanticExpressionRewrite::statement(
                    &current_stmt,
                    &|expression| {
                        if reads_later_lane(&expression, register_id) {
                            match &expression.kind {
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
                                } if !arguments.is_empty() => {
                                    let mut new_arguments: Vec<SemanticExpression> =
                                        arguments.to_vec();
                                    new_arguments[0] = held.clone();
                                    return Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                            name: name.clone(),
                                            arguments: Arc::from(new_arguments),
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
                                    });
                                }
                                SemanticExpressionKind::Field { .. } => {
                                    return Arc::new(reproject_field_receiver(
                                        &expression,
                                        &held,
                                        parts,
                                    ));
                                }
                                _ => expression,
                            }
                        } else {
                            expression
                        }
                    },
                    false,
                );
                if replaced != current_stmt {
                    bodies.get_mut(site_block).expect("body exists")[*site_position] = replaced;
                    touched.insert(*site_block);
                }
            }
            {
                let body = bodies.get_mut(&block.id).expect("body exists");
                let assign_stmt = body[index].clone();
                let SemanticStatementKind::Assign { target, value } = &assign_stmt.kind else {
                    unreachable!()
                };
                body[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(held.clone()),
                    },
                    evidence: assign_stmt.evidence.clone(),
                };
                body.insert(
                    index,
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(held.clone()),
                            value: value.clone(),
                        },
                        evidence: assign_stmt.evidence.clone(),
                    },
                );
            }
            touched.insert(block.id);
            index += 2;
        }
    }
    next_id = hold_whole_across_joins(
        &method,
        &mut bodies,
        &mixed,
        abi,
        parts,
        &reads_later_lane,
        next_id,
        &mut touched,
    );
    let _ = next_id;
    if touched.is_empty() {
        return method;
    }
    let mut rewritten_map: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        if touched.contains(&block.id) {
            rewritten_map.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    bodies.remove(&block.id).unwrap_or_default(),
                    block.exception_successors.clone(),
                ),
            );
        }
    }
    SemanticReachability::keep_reachable(&method, &rewritten_map)
}

/// C# `Predecessors`/`AddPredecessor`（本地副本：SemanticFlow 的 Rust predecessors 多了异常边入参形态）。
fn predecessors_of(method: &SemanticMethod) -> HashMap<i32, Vec<i32>> {
    let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Branch { target_block } => {
                    add_predecessor_map(&mut predecessors, *target_block, block.id);
                }
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    add_predecessor_map(&mut predecessors, *true_block, block.id);
                    add_predecessor_map(&mut predecessors, *false_block, block.id);
                }
                _ => {}
            }
        }
    }
    predecessors
}

fn add_predecessor_map(map: &mut HashMap<i32, Vec<i32>>, target: i32, source: i32) {
    let entry = map.entry(target).or_default();
    if !entry.contains(&source) {
        entry.push(source);
    }
}

/// C# `HoldWholeAcrossJoins`。
/// NOTE(port): C# 用 `SemanticFlow.Predecessors(method)`（含异常边）与
/// `SemanticFlow.ReversePostOrder(method)`；Rust `SemanticFlow::predecessors`
/// 签名是 (method, include_exception_edges, extra)——我们传 true/None 与 C# 一致，
/// reverse_post_order 传 None。
fn hold_whole_across_joins(
    method: &SemanticMethod,
    bodies: &mut HashMap<i32, Vec<SemanticStatement>>,
    mixed: &HashSet<i32>,
    abi: &dyn AbiLayoutClassifier,
    parts: Option<&dyn IValueTypePartLookup>,
    reads_later_lane: &dyn Fn(&SemanticExpression, i32) -> bool,
    mut next_id: i32,
    touched: &mut HashSet<i32>,
) -> i32 {
    let predecessors = super::semantic_flow::SemanticFlow::predecessors(method, true, None);
    let order = super::semantic_flow::SemanticFlow::reverse_post_order(method, None);
    for register in mixed.iter() {
        let register = *register;
        // 块出口处 L 的到达定义：(块, 语句下标)；(-1, -1) 是入口的「未定义」。
        let mut exit: HashMap<i32, HashSet<(i32, i32)>> = HashMap::new();
        let entry_of =
            |block: i32, exit: &HashMap<i32, HashSet<(i32, i32)>>| -> HashSet<(i32, i32)> {
                let mut facts: HashSet<(i32, i32)> = HashSet::new();
                if block == method.entry_block_id {
                    facts.insert((-1, -1));
                }
                if let Some(preds) = predecessors.get(&block) {
                    for predecessor in preds {
                        if let Some(out_) = exit.get(predecessor) {
                            facts.extend(out_.iter().copied());
                        }
                    }
                }
                facts
            };
        let mut changed = true;
        for _round in 0..64 {
            if !changed {
                break;
            }
            changed = false;
            for id in &order {
                let Some(body) = bodies.get(id) else {
                    continue;
                };
                let mut state = entry_of(*id, &exit);
                for (stmt_index, stmt) in body.iter().enumerate() {
                    if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                        && matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == register)
                    {
                        state = HashSet::from([(*id, stmt_index as i32)]);
                    }
                }
                let replace = exit.get(id).is_none_or(|old| *old != state);
                if replace {
                    exit.insert(*id, state);
                    changed = true;
                }
            }
        }
        // 每个读后几条 lane 的语句：到达定义全是同一类型的整颗赋值时记下。
        let mut reads: Vec<(i32, usize)> = Vec::new();
        let mut wholes: HashSet<(i32, i32)> = HashSet::new();
        let mut whole_type: Option<TypeKey> = None;
        for id in &order {
            let Some(body) = bodies.get(id).cloned() else {
                continue;
            };
            let mut state = entry_of(*id, &exit);
            for (stmt_index, stmt) in body.iter().enumerate() {
                let reads_here = SemanticExpressionWalk::all_statement(stmt)
                    .iter()
                    .any(|expression| reads_later_lane(expression, register));
                if reads_here
                    && !state.is_empty()
                    && state.iter().all(|(def_block, def_index)| {
                        *def_block >= 0
                            && bodies
                                .get(def_block)
                                .and_then(|b| b.get(*def_index as usize))
                                .is_some_and(|def_stmt| {
                                    if let SemanticStatementKind::Assign { value, .. } = &def_stmt.kind {
                                        !matches!(
                                            &value.kind,
                                            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part"
                                        ) && HfaValuePacking::homogeneous_count(&value.ty, Some(abi)) > 1
                                            && matches!(&value.ty, TypeConstraint::ManagedValue { ty: value_type, .. } if {
                                                match &whole_type {
                                                    None => {
                                                        whole_type = Some(value_type.clone());
                                                        true
                                                    }
                                                    Some(known) => TypeKey::same_definition(known, value_type),
                                                }
                                            })
                                    } else {
                                        false
                                    }
                                })
                    })
                {
                    reads.push((*id, stmt_index));
                    wholes.extend(state.iter().copied());
                }
                if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == register)
                {
                    state = HashSet::from([(*id, stmt_index as i32)]);
                }
            }
        }
        let Some(held_type) = whole_type else {
            continue;
        };
        if reads.is_empty() {
            continue;
        }
        let first_whole = wholes
            .iter()
            .next()
            .copied()
            .expect("reads 非空则 wholes 非空");
        let evidence = {
            let stmt = &bodies[&first_whole.0][first_whole.1 as usize];
            if let SemanticStatementKind::Assign { value, .. } = &stmt.kind {
                value.evidence.clone()
            } else {
                EvidenceSet::empty()
            }
        };
        let held = SemanticExpression::local(
            next_id,
            None,
            TypeConstraint::ManagedValue {
                ty: held_type,
                evidence: evidence.clone(),
            },
            evidence,
        );
        next_id += 1;
        for (block, stmt_index) in &reads {
            let current_stmt = bodies[block][*stmt_index].clone();
            bodies.get_mut(block).expect("body exists")[*stmt_index] =
                SemanticExpressionRewrite::statement(
                    &current_stmt,
                    &|expression| {
                        if reads_later_lane(&expression, register) {
                            match &expression.kind {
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
                                } if !arguments.is_empty() => {
                                    let mut new_arguments: Vec<SemanticExpression> =
                                        arguments.to_vec();
                                    new_arguments[0] = held.clone();
                                    return Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                            name: name.clone(),
                                            arguments: Arc::from(new_arguments),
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
                                    });
                                }
                                SemanticExpressionKind::Field { .. } => {
                                    return Arc::new(reproject_field_receiver(
                                        &expression,
                                        &held,
                                        parts,
                                    ));
                                }
                                _ => expression,
                            }
                        } else {
                            expression
                        }
                    },
                    false,
                );
            touched.insert(*block);
        }
        // 从后往前插，同一块里的下标不乱。
        let mut wholes_sorted: Vec<(i32, i32)> = wholes.into_iter().collect();
        wholes_sorted.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        for (block, stmt_index) in wholes_sorted {
            let body = bodies.get_mut(&block).expect("body exists");
            let assign_stmt = body[stmt_index as usize].clone();
            let SemanticStatementKind::Assign { target, value } = &assign_stmt.kind else {
                continue;
            };
            body[stmt_index as usize] = SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Arc::new(held.clone()),
                },
                evidence: assign_stmt.evidence.clone(),
            };
            body.insert(
                stmt_index as usize,
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(held.clone()),
                        value: value.clone(),
                    },
                    evidence: assign_stmt.evidence.clone(),
                },
            );
            touched.insert(block);
        }
    }
    next_id
}

/// C# `ReprojectFieldReceiver`。
fn reproject_field_receiver(
    field: &SemanticExpression,
    receiver: &SemanticExpression,
    parts: Option<&dyn IValueTypePartLookup>,
) -> SemanticExpression {
    let SemanticExpressionKind::Field { key, is_static, .. } = &field.kind else {
        return field.clone();
    };
    let Some(parts) = parts else {
        return with_field_receiver(field, receiver, None, None);
    };
    let TypeConstraint::ManagedValue {
        ty: actual_owner, ..
    } = &receiver.ty
    else {
        return with_field_receiver(field, receiver, None, None);
    };
    if *is_static || TypeKey::same_definition(actual_owner, &key.declaring_type) {
        return with_field_receiver(field, receiver, None, None);
    }
    // C# `parts is IInstanceFieldLookup instanceLookup` 且两组值类型字段表都非空时，
    // 按 (偏移, 标量形状) 对齐；否则按布局索引逐个对齐。
    let old_fields = instance_fields_of(Some(parts)).and_then(|lookup| {
        lookup
            .value_type_instance_fields(&key.declaring_type, None)
            .filter(|fields| !fields.is_empty())
    });
    let new_fields = instance_fields_of(Some(parts)).and_then(|lookup| {
        lookup
            .value_type_instance_fields(actual_owner, None)
            .filter(|fields| !fields.is_empty())
    });
    if let (Some(old_fields), Some(new_fields)) = (old_fields, new_fields) {
        for old_field in old_fields.iter() {
            if !FieldKey::same_definition(&old_field.key, key) {
                continue;
            }
            for new_field in new_fields.iter() {
                if new_field.offset == old_field.offset
                    && same_field_scalar_shape(&new_field.ty, &field.ty)
                {
                    return with_field_receiver(
                        field,
                        receiver,
                        Some(new_field.key.clone()),
                        Some(new_field.ty.clone()),
                    );
                }
            }
            break;
        }
    } else {
        for index in 0..8 {
            let Some(old_field) = parts.find_instance_field_by_layout_index(
                &key.declaring_type,
                index,
                Some(&key.declaring_type),
            ) else {
                break;
            };
            if old_field.key == *key {
                if let Some(new_field) = parts.find_instance_field_by_layout_index(
                    actual_owner,
                    index,
                    Some(actual_owner),
                ) && same_field_scalar_shape(&new_field.ty, &field.ty)
                {
                    return with_field_receiver(
                        field,
                        receiver,
                        Some(new_field.key.clone()),
                        Some(new_field.ty.clone()),
                    );
                }
                break;
            }
        }
    }
    with_field_receiver(field, receiver, None, None)
}

fn with_field_receiver(
    field: &SemanticExpression,
    receiver: &SemanticExpression,
    new_key: Option<FieldKey>,
    new_ty: Option<TypeConstraint>,
) -> SemanticExpression {
    let SemanticExpressionKind::Field { key, is_static, .. } = &field.kind else {
        return field.clone();
    };
    SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key: new_key.unwrap_or_else(|| key.clone()),
            receiver: Some(Arc::new(receiver.clone())),
            is_static: *is_static,
        },
        ty: new_ty.unwrap_or_else(|| field.ty.clone()),
        evidence: field.evidence.clone(),
    }
}

/// C# `InferHomogeneousType`。
fn infer_homogeneous_type(
    lanes: &HashMap<i64, SemanticExpression>,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: Option<&DefinitionsMap>,
    evidence: &EvidenceSet,
) -> Option<TypeConstraint> {
    let mut owner: Option<TypeKey> = None;
    for (index, value) in lanes.iter() {
        let Some(ty) =
            try_declaring_homogeneous(value, *index as i32, abi, definitions, &mut HashSet::new())
        else {
            return None;
        };
        match &owner {
            None => owner = Some(ty),
            Some(existing) if TypeKey::same_definition(existing, &ty) => {}
            Some(_) => return None,
        }
    }
    let owner = owner?;
    let declared = TypeConstraint::ManagedValue {
        ty: owner,
        evidence: evidence.clone(),
    };
    let count = HfaValuePacking::homogeneous_count(&declared, abi);
    if count <= 1 {
        return None;
    }
    for index in 0..count as i64 {
        if !lanes.contains_key(&index) {
            return None;
        }
    }
    Some(declared)
}

/// C# `TryDeclaringHomogeneous`。
fn try_declaring_homogeneous(
    expression: &SemanticExpression,
    index: i32,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: Option<&DefinitionsMap>,
    visiting: &mut HashSet<i32>,
) -> Option<TypeKey> {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && !visiting.insert(*id)
    {
        return None;
    }
    let current = lane_argument(expression, definitions);
    if let Some(aggregate) = try_lane_aggregate(&current, index, definitions)
        && let Some(from_aggregate) = HfaValuePacking::type_key_of(&aggregate.ty)
        && HfaValuePacking::homogeneous_count(&aggregate.ty, abi) > 1
    {
        return Some(from_aggregate);
    }
    if let SemanticExpressionKind::Field { key, .. } = &current.kind
        && is_lane_name(&key.name, index)
        && HfaValuePacking::homogeneous_count(
            &TypeConstraint::ManagedValue {
                ty: key.declaring_type.clone(),
                evidence: current.evidence.clone(),
            },
            abi,
        ) > 1
    {
        return Some(key.declaring_type.clone());
    }
    if let SemanticExpressionKind::Binary { left, right, .. } = &current.kind {
        let left_owner = try_declaring_homogeneous(left, index, abi, definitions, visiting);
        let right_owner = try_declaring_homogeneous(right, index, abi, definitions, visiting);
        if let (Some(left_key), Some(right_key)) = (&left_owner, &right_owner)
            && !TypeKey::same_definition(left_key, right_key)
        {
            return None;
        }
        return left_owner.or(right_owner);
    }
    None
}

/// C# `LaneArgument`。
fn lane_argument(
    expression: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> SemanticExpression {
    match definitions {
        None => expression.clone(),
        Some(defs) => {
            let expr_arc = Arc::new(expression.clone());
            (*SemanticDefinitions::deref(&expr_arc, defs)).clone()
        }
    }
}

/// C# `TryPartSource`（返回宿主表达式）。
fn try_part_source(
    expression: &SemanticExpression,
    index: i32,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let current = lane_argument(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return None;
    };
    if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
        return None;
    }
    if SemanticConstants::try_int64(&arguments[1]) != Some(index as i64) {
        return None;
    }
    Some(arguments[0].clone())
}

/// C# `TryLaneAggregate`。
fn try_lane_aggregate(
    expression: &SemanticExpression,
    index: i32,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let current = lane_argument(expression, definitions);
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &current.kind
        && !matches!(receiver.ty, TypeConstraint::ManagedReference { .. })
        && is_lane_name(&key.name, index)
    {
        return Some((**receiver).clone());
    }
    if let SemanticExpressionKind::Call {
        receiver: Some(receiver),
        ..
    } = &current.kind
        && !matches!(receiver.ty, TypeConstraint::ManagedReference { .. })
        && is_lane_getter(&current, index)
    {
        return Some((**receiver).clone());
    }
    try_part_source(&current, index, definitions)
}

/// C# `IsLaneGetter`。
fn is_lane_getter(call: &SemanticExpression, index: i32) -> bool {
    let SemanticExpressionKind::Call {
        display_name,
        method,
        ..
    } = &call.kind
    else {
        return false;
    };
    let name: &str = match method {
        Some(method_key) => &method_key.name,
        None => display_name.as_ref(),
    };
    if name.trim().is_empty() {
        return false;
    }
    let lane = name.strip_prefix("get_").unwrap_or(name);
    is_lane_name(lane, index)
}

/// C# `PackComponentFieldStores`。
fn pack_component_field_stores(
    statements: Arc<[SemanticStatement]>,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: Option<&DefinitionsMap>,
) -> Arc<[SemanticStatement]> {
    let mut builder: Option<Vec<SemanticStatement>> = None;
    let mut dropped: HashSet<usize> = HashSet::new();
    for index in 0..statements.len() {
        if dropped.contains(&index) {
            continue;
        }
        let SemanticStatementKind::Assign { target, .. } = &statements[index].kind else {
            continue;
        };
        let SemanticExpressionKind::Field { .. } = &target.kind else {
            continue;
        };
        let Some((parent, _lane)) = try_component_parent(target) else {
            continue;
        };
        let count = HfaValuePacking::homogeneous_count(&parent.ty, abi);
        if count <= 1 {
            continue;
        }
        let Some((lanes, written, cleared)) =
            try_collect_component_lanes(&statements, &parent, count, definitions)
        else {
            continue;
        };
        let Some(mut packed) =
            HfaValuePacking::create(&parent.ty, &lanes, &statements[index].evidence)
        else {
            continue;
        };
        // 每个分量写的都是零：这颗值就是 default。
        if lanes.iter().all(|lane| {
            matches!(&lane.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::F32(v) if *v == 0.0) || matches!(value, ConstValue::F64(v) if *v == 0.0) || matches!(value, ConstValue::I32(0) | ConstValue::I64(0) | ConstValue::U32(0) | ConstValue::U64(0)))
        }) {
            packed = Arc::new(SemanticExpression {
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
                ty: parent.ty.clone(),
                evidence: statements[index].evidence.clone(),
            });
        }
        // 构造放在哪一次写的位置，各路的值在那里都得算出同一个值。
        let mut at = *written.iter().min().expect("written 非空");
        if !written
            .iter()
            .all(|lane| evaluable_at(&statements, *lane, at, &written, &parent))
        {
            at = *written.iter().max().expect("written 非空");
            if !written
                .iter()
                .all(|lane| evaluable_at(&statements, *lane, at, &written, &parent))
            {
                continue;
            }
        }
        let builder = builder.get_or_insert_with(|| statements.to_vec());
        builder[at] = SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(parent.clone()),
                value: packed.clone(),
            },
            evidence: statements[at].evidence.clone(),
        };
        for other in &written {
            if *other != at {
                dropped.insert(*other);
            }
        }
        if let Some(zeroed) = cleared {
            dropped.insert(zeroed);
        }
    }
    let Some(mut builder) = builder else {
        return statements;
    };
    for index in (0..builder.len()).rev() {
        if dropped.contains(&index) {
            builder.remove(index);
        }
    }
    Arc::from(builder)
}

/// C# `TryComponentParent`。
fn try_component_parent(field: &SemanticExpression) -> Option<(SemanticExpression, i32)> {
    let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &field.kind
    else {
        return None;
    };
    let SemanticExpressionKind::Field { .. } = &receiver.kind else {
        return None;
    };
    for index in 0..InstanceOffsetFields::MAX_HFA_COMPONENTS {
        if is_lane_name(&key.name, index) {
            return Some(((**receiver).clone(), index));
        }
    }
    None
}

/// C# `TryCollectComponentLanes`。
fn try_collect_component_lanes(
    statements: &[SemanticStatement],
    parent: &SemanticExpression,
    count: i32,
    definitions: Option<&DefinitionsMap>,
) -> Option<(Vec<SemanticExpression>, Vec<usize>, Option<usize>)> {
    let mut lanes: Vec<Option<SemanticExpression>> = vec![None; count as usize];
    let mut seen: Vec<i32> = vec![-1; count as usize];
    let mut cleared: Option<usize> = None;
    for (index, statement) in statements.iter().enumerate() {
        // 整颗清零（`t.a = default`）之后再逐分量写齐：清零盖掉它之前写的分量。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Field { .. } = &target.kind
            && matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "Default" && arguments.is_empty()
            )
            && same_source_expr(target, parent)
        {
            seen.iter_mut().for_each(|slot| *slot = -1);
            lanes.iter_mut().for_each(|slot| *slot = None);
            cleared = Some(index);
            continue;
        }
        let component_result: Option<(SemanticExpression, i32, SemanticExpression)> =
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Field { .. })
            {
                try_component_parent(target).map(|(owner, lane)| (owner, lane, (**value).clone()))
            } else {
                None
            };
        match component_result {
            Some((owner, lane, value))
                if lane >= 0 && lane < count && same_source_expr(&owner, parent) =>
            {
                lanes[lane as usize] = Some(value);
                seen[lane as usize] = index as i32;
            }
            _ => {
                if mentions_aggregate(statement, parent) {
                    let _ = definitions;
                    return None;
                }
            }
        }
    }
    let mut written: Vec<usize> = Vec::new();
    let mut out_lanes: Vec<SemanticExpression> = Vec::with_capacity(count as usize);
    for lane in 0..count as usize {
        if seen[lane] < 0 || lanes[lane].is_none() {
            return None;
        }
        written.push(seen[lane] as usize);
        out_lanes.push(lanes[lane].take().expect("checked above"));
    }
    Some((out_lanes, written, cleared))
}

/// C# `MentionsAggregate`。
fn mentions_aggregate(statement: &SemanticStatement, parent: &SemanticExpression) -> bool {
    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
        && matches!(&target.kind, SemanticExpressionKind::Field { .. })
        && let Some((owner, _)) = try_component_parent(target)
        && same_source_expr(&owner, parent)
    {
        return false;
    }
    for expression in SemanticExpressionWalk::all_statement(statement) {
        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &expression.kind
            && (same_source_expr(&expression, parent) || same_source_expr(receiver, parent))
        {
            return true;
        }
    }
    false
}

/// C# `EvaluableAt`（含嵌套 ValueRoot/SameRoot/Touches/IsEffect）。
fn evaluable_at(
    statements: &[SemanticStatement],
    from: usize,
    to: usize,
    written: &[usize],
    parent: &SemanticExpression,
) -> bool {
    if from == to {
        return true;
    }
    let SemanticStatementKind::Assign { value, .. } = &statements[from].kind else {
        return false;
    };
    let nodes = SemanticExpressionWalk::all(Some(value));
    let is_effect = |expression: &SemanticExpression| -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
        ) || matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("call.")
        )
    };
    if nodes.iter().any(|node| {
        is_effect(node)
            || (matches!(&node.kind, SemanticExpressionKind::Field { .. })
                && (same_source_expr(node, parent)
                    || matches!(&node.kind, SemanticExpressionKind::Field { receiver: Some(receiver), .. } if same_source_expr(receiver, parent))))
    }) {
        return false;
    }
    let local_ids: HashSet<i32> = nodes
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    let roots: Vec<SemanticExpression> = nodes
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Field { .. } => value_root(node),
            _ => None,
        })
        .collect();
    let reads_memory = nodes.iter().any(|node| {
        matches!(
            node.kind,
            SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) || (matches!(&node.kind, SemanticExpressionKind::Field { .. })
            && value_root(node).is_none())
    });
    let written_set: HashSet<usize> = written.iter().copied().collect();
    for index in (from.min(to) + 1)..from.max(to) {
        if written_set.contains(&index) {
            continue;
        }
        let stmt = &statements[index];
        if let SemanticStatementKind::Assign {
            target,
            value: stmt_value,
        } = &stmt.kind
            && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
        {
            if local_ids.contains(target_id) {
                return false;
            }
            if reads_memory
                && SemanticExpressionWalk::all(Some(stmt_value))
                    .iter()
                    .any(|node| is_effect(node))
            {
                return false;
            }
            continue;
        }
        if reads_memory || touches(stmt, &roots) {
            return false;
        }
    }
    true
}

/// C# `EvaluableAt.ValueRoot`。
fn value_root(field: &SemanticExpression) -> Option<SemanticExpression> {
    let mut current = field.clone();
    loop {
        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &current.kind
            && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
        {
            current = (**receiver).clone();
            continue;
        }
        break;
    }
    match &current.kind {
        SemanticExpressionKind::Local { .. }
            if matches!(current.ty, TypeConstraint::ManagedValue { .. }) =>
        {
            Some(current)
        }
        SemanticExpressionKind::Parameter { name, .. }
            if matches!(current.ty, TypeConstraint::ManagedValue { .. })
                && name.as_ref() != "this" =>
        {
            Some(current)
        }
        _ => None,
    }
}

/// C# `EvaluableAt.SameRoot`。
fn same_root(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    matches!(
        (&left.kind, &right.kind),
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. }
        ) if a == b
    ) || matches!(
        (&left.kind, &right.kind),
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. }
        ) if a == b
    )
}

/// C# `EvaluableAt.Touches`。
fn touches(statement: &SemanticStatement, roots: &[SemanticExpression]) -> bool {
    if roots.is_empty() {
        return false;
    }
    if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
        let mut written = (**target).clone();
        loop {
            if let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } = &written.kind
            {
                written = (**receiver).clone();
                continue;
            }
            break;
        }
        if roots.iter().any(|root| same_root(root, &written)) {
            return true;
        }
    }
    SemanticExpressionWalk::all_statement(statement)
        .iter()
        .any(|node| match &node.kind {
            SemanticExpressionKind::Call { arguments, .. } => arguments
                .iter()
                .any(|argument| roots.iter().any(|root| same_root(root, argument))),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|argument| roots.iter().any(|root| same_root(root, argument))),
            _ => false,
        })
}

/// C# `CompletePartialHfaStores`（9705–9735，含 `SimplifyConstructed` 接入）。
fn complete_partial_hfa_stores(
    statements: Arc<[SemanticStatement]>,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: Option<&DefinitionsMap>,
    state: Option<&ConstructedState>,
) -> Arc<[SemanticStatement]> {
    let mut builder: Option<Vec<SemanticStatement>> = None;
    for (index, statement) in statements.iter().enumerate() {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };
        if !matches!(&target.kind, SemanticExpressionKind::Field { .. })
            || !matches!(&target.ty, TypeConstraint::ManagedValue { .. })
            || HfaValuePacking::homogeneous_count(&target.ty, abi) != 2
            || HfaValuePacking::is_packed_value_with_abi(value, &target.ty, abi)
        {
            continue;
        }
        let Some(sibling) = find_matching_lane(value, 0, 1, &statements, definitions) else {
            continue;
        };
        let Some(packed_arc) = HfaValuePacking::create(
            &target.ty,
            &[(**value).clone(), sibling],
            &statement.evidence,
        ) else {
            continue;
        };
        let packed = simplify_constructed(&packed_arc, abi, definitions, None, state);
        let builder = builder.get_or_insert_with(|| statements.to_vec());
        builder[index] = SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: Arc::new(packed),
            },
            evidence: statement.evidence.clone(),
        };
    }
    match builder {
        Some(builder) => Arc::from(builder),
        None => statements,
    }
}

/// C# `FindMatchingLane`。
fn find_matching_lane(
    lane: &SemanticExpression,
    from_index: i32,
    to_index: i32,
    statements: &[SemanticStatement],
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let (op, left_agg, right_agg) = try_describe_lane(lane, from_index, definitions)?;
    for statement in statements.iter() {
        let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
            continue;
        };
        if std::ptr::eq(&**value, lane) {
            continue;
        }
        if !matches_described_lane(
            value,
            to_index,
            op.as_deref(),
            &left_agg,
            right_agg.as_ref(),
            definitions,
        ) {
            continue;
        }
        return Some((**value).clone());
    }
    None
}

/// C# `TryDescribeLane`：返回 (op, leftAggregate, rightAggregate?)。
fn try_describe_lane(
    expression: &SemanticExpression,
    index: i32,
    definitions: Option<&DefinitionsMap>,
) -> Option<(
    Option<String>,
    SemanticExpression,
    Option<SemanticExpression>,
)> {
    let current = lane_argument_opt(expression, definitions);
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
        && let Some(normalized) = is_add_or_sub(operator)
        && let Some(left_agg) = try_lane_aggregate(left, index, definitions)
        && let Some(right_agg) = try_lane_aggregate(right, index, definitions)
    {
        return Some((Some(normalized.to_string()), left_agg, Some(right_agg)));
    }
    try_lane_aggregate(&current, index, definitions).map(|agg| (None, agg, None))
}

/// C# `MatchesDescribedLane`。
fn matches_described_lane(
    expression: &SemanticExpression,
    index: i32,
    op: Option<&str>,
    left: &SemanticExpression,
    right: Option<&SemanticExpression>,
    definitions: Option<&DefinitionsMap>,
) -> bool {
    let current = lane_argument_opt(expression, definitions);
    if let (Some(op_name), Some(right_agg)) = (op, right)
        && let SemanticExpressionKind::Binary {
            operator,
            left: binary_left,
            right: binary_right,
        } = &current.kind
        && let Some(got) = is_add_or_sub(operator)
        && got == op_name
        && let Some(lane_left) = try_lane_aggregate(binary_left, index, definitions)
        && let Some(lane_right) = try_lane_aggregate(binary_right, index, definitions)
        && same_aggregate(&lane_left, left, definitions)
        && same_aggregate(&lane_right, right_agg, definitions)
    {
        return true;
    }
    op.is_none()
        && try_lane_aggregate(&current, index, definitions)
            .is_some_and(|aggregate| same_aggregate(&aggregate, left, definitions))
}

fn lane_argument_opt(
    expression: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> SemanticExpression {
    lane_argument(expression, definitions)
}

/// C# `SameAggregate`。
fn same_aggregate(
    left: &SemanticExpression,
    right: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> bool {
    let deref_one = |expr: &SemanticExpression| -> SemanticExpression {
        match definitions {
            None => expr.clone(),
            Some(defs) => {
                let arc = Arc::new(expr.clone());
                (*SemanticDefinitions::deref(&arc, defs)).clone()
            }
        }
    };
    let a = deref_one(left);
    let b = deref_one(right);
    if same_source_expr(&a, &b) || a == b {
        return true;
    }
    if let (
        SemanticExpressionKind::Binary {
            operator: lo,
            left: ll,
            right: lr,
        },
        SemanticExpressionKind::Binary {
            operator: ro,
            left: rl,
            right: rr,
        },
    ) = (&a.kind, &b.kind)
        && operators_match(lo, ro)
        && same_aggregate(ll, rl, definitions)
        && same_aggregate(lr, rr, definitions)
    {
        return true;
    }
    if let (
        SemanticExpressionKind::NewObject {
            object_type: lt,
            arguments: la,
            ..
        },
        SemanticExpressionKind::NewObject {
            object_type: rt,
            arguments: ra,
            ..
        },
    ) = (&a.kind, &b.kind)
        && TypeKey::same_definition(lt, rt)
        && la.len() == ra.len()
        && la
            .iter()
            .zip(ra.iter())
            .all(|(x, y)| same_aggregate(x, y, definitions))
    {
        return true;
    }
    if let (
        SemanticExpressionKind::Call {
            display_name: ld,
            arguments: la,
            receiver: lr,
            ..
        },
        SemanticExpressionKind::Call {
            display_name: rd,
            arguments: ra,
            receiver: rr,
            ..
        },
    ) = (&a.kind, &b.kind)
        && ld == rd
        && la.len() == ra.len()
        && same_optional(lr.as_deref(), rr.as_deref(), definitions)
        && la
            .iter()
            .zip(ra.iter())
            .all(|(x, y)| same_aggregate(x, y, definitions))
    {
        return true;
    }
    false
}

/// C# `SameOptional`。
fn same_optional(
    left: Option<&SemanticExpression>,
    right: Option<&SemanticExpression>,
    definitions: Option<&DefinitionsMap>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => same_aggregate(a, b, definitions),
        _ => false,
    }
}

/// C# `OperatorsMatch`。
fn operators_match(left: &str, right: &str) -> bool {
    left == right
        || (is_add_or_sub(left).is_some_and(|a| is_add_or_sub(right) == Some(a)))
        || (is_mul_or_div(left).is_some_and(|a| is_mul_or_div(right) == Some(a)))
}

/// C# `SameFieldScalarShape`。
fn same_field_scalar_shape(left: &TypeConstraint, right: &TypeConstraint) -> bool {
    type_constraint_shape_same(left, right)
        || matches!(
            (left, right),
            (
                TypeConstraint::Float { width: lw, .. },
                TypeConstraint::Float { width: rw, .. }
            ) if lw == rw
        )
        || matches!(
            (left, right),
            (
                TypeConstraint::Integer { width: li, .. },
                TypeConstraint::Integer { width: ri, .. }
            ) if li == ri
        )
}

/// C# `PromotePackedSources`。
fn promote_packed_sources(
    expression: &SemanticExpression,
    packed: &TypeConstraint,
    assigns: &HashMap<i32, SemanticExpression>,
    locals: &mut HashMap<i32, TypeConstraint>,
    seen: &mut HashSet<i32>,
) {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => {
            if !seen.insert(*id) {
                return;
            }
            locals.insert(*id, packed.clone());
            if let Some(defined) = assigns.get(id).cloned() {
                promote_packed_sources(&defined, packed, assigns, locals, seen);
            }
        }
        SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } if display_name.as_ref() == "Pow" && arguments.len() >= 2 => {
            let second = arguments[1].clone();
            promote_packed_sources(&second, packed, assigns, locals, seen);
        }
        SemanticExpressionKind::Call { arguments, .. } if is_lane_wise_float(expression) => {
            if !arguments.is_empty() {
                let first = arguments[0].clone();
                promote_packed_sources(&first, packed, assigns, locals, seen);
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "&" | "|" | "^" | "&~") => {
            let left_clone = (**left).clone();
            let right_clone = (**right).clone();
            promote_packed_sources(&left_clone, packed, assigns, locals, seen);
            promote_packed_sources(&right_clone, packed, assigns, locals, seen);
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            let operand_clone = (**operand).clone();
            promote_packed_sources(&operand_clone, packed, assigns, locals, seen);
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() >= 3 => {
            // ssa.select(cond, trueVal, falseVal)：Arguments[0] 是布尔条件，绝不能定型成 HFA！只传播两臂。
            let when_true = arguments[1].clone();
            let when_false = arguments[2].clone();
            promote_packed_sources(&when_true, packed, assigns, locals, seen);
            promote_packed_sources(&when_false, packed, assigns, locals, seen);
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "arm64.fcmlt" | "arm64.fcmgt" | "arm64.fcmge" | "arm64.fcmle" | "arm64.fcmeq"
        ) && !arguments.is_empty() =>
        {
            let first = arguments[0].clone();
            promote_packed_sources(&first, packed, assigns, locals, seen);
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// RewriteConstructedCore 簇（C# 2192–2931、4174–11024 的对应部分）。
// C# `ConstructedState.Operators`（`parts as IOperatorDeclarationLookup`）经借用面取得。
// ---------------------------------------------------------------------------

/// C# `ConstructedState`（`RewriteConstructed` 单趟只读方法级事实）。
struct ConstructedState<'a, 'b> {
    method: &'a SemanticMethod,
    abi: Option<&'b dyn AbiLayoutClassifier>,
    lost_zero_lanes: OnceCell<HashSet<i32>>,
    lane_uses: OnceCell<LaneUses>,
    packed_registers: OnceCell<HashSet<i32>>,
    wide_read_locals: OnceCell<HashSet<i32>>,
    local_values: OnceCell<HashMap<i32, Vec<SemanticExpression>>>,
    /// C# `ConstructedState.Operators`（`parts as IOperatorDeclarationLookup`）。
    operators: Option<&'a dyn IOperatorDeclarationLookup>,
    doubled_splat_locals: OnceCell<HashSet<i32>>,
}

impl<'a, 'b> ConstructedState<'a, 'b> {
    fn lost_zero_lanes(&self) -> &HashSet<i32> {
        self.lost_zero_lanes
            .get_or_init(|| collect_lost_zero_lanes(self.method))
    }

    fn lane_uses(&self) -> &LaneUses {
        self.lane_uses.get_or_init(|| LaneUses::collect(self.method))
    }

    fn packed_registers(&self) -> &HashSet<i32> {
        self.packed_registers
            .get_or_init(|| collect_packed_registers(self.method))
    }

    fn wide_read_locals(&self) -> &HashSet<i32> {
        self.wide_read_locals
            .get_or_init(|| collect_wide_read_locals(self.method))
    }

    fn local_values(&self) -> &HashMap<i32, Vec<SemanticExpression>> {
        self.local_values
            .get_or_init(|| collect_local_values(self.method))
    }

    fn doubled_splat_locals(&self) -> &HashSet<i32> {
        self.doubled_splat_locals
            .get_or_init(|| collect_doubled_splat_locals(self.method, self.abi))
    }
}

/// C# `RewriteConstructedCore`（2192–2245）。
/// NOTE(port): C# 的 `IL2CPP_TRACE_HFAPACK` 逐句 dump 没有 Rust 对应，未搬（见文件头）。
fn rewrite_constructed_core(
    method: &SemanticMethod,
    abi: Option<&dyn AbiLayoutClassifier>,
    parts: Option<&dyn IValueTypePartLookup>,
    state: &ConstructedState,
) -> SemanticMethod {
    let trace = crate::cached_env!("IL2CPP_TRACE_PASSES") == Some("1");
    let mut last = std::time::Instant::now();
    let mut mark = |name: &str| {
        if trace {
            let now = std::time::Instant::now();
            eprintln!("[hfa-core {name}] {}ms", now.duration_since(last).as_millis());
            last = now;
        }
    };
    let locals = collect_result_types(method, abi, state.operators);
    mark("locals");
    let definitions = SemanticDefinitions::collect(method);
    mark("definitions");
    // 按 lane 改写会把局部的定义式拼进使用点；只拼那一句处重算仍是同一个值的定义。
    let stability = SemanticValueStability::new(method);
    mark("stability");
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut changed = false;
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
        for (index, statement) in block.statements.iter().enumerate() {
            let stable_view =
                stability.copyable_definitions_at(&definitions, block.id, index as i32);
            let copyable: IndexMap<i32, Arc<SemanticExpression>> = stable_view.to_map();
            let next = rewrite_statement(
                statement,
                abi,
                &locals,
                &method.return_type,
                parts,
                Some(&copyable),
                state,
            );
            match next {
                Some(next) => {
                    changed = true;
                    statements.push(next);
                }
                None => statements.push(statement.clone()),
            }
        }

        let base_statements: Arc<[SemanticStatement]> = if changed {
            Arc::from(statements)
        } else {
            block.statements.clone()
        };
        let completed = pack_component_field_stores(
            complete_partial_hfa_stores(
                base_statements,
                abi,
                Some(&definitions),
                Some(state),
            ),
            abi,
            Some(&definitions),
        );
        if !Arc::ptr_eq(&completed, &block.statements) {
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    completed,
                    block.exception_successors.clone(),
                ),
            );
        }
    }

    mark("rewriteLoop");
    let packed = if rewritten.is_empty() {
        method.clone()
    } else {
        SemanticReachability::keep_reachable(method, &rewritten)
    };
    mark("reachable");
    let result = splice_unwritten_vector_tail(&packed, abi, 0, state.operators);
    mark("splice");
    result
}

/// C# `SpliceUnwrittenVectorTail`（2256–2326）。
/// C# 的递归尾调用不传 `operators`（恒为默认 null），故递归时传 `None`；`round` 照原样递进。
fn splice_unwritten_vector_tail(
    method: &SemanticMethod,
    abi: Option<&dyn AbiLayoutClassifier>,
    round: i32,
    operators: Option<&dyn IOperatorDeclarationLookup>,
) -> SemanticMethod {
    // 只有三分量同构聚合构造才可能被本趟改写；没有就省掉定义/类型/前驱收集。
    let has_three_lane_construction = method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .any(|statement| {
            let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
                return false;
            };
            matches!(
                &value.kind,
                SemanticExpressionKind::NewObject { arguments, .. } if arguments.len() == 3
            ) && HfaValuePacking::homogeneous_count(&value.ty, abi) == 3
        });
    if !has_three_lane_construction {
        return method.clone();
    }
    let definitions = SemanticDefinitions::collect(method);
    let locals = collect_result_types(method, abi, operators);
    let predecessors = predecessors_of(method);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut changed = false;
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::NewObject { arguments, .. } = &value.kind
                && arguments.len() == 3
                && HfaValuePacking::homogeneous_count(&value.ty, abi) == 3
                && (is_unwritten_high_lane(&arguments[2], abi, &locals, &definitions, 0)
                    || is_zero_tail_of_a_two_lane_divide(value, &definitions))
                && let Some(divisor) = division_divisor(&arguments[0])
                && let Some(tail) = try_sibling_scalar_divide(
                    block,
                    &predecessors,
                    method,
                    &divisor,
                    &arguments[0],
                    &arguments[1],
                    &definitions,
                )
            {
                changed = true;
                let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                new_arguments[2] = tail;
                let new_value = SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: match &value.kind {
                            SemanticExpressionKind::NewObject { object_type, .. } => {
                                object_type.clone()
                            }
                            _ => unreachable!(),
                        },
                        arguments: Arc::from(new_arguments),
                        parameter_types: match &value.kind {
                            SemanticExpressionKind::NewObject {
                                parameter_types, ..
                            } => parameter_types.clone(),
                            _ => unreachable!(),
                        },
                        members: match &value.kind {
                            SemanticExpressionKind::NewObject { members, .. } => members.clone(),
                            _ => unreachable!(),
                        },
                        collection_items: match &value.kind {
                            SemanticExpressionKind::NewObject {
                                collection_items, ..
                            } => collection_items.clone(),
                            _ => unreachable!(),
                        },
                    },
                    ty: value.ty.clone(),
                    evidence: value.evidence.clone(),
                };
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(new_value),
                    },
                    evidence: statement.evidence.clone(),
                });
                continue;
            }

            if let Some(updated) = try_splice_scalar_update(statement, block, abi, &definitions) {
                changed = true;
                statements.push(updated);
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

    let spliced = if rewritten.is_empty() {
        method.clone()
    } else {
        SemanticReachability::keep_reachable(method, &rewritten)
    };
    // 下一颗构造的 z 指着刚补上的标量，要再走一趟才接得上 up * lane。
    if round >= 2 || spliced.blocks == method.blocks {
        spliced
    } else {
        splice_unwritten_vector_tail(&spliced, abi, round + 1, None)
    }
}

/// C# `IsZeroTailOfATwoLaneDivide`（2372–2380）。
fn is_zero_tail_of_a_two_lane_divide(
    created: &SemanticExpression,
    definitions: &DefinitionsMap,
) -> bool {
    let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind else {
        return false;
    };
    if arguments.len() < 3 {
        return false;
    }
    let lane1 = lane_argument(&arguments[1], Some(definitions));
    let lane2 = lane_argument(&arguments[2], Some(definitions));
    HfaValuePacking::is_placeholder_component(&lane2)
        && (HfaValuePacking::is_placeholder_component(&lane1) || division_divisor(&lane1).is_some())
}

/// C# `TrySpliceScalarUpdate`（2382–2410）。
fn try_splice_scalar_update(
    statement: &SemanticStatement,
    block: &SemanticBlock,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: &DefinitionsMap,
) -> Option<SemanticStatement> {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        parameter_types,
        members,
        collection_items,
    } = &value.kind
    else {
        return None;
    };
    if arguments.len() != 3
        || HfaValuePacking::homogeneous_count(&value.ty, abi) != 3
        || (!is_component_add(&arguments[0], definitions)
            && !is_component_add(&arguments[1], definitions))
    {
        return None;
    }
    let updated = try_sibling_scalar_update(block, &arguments[2], definitions)?;
    // 标量 fmul 读的是 s 寄存器，也就是 q 的 lane 0。整颗 f128 乘进 z
    // 会在发射里变成 double。
    let updated = narrow_wide_scale(&updated);
    let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
    new_arguments[2] = updated;
    Some(SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: target.clone(),
            value: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Arc::from(new_arguments),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: value.ty.clone(),
                evidence: value.evidence.clone(),
            }),
        },
        evidence: statement.evidence.clone(),
    })
}

/// C# `NarrowWideScale`（2412–2424）。
fn narrow_wide_scale(expression: &SemanticExpression) -> SemanticExpression {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return expression.clone();
    };
    if is_add_or_sub(operator).is_none() {
        return expression.clone();
    }
    let new_left = narrow_wide_factor(left);
    let new_right = narrow_wide_factor(right);
    if new_left == **left && new_right == **right {
        return expression.clone();
    }
    SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: operator.clone(),
            left: Arc::new(new_left),
            right: Arc::new(new_right),
        },
        ty: expression.ty.clone(),
        evidence: expression.evidence.clone(),
    }
}

/// C# `NarrowWideFactor`（2426–2455）。
fn narrow_wide_factor(expression: &SemanticExpression) -> SemanticExpression {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return expression.clone();
    };
    if !matches!(operator.as_ref(), "*" | "*f") {
        return expression.clone();
    }
    let element = TypeConstraint::Float {
        width: 32,
        evidence: expression.evidence.clone(),
    };
    if matches!(&left.ty, TypeConstraint::Float { width, .. } if *width >= 128)
        && matches!(&right.ty, TypeConstraint::Float { width, .. } if *width <= 32)
    {
        return SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: HfaValuePacking::compound_part(left, 0, &element, &expression.evidence),
                right: right.clone(),
            },
            ty: element,
            evidence: expression.evidence.clone(),
        };
    }
    if matches!(&right.ty, TypeConstraint::Float { width, .. } if *width >= 128)
        && matches!(&left.ty, TypeConstraint::Float { width, .. } if *width <= 32)
    {
        return SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: left.clone(),
                right: HfaValuePacking::compound_part(right, 0, &element, &expression.evidence),
            },
            ty: element,
            evidence: expression.evidence.clone(),
        };
    }
    expression.clone()
}

/// C# `TrySiblingScalarUpdate`（2461–2505）。
fn try_sibling_scalar_update(
    block: &SemanticBlock,
    stale: &SemanticExpression,
    definitions: &DefinitionsMap,
) -> Option<SemanticExpression> {
    let mut found: Option<SemanticExpression> = None;
    for statement in block.statements.iter() {
        let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
            continue;
        };
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        else {
            continue;
        };
        if is_add_or_sub(operator).is_none() {
            continue;
        }
        let candidate = narrow_wide_scale(value);
        if SemanticDefinitions::structurally_equal(
            &Arc::new(candidate.clone()),
            &Arc::new(stale.clone()),
        ) {
            continue;
        }
        let scale = if same_stale_lane(stale, left, definitions)
            && is_scale_term(right, definitions)
        {
            Some(candidate.clone())
        } else if same_stale_lane(stale, right, definitions) && is_scale_term(left, definitions) {
            Some(candidate.clone())
        } else {
            None
        };
        let Some(scale) = scale else {
            continue;
        };
        if found.is_some() {
            return None;
        }
        found = Some(scale);
    }
    found
}

/// C# `IsComponentAdd`（2507–2514）。
fn is_component_add(expression: &SemanticExpression, definitions: &DefinitionsMap) -> bool {
    let derefed = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
    if let SemanticExpressionKind::Binary { operator, .. } = &derefed.kind {
        is_add_or_sub(operator).is_some()
    } else {
        false
    }
}

/// C# `IsScaleTerm`（2519–2553）。
fn is_scale_term(expression: &SemanticExpression, definitions: &DefinitionsMap) -> bool {
    let mut current = expression.clone();
    let mut seen: HashSet<i32> = HashSet::new();
    for _depth in 0..6 {
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && seen.insert(*id)
            && let Some(defined) = definitions.get(id)
        {
            current = (**defined).clone();
            continue;
        }
        if matches!(&current.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "*" | "*f"))
        {
            return true;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.compound_part"
            && !arguments.is_empty()
        {
            current = arguments[0].clone();
            continue;
        }
        return false;
    }
    false
}

/// C# `SameStaleLane`（2555–2578）。
fn same_stale_lane(
    left: &SemanticExpression,
    right: &SemanticExpression,
    definitions: &DefinitionsMap,
) -> bool {
    let left_peeled = peel_defined_high_lane(left, definitions);
    let right_peeled = peel_defined_high_lane(right, definitions);
    if SemanticDefinitions::structurally_equal(
        &Arc::new(left_peeled.clone()),
        &Arc::new(right_peeled.clone()),
    ) {
        return true;
    }
    let (Some((left_host, left_index)), Some((right_host, right_index))) = (
        try_component_lane(&left_peeled),
        try_component_lane(&right_peeled),
    ) else {
        return false;
    };
    if left_index != right_index {
        return false;
    }
    let left_base = SemanticDefinitions::deref(&Arc::new(left_host), definitions);
    let right_base = SemanticDefinitions::deref(&Arc::new(right_host), definitions);
    same_source_expr(&left_base, &right_base)
        || SemanticDefinitions::structurally_equal(&left_base, &right_base)
}

/// C# `PeelDefinedHighLane`（2580–2625）。
fn peel_defined_high_lane(
    expression: &SemanticExpression,
    definitions: &DefinitionsMap,
) -> SemanticExpression {
    let mut current = expression.clone();
    for _depth in 0..6 {
        current = (*SemanticDefinitions::deref(&Arc::new(current.clone()), definitions)).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && let Some(part) = SemanticConstants::try_int64(&arguments[1])
        {
            let peeled = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
            if let SemanticExpressionKind::NewObject {
                arguments: created_args,
                ..
            } = &peeled.kind
                && (0..created_args.len() as i64).contains(&part)
            {
                current = created_args[part as usize].clone();
                continue;
            }
            return current;
        }
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } = &current.kind
            && let Some(lane) = component_lane_index(&key.name)
        {
            let peeled = SemanticDefinitions::deref(&Arc::new((**receiver).clone()), definitions);
            if let SemanticExpressionKind::NewObject {
                arguments: created_args,
                ..
            } = &peeled.kind
                && (0..created_args.len() as i32).contains(&lane)
            {
                current = created_args[lane as usize].clone();
                continue;
            }
            return current;
        }
        return current;
    }
    current
}

/// C# `TryComponentLane`（2627–2656）。
fn try_component_lane(expression: &SemanticExpression) -> Option<(SemanticExpression, i32)> {
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && name.as_ref() == "load.compound_part"
        && arguments.len() == 2
        && let Some(part) = SemanticConstants::try_int64(&arguments[1])
        && (0..=3).contains(&part)
    {
        return Some((arguments[0].clone(), part as i32));
    }
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &expression.kind
        && let Some(lane) = component_lane_index(&key.name)
    {
        return Some(((**receiver).clone(), lane));
    }
    None
}

/// C# `ComponentLaneIndex`（2658–2665）。
fn component_lane_index(name: &str) -> Option<i32> {
    match name {
        "x" | "r" => Some(0),
        "y" | "g" => Some(1),
        "z" | "b" => Some(2),
        "w" | "a" => Some(3),
        _ => None,
    }
}

/// C# `IsUnwrittenHighLane`（2671–2738）。
fn is_unwritten_high_lane(
    lane: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: &DefinitionsMap,
    depth: i32,
) -> bool {
    if depth > 4 {
        return false;
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &lane.kind
    else {
        return false;
    };
    if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
        return false;
    }
    let Some(part) = SemanticConstants::try_int64(&arguments[1]) else {
        return false;
    };
    if part < 2 {
        return false;
    }
    let mut written: HashMap<i64, SemanticExpression> = HashMap::new();
    let seed = collect_inserted_lanes(&arguments[0], &mut written, Some(definitions));
    if written.contains_key(&part) {
        return false;
    }
    // 底座若已被收成构造，看那一路实参本身，不看声明槽数。
    if let SemanticExpressionKind::NewObject {
        arguments: packed_args,
        ..
    } = &seed.kind
    {
        if part >= packed_args.len() as i64 {
            return true;
        }
        let nested =
            SemanticDefinitions::deref(&Arc::new(packed_args[part as usize].clone()), definitions);
        if HfaValuePacking::is_placeholder_component(&nested) {
            let mut written_scalars = 0;
            for prefix in 0..(part as usize).min(packed_args.len()) {
                let prefix_derefed =
                    SemanticDefinitions::deref(&Arc::new(packed_args[prefix].clone()), definitions);
                if !HfaValuePacking::is_placeholder_component(&prefix_derefed) {
                    written_scalars += 1;
                }
            }
            return written_scalars < part as i32;
        }
        return is_unwritten_high_lane(&nested, abi, locals, definitions, depth + 1);
    }
    if HfaValuePacking::homogeneous_count(&type_of(&seed, locals), abi) > part as i32 {
        return false;
    }
    !written.is_empty() || is_zero_seed(&seed)
}

/// C# `DivisionDivisor`（2740–2743）。
fn division_divisor(expression: &SemanticExpression) -> Option<SemanticExpression> {
    if let SemanticExpressionKind::Binary {
        operator, right, ..
    } = &expression.kind
        && matches!(operator.as_ref(), "/" | "/f")
    {
        return Some((**right).clone());
    }
    None
}

/// C# `TrySiblingScalarDivide`（2745–2774）。
fn try_sibling_scalar_divide(
    block: &SemanticBlock,
    predecessors: &HashMap<i32, Vec<i32>>,
    method: &SemanticMethod,
    divisor: &SemanticExpression,
    lane0: &SemanticExpression,
    lane1: &SemanticExpression,
    definitions: &DefinitionsMap,
) -> Option<SemanticExpression> {
    let mut scope: Vec<SemanticBlock> = vec![block.clone()];
    if let Some(sources) = predecessors.get(&block.id) {
        for source in sources {
            if let Some(predecessor) = method.blocks.iter().find(|b| b.id == *source) {
                scope.push(predecessor.clone());
            }
        }
    }
    let mut found: Vec<SemanticExpression> = Vec::new();
    for candidate in &scope {
        consider_divides(
            candidate,
            divisor,
            lane0,
            lane1,
            definitions,
            &scope,
            &mut found,
        );
    }
    if found.len() == 1 {
        Some(found[0].clone())
    } else {
        None
    }
}

/// C# `ConsiderDivides`（2776–2801）。
fn consider_divides(
    block: &SemanticBlock,
    divisor: &SemanticExpression,
    lane0: &SemanticExpression,
    lane1: &SemanticExpression,
    definitions: &DefinitionsMap,
    scope: &[SemanticBlock],
    found: &mut Vec<SemanticExpression>,
) {
    for statement in block.statements.iter() {
        let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
            continue;
        };
        let SemanticExpressionKind::Binary {
            operator, right, ..
        } = &value.kind
        else {
            continue;
        };
        if !matches!(operator.as_ref(), "/" | "/f") {
            continue;
        }
        let binary = (**value).clone();
        if !same_divisor(right, divisor, definitions, scope)
            || binary == *lane0
            || binary == *lane1
            || found.iter().any(|existing| *existing == binary)
        {
            continue;
        }
        found.push(binary);
    }
}

/// C# `SameDivisor`（2807–2819）。
fn same_divisor(
    left: &SemanticExpression,
    right: &SemanticExpression,
    definitions: &DefinitionsMap,
    scope: &[SemanticBlock],
) -> bool {
    let canonical_left = canonical_divisor(left, definitions, scope);
    let canonical_right = canonical_divisor(right, definitions, scope);
    if let SemanticExpressionKind::Local { id: left_id, .. } = &canonical_left.kind
        && let SemanticExpressionKind::Local { id: right_id, .. } = &canonical_right.kind
    {
        return left_id == right_id;
    }
    canonical_left == canonical_right
}

/// C# `ScopedDefinition`（2825–2855）。
fn scoped_definition(
    id: i32,
    scope: &[SemanticBlock],
    definitions: &DefinitionsMap,
) -> Option<SemanticExpression> {
    let mut found: Option<SemanticExpression> = None;
    for block in scope {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                continue;
            };
            if *target_id != id {
                continue;
            }
            if let Some(existing) = &found
                && *existing != **value
            {
                return definitions.get(&id).map(|defined| (**defined).clone());
            }
            found = Some((**value).clone());
        }
    }
    found.or_else(|| definitions.get(&id).map(|defined| (**defined).clone()))
}

/// C# `CanonicalDivisor`（2857–2904）。
fn canonical_divisor(
    expression: &SemanticExpression,
    definitions: &DefinitionsMap,
    scope: &[SemanticBlock],
) -> SemanticExpression {
    let mut current = expression.clone();
    let mut seen: HashSet<i32> = HashSet::new();
    for _depth in 0..6 {
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && seen.insert(*id)
            && let Some(defined) = scoped_definition(*id, scope, definitions)
            && (matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup" | "load.compound_part"))
                || matches!(defined.kind, SemanticExpressionKind::Local { .. }))
        {
            current = defined;
            continue;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup")
            && arguments.len() == 1
        {
            current = arguments[0].clone();
            continue;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(0)
        {
            current = arguments[0].clone();
            continue;
        }
        break;
    }
    current
}

/// C# `IsNullableKey`（2906–2907）。
fn is_nullable_key(key: &TypeKey) -> bool {
    matches!(key.name.as_ref(), "Nullable`1" | "Nullable")
}

// ---------------------------------------------------------------------------
// Rewrite* 表达式改写簇（C# 4174–7811）。
// NOTE(port): C# `RewriteAll` 的 `expectedTypes` 为 `ImmutableArray<TypeConstraint>`
// （`default` = 无）；Rust 以 `&[TypeConstraint]` 表达，空切片即无期望类型。
// `Rewrite` 的 `expected` 为 `Option<&TypeConstraint>`，与 C# 的 `TypeConstraint?` 对应。
// ---------------------------------------------------------------------------

/// C# `RewriteStatement`（4174–4267）。
fn rewrite_statement(
    statement: &SemanticStatement,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    return_type: &TypeConstraint,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    state: &ConstructedState,
) -> Option<SemanticStatement> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            let mut new_target = rewrite_constructed_expr(
                target,
                abi,
                locals,
                state,
                None,
                parts,
                definitions,
                0,
                false,
            );
            let mut new_value = rewrite_constructed_expr(
                value,
                abi,
                locals,
                state,
                Some(&new_target.ty),
                parts,
                definitions,
                0,
                false,
            );
            // `str s` / 字段是 float 时，机器只用 ext 结果的 lane 0。
            if matches!(&new_target.ty, TypeConstraint::Float { width, .. } if *width <= 32)
                && let Some(defs) = definitions
            {
                let defined = SemanticDefinitions::deref(&new_value, defs);
                let lane = scalarize_vector_operand(&defined, abi, locals, parts, defs);
                if lane != *defined {
                    new_value = Arc::new(lane);
                }
            }

            if let SemanticExpressionKind::Local { id, .. } = &new_target.kind
                && state.lost_zero_lanes().contains(id)
                && is_lost_homogeneous_seed(value, definitions)
            {
                new_value = Arc::new(HfaValuePacking::zero(
                    &float_lane_type(target, locals, &statement.evidence),
                    &statement.evidence,
                ));
            }
            if matches!(&new_value.ty, TypeConstraint::Float { width, .. } if *width <= 32)
                && matches!(&new_target.kind, SemanticExpressionKind::Local { .. })
                && matches!(&new_target.ty, TypeConstraint::Float { width, .. } if *width > 32)
                && !matches!(&new_value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "load.compound" | "load.unknown"))
                && WideAccessEvidence::read(&new_value.evidence).is_none_or(|(width, _)| width <= 4)
            {
                new_target = Arc::new(SemanticExpression {
                    kind: new_target.kind.clone(),
                    ty: new_value.ty.clone(),
                    evidence: new_target.evidence.clone(),
                });
            }

            // 标量写进内存里的 HFA：只写 lane 0 那几个字节，别的分量不动。
            if matches!(
                new_target.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            ) && let TypeConstraint::ManagedValue {
                ty: memory_type, ..
            } = &new_target.ty
                && HfaValuePacking::homogeneous_count(&new_target.ty, abi) > 1
                && !HfaValuePacking::is_packed_value_with_abi(&new_value, &new_target.ty, abi)
                && !matches!(new_value.kind, SemanticExpressionKind::Constant { .. })
                && is_first_lane_scalar(&new_value, locals)
                && let Some(leading) = parts.and_then(|parts| {
                    parts.find_instance_field_by_layout_index(memory_type, 0, Some(memory_type))
                })
                && matches!(leading.ty, TypeConstraint::Float { .. })
            {
                new_target = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: leading.key.clone(),
                        receiver: Some(new_target.clone()),
                        is_static: false,
                    },
                    ty: leading.ty.clone(),
                    evidence: statement.evidence.clone(),
                });
            }

            if let Some(splat) = try_splat_scalar_store(
                &new_target,
                &new_value,
                abi,
                &statement.evidence,
                Some(locals),
                Some(state.doubled_splat_locals()),
            ) {
                new_value = splat;
            } else if let Some(first_lane) = try_first_lane_scalar_store(
                &new_target,
                &new_value,
                abi,
                locals,
                &statement.evidence,
            ) {
                new_value = first_lane;
            } else if let Some(retyped) = try_retype_homogeneous_construction(
                &new_target,
                &new_value,
                abi,
                &statement.evidence,
            ) {
                new_value = retyped;
            }

            if Arc::ptr_eq(&new_target, target) && Arc::ptr_eq(&new_value, value) {
                None
            } else {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: new_target,
                        value: new_value,
                    },
                    evidence: statement.evidence.clone(),
                })
            }
        }
        SemanticStatementKind::Expression { value } => {
            let rewritten = rewrite_constructed_expr(
                value,
                abi,
                locals,
                state,
                None,
                parts,
                definitions,
                0,
                false,
            );
            if Arc::ptr_eq(&rewritten, value) {
                None
            } else {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Expression { value: rewritten },
                    evidence: statement.evidence.clone(),
                })
            }
        }
        SemanticStatementKind::Return {
            value: Some(returned),
        } => {
            let next = rewrite_constructed_expr(
                returned,
                abi,
                locals,
                state,
                Some(return_type),
                parts,
                definitions,
                0,
                false,
            );
            if Arc::ptr_eq(&next, returned) {
                None
            } else {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Return { value: Some(next) },
                    evidence: statement.evidence.clone(),
                })
            }
        }
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => {
            let rewritten = rewrite_constructed_expr(
                condition,
                abi,
                locals,
                state,
                None,
                parts,
                definitions,
                0,
                false,
            );
            if Arc::ptr_eq(&rewritten, condition) {
                None
            } else {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::ConditionalBranch {
                        condition: rewritten,
                        true_block: *true_block,
                        false_block: *false_block,
                    },
                    evidence: statement.evidence.clone(),
                })
            }
        }
        SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } => {
            let rewritten =
                rewrite_all_constructed(arguments, abi, locals, state, &[], parts, definitions, 0);
            if rewritten[..] == arguments[..] {
                None
            } else {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::StoreIntrinsic {
                        name: name.clone(),
                        arguments: rewritten,
                        access_width: *access_width,
                        value_count: *value_count,
                        zero_from: *zero_from,
                    },
                    evidence: statement.evidence.clone(),
                })
            }
        }
        _ => None,
    }
}

/// C# `RewriteAll`（4269–4301）。
fn rewrite_all_constructed(
    arguments: &[SemanticExpression],
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    state: &ConstructedState,
    expected_types: &[TypeConstraint],
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    rewrite_depth: i32,
) -> Arc<[SemanticExpression]> {
    if arguments.is_empty() {
        return Arc::from(Vec::<SemanticExpression>::new());
    }
    let mut builder: Option<Vec<SemanticExpression>> = None;
    for (index, argument) in arguments.iter().enumerate() {
        let expected = if !expected_types.is_empty() && index < expected_types.len() {
            Some(&expected_types[index])
        } else {
            None
        };
        let argument_arc = Arc::new(argument.clone());
        let next = rewrite_constructed_expr(
            &argument_arc,
            abi,
            locals,
            state,
            expected,
            parts,
            definitions,
            rewrite_depth,
            false,
        );
        if Arc::ptr_eq(&next, &argument_arc) {
            continue;
        }
        builder.get_or_insert_with(|| arguments.to_vec())[index] = (*next).clone();
    }
    match builder {
        Some(builder) => Arc::from(builder),
        None => Arc::from(arguments.to_vec()),
    }
}

/// C# `Rewrite`（4303–4351）。`expression` 取 `Arc` 以对应 C# 的引用相等回退。
fn rewrite_constructed_expr(
    expression_arc: &Arc<SemanticExpression>,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    state: &ConstructedState,
    expected: Option<&TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    rewrite_depth: i32,
    is_binary_operand: bool,
) -> Arc<SemanticExpression> {
    // insert.compound_part ↔ 加减互相生成时，剥 lane 再 Rewrite 会绕回去。
    if rewrite_depth > 64 {
        return expression_arc.clone();
    }
    let next_depth = rewrite_depth + 1;
    let expression = &**expression_arc;
    let current: Arc<SemanticExpression> = match &expression.kind {
        SemanticExpressionKind::Local { .. } => retype_local(expression, locals),
        SemanticExpressionKind::Constant { .. } => Arc::new(narrow_constant(expression, expected)),
        SemanticExpressionKind::Call { .. } => rewrite_call_constructed(
            expression,
            abi,
            locals,
            parts,
            definitions,
            expected,
            state,
            next_depth,
        ),
        SemanticExpressionKind::RuntimeIntrinsic { .. } => rewrite_intrinsic_constructed(
            expression,
            abi,
            locals,
            expected,
            parts,
            definitions,
            state,
            next_depth,
        ),
        SemanticExpressionKind::NewObject { .. } => rewrite_new_object_constructed(
            expression,
            abi,
            locals,
            parts,
            definitions,
            state,
            next_depth,
        ),
        SemanticExpressionKind::Binary { .. } => rewrite_binary_constructed(
            expression,
            abi,
            locals,
            expected,
            parts,
            definitions,
            state,
            next_depth,
        ),
        SemanticExpressionKind::Field { .. } => rewrite_field_constructed(
            expression,
            abi,
            locals,
            parts,
            definitions,
            state,
            next_depth,
        ),
        SemanticExpressionKind::Lambda { .. } => Arc::new(rewrite_lambda_constructed(
            expression,
            abi,
            locals,
            parts,
            definitions,
            state,
        )),
        SemanticExpressionKind::Unary { operand, .. } => {
            let rewritten_operand = rewrite_constructed_expr(
                operand,
                abi,
                locals,
                state,
                None,
                parts,
                definitions,
                next_depth,
                false,
            );
            if Arc::ptr_eq(&rewritten_operand, operand) {
                expression_arc.clone()
            } else {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: match &expression.kind {
                            SemanticExpressionKind::Unary { operator, .. } => operator.clone(),
                            _ => unreachable!(),
                        },
                        operand: rewritten_operand,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
        }
        _ => expression_arc.clone(),
    };

    // 运算的操作数位置上，成对读的令牌不是向量（见 TryLiftFirstLane）。
    if let Some(expected_ty) = expected
        && HfaValuePacking::homogeneous_count(expected_ty, abi) > 1
        && let Some(lifted) = try_lift_first_lane(&current, definitions, Some(expected_ty), abi)
        && !(is_binary_operand && matches!(lifted.ty, TypeConstraint::ManagedReference { .. }))
    {
        return Arc::new(lifted);
    }

    Arc::new(peel_if_scalar_expected(
        &current, expected, abi, locals, parts,
    ))
}

/// C# `RewriteNewObject`（4361–4402）。
fn rewrite_new_object_constructed(
    expression: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    state: &ConstructedState,
    rewrite_depth: i32,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        parameter_types,
        members,
        collection_items,
    } = &expression.kind
    else {
        return Arc::new(expression.clone());
    };
    // 引用类型的 new 是一次真分配：只改写实参。
    if matches!(expression.ty, TypeConstraint::ManagedReference { .. }) {
        let rewritten = rewrite_all_constructed(
            arguments,
            abi,
            locals,
            state,
            &[],
            parts,
            definitions,
            rewrite_depth,
        );
        if rewritten[..] == arguments[..] {
            return Arc::new(expression.clone());
        }
        return Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: object_type.clone(),
                arguments: rewritten,
                parameter_types: parameter_types.clone(),
                members: members.clone(),
                collection_items: collection_items.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        });
    }

    let rewritten_args = rewrite_all_constructed(
        arguments,
        abi,
        locals,
        state,
        &[],
        parts,
        definitions,
        rewrite_depth,
    );
    // C# `parts as IInstanceFieldLookup`。
    let mut new_arguments = HfaValuePacking::peel_leading_homogeneous_argument(
        &rewritten_args,
        instance_fields_of(parts),
        parts,
    );
    let constructed = if matches!(expression.ty, TypeConstraint::ManagedValue { .. }) {
        expression.ty.clone()
    } else {
        TypeConstraint::ManagedValue {
            ty: object_type.clone(),
            evidence: expression.evidence.clone(),
        }
    };
    if abi.is_some() && HfaValuePacking::homogeneous_count(&constructed, abi) > 1 {
        new_arguments = narrow_homogeneous_arguments(&new_arguments);
    }

    let mut next = if new_arguments[..] == arguments[..] {
        expression.clone()
    } else {
        SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: object_type.clone(),
                arguments: new_arguments.clone(),
                parameter_types: parameter_types.clone(),
                members: members.clone(),
                collection_items: collection_items.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }
    };
    if let Some(filled) = try_fill_lost_homogeneous_lane(&next, parts, definitions) {
        next = filled;
    }
    let simplified = simplify_constructed(&next, abi, definitions, parts, Some(state));
    if !matches!(simplified.kind, SemanticExpressionKind::NewObject { .. }) {
        return Arc::new(simplified);
    }
    Arc::new(try_share_missing_lane_factor(&simplified).unwrap_or(simplified))
}

/// C# `TryFillLostHomogeneousLane`（4409–4468）。
fn try_fill_lost_homogeneous_lane(
    created: &SemanticExpression,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        parameter_types,
        members,
        collection_items,
    } = &created.kind
    else {
        return None;
    };
    if !(2..=4).contains(&arguments.len()) {
        return None;
    }
    let mut lost: Option<usize> = None;
    let mut receiver: Option<SemanticExpression> = None;
    for (index, argument) in arguments.iter().enumerate() {
        if lost_load_count(argument, definitions, &mut HashSet::new(), 0) == 1 {
            if lost.is_some() {
                return None;
            }
            lost = Some(index);
            continue;
        }
        let Some(aggregate) = try_peel_lane_receiver(argument, index as i32, definitions) else {
            return None;
        };
        match &receiver {
            None => receiver = Some(aggregate),
            Some(existing) if same_source_expr(existing, &aggregate) => {}
            Some(_) => return None,
        }
    }
    let lost_index = lost?;
    let receiver = receiver?;
    let component = lost_lane_field(object_type, lost_index as i32, parts, &created.evidence)?;
    let replacement = SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key: component.key.clone(),
            receiver: Some(Arc::new(receiver)),
            is_static: false,
        },
        ty: component.ty.clone(),
        evidence: created.evidence.clone(),
    };
    let filled = replace_lost_load(&arguments[lost_index], &replacement, definitions)?;
    let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
    new_arguments[lost_index] = filled;
    Some(SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: object_type.clone(),
            arguments: Arc::from(new_arguments),
            parameter_types: parameter_types.clone(),
            members: members.clone(),
            collection_items: collection_items.clone(),
        },
        ty: created.ty.clone(),
        evidence: created.evidence.clone(),
    })
}

/// C# `LostLaneField`（4470–4494）。
fn lost_lane_field(
    owner: &TypeKey,
    index: i32,
    parts: Option<&dyn IValueTypePartLookup>,
    evidence: &EvidenceSet,
) -> Option<InstanceFieldBinding> {
    if let Some(bound) =
        parts.and_then(|parts| parts.find_instance_field_by_layout_index(owner, index, Some(owner)))
    {
        return Some(bound);
    }
    let name = match index {
        0 => "x",
        1 => "y",
        2 => "z",
        3 => "w",
        _ => return None,
    };
    Some(InstanceFieldBinding {
        key: FieldKey::new(owner.clone(), name),
        ty: TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        },
    })
}

/// C# `TryPeelLaneReceiver`（4496–4511）。
fn try_peel_lane_receiver(
    expression: &SemanticExpression,
    index: i32,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    if let Some(aggregate) = try_lane_aggregate(expression, index, definitions) {
        return Some(aggregate);
    }
    let current = deep_lane(expression, definitions);
    if let SemanticExpressionKind::Binary { left, right, .. } = &current.kind {
        return try_lane_aggregate(left, index, definitions)
            .or_else(|| try_lane_aggregate(right, index, definitions));
    }
    None
}

/// C# `DeepLane`（4513–4530）。
fn deep_lane(
    expression: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> SemanticExpression {
    let mut current = expression.clone();
    for _depth in 0..8 {
        let next = lane_argument(&current, definitions);
        if next == current {
            break;
        }
        current = next;
    }
    current
}

/// C# `LostLoadCount`（4532–4567）。
fn lost_load_count(
    expression: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
    visiting: &mut HashSet<i32>,
    depth: i32,
) -> i32 {
    if depth > 64 {
        return 0;
    }
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && !visiting.insert(*id)
    {
        return 0;
    }
    let current = deep_lane(expression, definitions);
    if is_lost_unknown_load(&current, definitions) {
        return 1;
    }
    match &current.kind {
        SemanticExpressionKind::Binary { left, right, .. } => {
            lost_load_count(left, definitions, visiting, depth + 1)
                + lost_load_count(right, definitions, visiting, depth + 1)
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            lost_load_count(operand, definitions, visiting, depth + 1)
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
            .iter()
            .map(|argument| lost_load_count(argument, definitions, visiting, depth + 1))
            .sum(),
        _ => 0,
    }
}

/// C# `IsLostUnknownLoad`（4569–4590）。
fn is_lost_unknown_load(
    expression: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> bool {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return false;
    };
    if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() < 2 {
        return false;
    }
    let Some(offset) = SemanticConstants::try_int64(&arguments[1]) else {
        return false;
    };
    if !(1..=4096).contains(&offset) {
        return false;
    }
    let basis = deep_lane(&arguments[0], definitions);
    FramePointerAddressFolding::is_zero_like_base(&basis)
        || matches!(&basis.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::Null | ConstValue::I32(0) | ConstValue::I64(0) | ConstValue::U64(0) | ConstValue::U32(0)))
        || (matches!(&basis.kind, SemanticExpressionKind::Local { .. })
            && definitions.is_some_and(|defs| {
                !matches!(&basis.kind, SemanticExpressionKind::Local { id, .. } if defs.contains_key(id))
            }))
}

/// C# `ReplaceLostLoad`（4592–4635）。
fn replace_lost_load(
    expression: &SemanticExpression,
    replacement: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let current = deep_lane(expression, definitions);
    if is_lost_unknown_load(&current, definitions) {
        return Some(replacement.clone());
    }
    match &current.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            let left_count = lost_load_count(left, definitions, &mut HashSet::new(), 0);
            let right_count = lost_load_count(right, definitions, &mut HashSet::new(), 0);
            if left_count == 1 && right_count == 0 {
                let new_left = replace_lost_load(left, replacement, definitions)
                    .unwrap_or_else(|| (**left).clone());
                return Some(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: Arc::new(new_left),
                        right: right.clone(),
                    },
                    ty: current.ty.clone(),
                    evidence: current.evidence.clone(),
                });
            }
            if right_count == 1 && left_count == 0 {
                let new_right = replace_lost_load(right, replacement, definitions)
                    .unwrap_or_else(|| (**right).clone());
                return Some(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: left.clone(),
                        right: Arc::new(new_right),
                    },
                    ty: current.ty.clone(),
                    evidence: current.evidence.clone(),
                });
            }
            None
        }
        SemanticExpressionKind::Unary { operator, operand }
            if lost_load_count(operand, definitions, &mut HashSet::new(), 0) == 1 =>
        {
            let new_operand = replace_lost_load(operand, replacement, definitions)
                .unwrap_or_else(|| (**operand).clone());
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Arc::new(new_operand),
                },
                ty: current.ty.clone(),
                evidence: current.evidence.clone(),
            })
        }
        _ => None,
    }
}

/// C# `RewriteField`（4833–4872）。
fn rewrite_field_constructed(
    field: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    state: &ConstructedState,
    rewrite_depth: i32,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Field { receiver, .. } = &field.kind else {
        return Arc::new(field.clone());
    };
    let Some(receiver) = receiver else {
        return Arc::new(field.clone());
    };
    let rewritten_receiver = rewrite_constructed_expr(
        receiver,
        abi,
        locals,
        state,
        None,
        parts,
        definitions,
        rewrite_depth,
        false,
    );
    if let Some(lane) = try_lane_of_constructed(&rewritten_receiver, field, parts) {
        return rewrite_constructed_expr(
            &Arc::new(lane),
            abi,
            locals,
            state,
            Some(&field.ty),
            parts,
            definitions,
            rewrite_depth,
            false,
        );
    }
    if let Some(scalar) = try_lane_of_scalar(&rewritten_receiver, field, locals) {
        return Arc::new(scalar);
    }
    if let Some(realigned) = try_realign_component_binary(&rewritten_receiver, field) {
        return rewrite_constructed_expr(
            &Arc::new(realigned),
            abi,
            locals,
            state,
            Some(&field.ty),
            parts,
            definitions,
            rewrite_depth,
            false,
        );
    }
    if let Some(permuted) =
        try_lane_of_permute(&rewritten_receiver, field, locals, definitions, state)
    {
        return rewrite_constructed_expr(
            &Arc::new(permuted),
            abi,
            locals,
            state,
            Some(&field.ty),
            parts,
            definitions,
            rewrite_depth,
            false,
        );
    }
    if Arc::ptr_eq(&rewritten_receiver, receiver) {
        Arc::new(field.clone())
    } else {
        Arc::new(reproject_field_receiver(field, &rewritten_receiver, parts))
    }
}

/// C# `TryHomogeneousWordShift`（4960–5055）。
fn try_homogeneous_word_shift(
    binary: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return None;
    };
    if !matches!(
        operator.as_ref(),
        ">>u" | ">>" | "lsr" | "ushr" | "logical_shift_right"
    ) {
        return None;
    }
    let bits = SemanticConstants::try_int64(right)?;
    if !matches!(bits, 32 | 64 | 96) {
        return None;
    }
    let TypeConstraint::ManagedValue { ty: owner, .. } = type_of(left, locals) else {
        return None;
    };
    let byte_offset = (bits / 8) as i32;
    let host = left;
    // C# `parts is IInstanceFieldLookup lookup`：精确字段分支。
    if let Some(lookup) = instance_fields_of(parts)
        && let Some(exact) = lookup.find_instance_field(&owner, byte_offset as i64, None)
        && is_word_lane_type(&exact.ty)
    {
        return Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: exact.key.clone(),
                receiver: Some(host.clone()),
                is_static: false,
            },
            ty: exact.ty.clone(),
            evidence: binary.evidence.clone(),
        });
    }
    // C# 包围字段分支：位移落在嵌套值类型的首字段上。
    if let Some(enclosing_lookup) = instance_fields_of(parts)
        && let Some(enclosing) =
            enclosing_lookup.find_instance_field(&owner, byte_offset as i64, None)
        && let TypeConstraint::ManagedValue { ty: nested, .. } = &enclosing.ty
        && let Some(first) = parts.and_then(|parts| {
            parts.find_instance_field_by_layout_index(nested, 0, Some(nested))
        })
        && is_word_lane_type(&first.ty)
    {
        let outer = SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: enclosing.key.clone(),
                receiver: Some(host.clone()),
                is_static: false,
            },
            ty: enclosing.ty.clone(),
            evidence: binary.evidence.clone(),
        };
        // 移出来的是一格 32 位。首字段更窄、嵌套值本身正好 4 字节（Range { short lower, higher }）
        // 时这 4 个字节整颗就是它。
        if lane_bytes_of(&first.ty) != Some(4)
            && enclosing_lookup.unboxed_instance_size(nested, None) == Some(4)
        {
            return Some(outer);
        }
        return Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: first.key.clone(),
                receiver: Some(Arc::new(outer)),
                is_static: false,
            },
            ty: first.ty.clone(),
            evidence: binary.evidence.clone(),
        });
    }
    if HfaValuePacking::homogeneous_count(
        &TypeConstraint::ManagedValue {
            ty: owner.clone(),
            evidence: binary.evidence.clone(),
        },
        abi,
    ) > 1
        && let Some(lane) = parts.and_then(|parts| {
            parts.find_instance_field_by_layout_index(&owner, byte_offset / 4, Some(&owner))
        })
        && is_word_lane_type(&lane.ty)
    {
        return Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: lane.key.clone(),
                receiver: Some(left.clone()),
                is_static: false,
            },
            ty: lane.ty.clone(),
            evidence: binary.evidence.clone(),
        });
    }
    if is_nullable_key(&owner) && owner.generic_arguments.len() == 1 && byte_offset >= 4 {
        let inner = owner.generic_arguments[0].clone();
        let inner_type = TypeConstraint::ManagedValue {
            ty: inner.clone(),
            evidence: binary.evidence.clone(),
        };
        if HfaValuePacking::homogeneous_count(&inner_type, abi) > 1
            && let Some(inner_lane) = parts.and_then(|parts| {
                parts.find_instance_field_by_layout_index(
                    &inner,
                    (byte_offset - 4) / 4,
                    Some(&inner),
                )
            })
            && is_word_lane_type(&inner_lane.ty)
        {
            let value = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: FieldKey::new(owner.clone(), "Value"),
                    receiver: Some(left.clone()),
                    is_static: false,
                },
                ty: inner_type,
                evidence: binary.evidence.clone(),
            };
            return Some(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: inner_lane.key.clone(),
                    receiver: Some(Arc::new(value)),
                    is_static: false,
                },
                ty: inner_lane.ty.clone(),
                evidence: binary.evidence.clone(),
            });
        }
    }
    None
}

/// C# `IsWordLaneType`（5057–5059）。
fn is_word_lane_type(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::Float { width, .. } if *width <= 32)
        || matches!(ty, TypeConstraint::Integer { width, .. } if *width <= 32)
}

/// C# `TryFloatZeroIdentity`（5064–5087）。
fn try_float_zero_identity(
    binary: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "+" | "+f" | "-" | "-f") {
        return None;
    }
    if !is_float_constraint(&type_of(binary, locals))
        && !is_float_constraint(&type_of(left, locals))
        && !is_float_constraint(&type_of(right, locals))
    {
        return None;
    }
    if is_float_zero(right) {
        return Some((**left).clone());
    }
    if matches!(operator.as_ref(), "+" | "+f") && is_float_zero(left) {
        return Some((**right).clone());
    }
    None
}

/// C# `IsFloatZero`（5089–5096）。
fn is_float_zero(expression: &SemanticExpression) -> bool {
    if let SemanticExpressionKind::Constant { value, .. } = &expression.kind {
        return match value {
            ConstValue::I32(0)
            | ConstValue::I64(0)
            | ConstValue::U64(0)
            | ConstValue::F32(0.0)
            | ConstValue::F64(0.0) => true,
            ConstValue::F32(v) => *v == 0.0,
            ConstValue::F64(v) => *v == 0.0,
            _ => false,
        };
    }
    false
}

/// C# `TryLaneOfConstructed`（5560–5576）。
fn try_lane_of_constructed(
    receiver: &SemanticExpression,
    field: &SemanticExpression,
    parts: Option<&dyn IValueTypePartLookup>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        ..
    } = &receiver.kind
    else {
        return None;
    };
    let SemanticExpressionKind::Field { key, .. } = &field.kind else {
        return None;
    };
    if arguments.is_empty() || !TypeKey::same_definition(object_type, &key.declaring_type) {
        return None;
    }
    let index = lane_index_of(key, parts)?;
    if index < 0 || index as usize >= arguments.len() {
        return None;
    }
    Some(arguments[index as usize].clone())
}

/// C# `LaneIndex`（5578–5602）。
fn lane_index_of(key: &FieldKey, parts: Option<&dyn IValueTypePartLookup>) -> Option<i32> {
    if let Some(parts) = parts {
        for index in 0..8 {
            if let Some(bound) = parts.find_instance_field_by_layout_index(
                &key.declaring_type,
                index,
                Some(&key.declaring_type),
            ) && bound.key.name == key.name
            {
                return Some(index);
            }
        }
    }
    match key.name.as_ref() {
        "x" | "r" => Some(0),
        "y" | "g" => Some(1),
        "z" | "b" => Some(2),
        "w" | "a" => Some(3),
        _ => None,
    }
}

/// C# `RewriteCall`（5604–5650）。
fn rewrite_call_constructed(
    call: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    expected: Option<&TypeConstraint>,
    state: &ConstructedState,
    rewrite_depth: i32,
) -> Arc<SemanticExpression> {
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
        generic_arguments_proven,
        instance_value_return,
        usage_instance,
        receiver_read,
        limited_argument,
        is_fully_shared_callee,
        shared_generic_pointer_param_mask,
    } = &call.kind
    else {
        return Arc::new(call.clone());
    };
    let rewritten_receiver = receiver.as_ref().map(|value| {
        rewrite_constructed_expr(
            value,
            abi,
            locals,
            state,
            None,
            parts,
            definitions,
            rewrite_depth,
            false,
        )
    });
    let packed_owned: TypeConstraint;
    let packed: &TypeConstraint = match expected {
        Some(expected) => expected,
        None => {
            packed_owned = call.ty.clone();
            &packed_owned
        }
    };
    let argument_types_owned: Vec<TypeConstraint>;
    let argument_types: &[TypeConstraint] = if !has_float_math_signature(call, abi) {
        parameter_types
    } else if display_name.as_ref() == "Pow" && HfaValuePacking::homogeneous_count(packed, abi) > 1
    {
        argument_types_owned = pow_argument_types(call, packed);
        &argument_types_owned
    } else if is_lane_wise_float(call) && HfaValuePacking::homogeneous_count(packed, abi) > 1 {
        argument_types_owned = lane_wise_argument_types(call, packed);
        &argument_types_owned
    } else if is_lane_wise_float(call)
        || is_scalar_math_f(method.as_ref().map(|m| &m.declaring_type), display_name)
        || display_name.as_ref() == "Pow"
    {
        argument_types_owned = vec![
            TypeConstraint::Float {
                width: 32,
                evidence: call.evidence.clone(),
            };
            arguments.len()
        ];
        &argument_types_owned
    } else {
        parameter_types
    };
    let rewritten_arguments = rewrite_all_constructed(
        arguments,
        abi,
        locals,
        state,
        argument_types,
        parts,
        definitions,
        rewrite_depth,
    );
    let mut next = SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: method.clone(),
            display_name: display_name.clone(),
            receiver: rewritten_receiver.clone(),
            arguments: rewritten_arguments.clone(),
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
    };
    if is_lane_wise_float(&next)
        && !rewritten_arguments.is_empty()
        && HfaValuePacking::homogeneous_count(&type_of(&rewritten_arguments[0], locals), abi) > 1
    {
        next.ty = type_of(&rewritten_arguments[0], locals);
    }
    Arc::new(retype_scalar_math_f(&next, locals))
}

/// C# `RetypeScalarMathF`（5666–5676）。
fn retype_scalar_math_f(
    call: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> SemanticExpression {
    let Some(ty) = scalar_math_f_type(call, locals) else {
        return call.clone();
    };
    if type_constraint_shape_same(&ty, &call.ty) {
        return call.clone();
    }
    SemanticExpression {
        kind: call.kind.clone(),
        ty,
        evidence: call.evidence.clone(),
    }
}

/// C# `HasFloatMathSignature`（5684–5686）。
fn has_float_math_signature(
    call: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> bool {
    let SemanticExpressionKind::Call {
        parameter_types, ..
    } = &call.kind
    else {
        return false;
    };
    parameter_types.is_empty()
        || parameter_types.iter().all(|ty| {
            matches!(ty, TypeConstraint::Float { width: 32, .. })
                || HfaValuePacking::homogeneous_count(ty, abi) > 1
        })
}

/// C# `PowArgumentTypes`（5700–5722）。
fn pow_argument_types(call: &SemanticExpression, packed: &TypeConstraint) -> Vec<TypeConstraint> {
    let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
        return Vec::new();
    };
    if arguments.is_empty() {
        return Vec::new();
    }
    let scalar = TypeConstraint::Float {
        width: 32,
        evidence: call.evidence.clone(),
    };
    let mut types = vec![scalar; arguments.len()];
    if types.len() >= 2 {
        types[1] = packed.clone();
    }
    types
}

/// C# `LaneWiseArgumentTypes`（5728–5745）。
fn lane_wise_argument_types(
    call: &SemanticExpression,
    packed: &TypeConstraint,
) -> Vec<TypeConstraint> {
    let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
        return Vec::new();
    };
    if arguments.is_empty() {
        return Vec::new();
    }
    let scalar = TypeConstraint::Float {
        width: 32,
        evidence: call.evidence.clone(),
    };
    let mut types = vec![scalar; arguments.len()];
    types[0] = packed.clone();
    types
}

/// C# `RewriteIntrinsic`（5748–5805）。
fn rewrite_intrinsic_constructed(
    intrinsic: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    expected: Option<&TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    state: &ConstructedState,
    rewrite_depth: i32,
) -> Arc<SemanticExpression> {
    if let Some(inserted) = try_peel_inserted_part_constructed(
        intrinsic,
        abi,
        locals,
        expected,
        parts,
        definitions,
        state,
        rewrite_depth,
    ) {
        return Arc::new(inserted);
    }
    if let Some(permuted) = try_peel_permute_part_constructed(
        intrinsic,
        abi,
        locals,
        expected,
        parts,
        definitions,
        state,
        rewrite_depth,
    ) {
        return Arc::new(permuted);
    }
    if let Some(ext_part) = try_peel_ext_part(intrinsic, abi, locals, expected, parts, definitions)
    {
        return Arc::new(ext_part);
    }
    if let Some(nest) = try_fold_complete_insert_nest_constructed(
        intrinsic,
        abi,
        locals,
        parts,
        definitions,
        expected,
        state,
        rewrite_depth,
    ) {
        return Arc::new(nest);
    }
    if let Some(splat) = try_peel_scalar_splat_part(intrinsic, locals, abi, definitions) {
        return rewrite_constructed_expr(
            &Arc::new(splat),
            abi,
            locals,
            state,
            expected,
            parts,
            definitions,
            rewrite_depth,
            false,
        );
    }

    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &intrinsic.kind
    else {
        return Arc::new(intrinsic.clone());
    };
    let mut arm_expected_owned: Option<TypeConstraint> = None;
    let arm_expected: Option<&TypeConstraint> =
        select_arm_expected(intrinsic, expected, abi, &mut arm_expected_owned);
    let rewritten_arguments =
        if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() >= 3 {
            rewrite_select_arguments_constructed(
                arguments,
                abi,
                locals,
                state,
                arm_expected,
                parts,
                definitions,
                rewrite_depth,
            )
        } else {
            rewrite_all_constructed(
                arguments,
                abi,
                locals,
                state,
                &[],
                parts,
                definitions,
                rewrite_depth,
            )
        };
    let mut next = if rewritten_arguments[..] == arguments[..] {
        intrinsic.clone()
    } else {
        SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments: rewritten_arguments,
                access: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { access, .. } => access.clone(),
                    _ => unreachable!(),
                },
                is_slot_address: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        is_slot_address, ..
                    } => *is_slot_address,
                    _ => unreachable!(),
                },
                access_width: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } => *access_width,
                    _ => unreachable!(),
                },
                structure_return: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        structure_return, ..
                    } => structure_return.clone(),
                    _ => unreachable!(),
                },
                calls_resolved_method: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        calls_resolved_method,
                        ..
                    } => *calls_resolved_method,
                    _ => unreachable!(),
                },
                float_registers: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        float_registers, ..
                    } => float_registers.clone(),
                    _ => unreachable!(),
                },
                argument_registers: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        argument_registers, ..
                    } => argument_registers.clone(),
                    _ => unreachable!(),
                },
                usage_method: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { usage_method, .. } => {
                        usage_method.clone()
                    }
                    _ => unreachable!(),
                },
                usage_field: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { usage_field, .. } => {
                        usage_field.clone()
                    }
                    _ => unreachable!(),
                },
            },
            ty: intrinsic.ty.clone(),
            evidence: intrinsic.evidence.clone(),
        }
    };
    if let Some(inserted) = try_fold_lane_insert(&next, abi, locals, expected, definitions) {
        return Arc::new(inserted);
    }
    if let Some(lane) = try_packed_lane(
        &next,
        abi,
        locals,
        expected,
        parts,
        definitions,
        instance_fields_of(parts),
    ) {
        return Arc::new(lane);
    }
    if let Some(float_type) = float_select_type(&next, locals)
        && !type_constraint_shape_same(&float_type, &next.ty)
    {
        next.ty = float_type;
    }
    Arc::new(next)
}

/// C# `TryFoldLaneInsert`（5816–5846）。
fn try_fold_lane_insert(
    intrinsic: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    expected: Option<&TypeConstraint>,
    _definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &intrinsic.kind
    else {
        return None;
    };
    if name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
        return None;
    }
    let index = SemanticConstants::try_int64(&arguments[1])?;
    if index < 0 {
        return None;
    }
    let declared = match expected {
        Some(expected_ty) if matches!(expected_ty, TypeConstraint::ManagedValue { .. }) => {
            expected_ty.clone()
        }
        _ => type_of(&arguments[0], locals),
    };
    let count = HfaValuePacking::homogeneous_count(&declared, abi);
    if count <= 1 || index >= count as i64 {
        return None;
    }
    let mut lanes: Vec<SemanticExpression> = vec![];
    for slot in 0..count {
        if slot as i64 == index {
            lanes.push(arguments[2].clone());
        } else {
            lanes.push(SemanticExpression {
                kind: SemanticExpressionKind::Unknown {
                    reason: Arc::from(""),
                    address: None,
                },
                ty: TypeConstraint::Unknown {
                    evidence: intrinsic.evidence.clone(),
                },
                evidence: intrinsic.evidence.clone(),
            });
        }
    }
    HfaValuePacking::try_insert_scalar_lanes(
        &arguments[0],
        &lanes,
        &declared,
        abi,
        &intrinsic.evidence,
        false,
    )
    .map(|packed| (*packed).clone())
}

/// C# `TryFoldCompleteInsertNest`（5852–5946）。
#[allow(clippy::too_many_arguments)]
fn try_fold_complete_insert_nest_constructed(
    intrinsic: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    expected: Option<&TypeConstraint>,
    state: &ConstructedState,
    rewrite_depth: i32,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, access_width, ..
    } = &intrinsic.kind
    else {
        return None;
    };
    if name.as_ref() != "insert.compound_part" {
        return None;
    }
    let mut written: HashMap<i64, SemanticExpression> = HashMap::new();
    let seed = collect_inserted_lanes(intrinsic, &mut written, definitions);
    let mut inferred = infer_homogeneous_type(&written, abi, definitions, &intrinsic.evidence)
        .or_else(|| infer_homogeneous_from_seed(&seed, abi, locals, definitions))
        .or_else(|| {
            if *access_width <= 4 {
                infer_pair_from_written_lanes(&written, locals, &intrinsic.evidence)
            } else {
                None
            }
        });
    // Color 字段会把 4-lane HFA 推断出来，但只写了 xy 时真正的返回/赋值
    // 往往是 Vector3。槽数对不上就听调用约定。
    if let Some(expected_ty) = expected
        && is_homogeneous_constraint_full(Some(expected_ty), abi)
        && (inferred.is_none()
            || HfaValuePacking::homogeneous_count(inferred.as_ref().expect("checked"), abi)
                > written.len() as i32
            || HfaValuePacking::homogeneous_count(inferred.as_ref().expect("checked"), abi)
                < HfaValuePacking::homogeneous_count(expected_ty, abi))
    {
        inferred = Some(expected_ty.clone());
    }

    if let Some(splat) = try_splat_insert_nest(&written, &seed)
        && !expected
            .is_some_and(|expected_ty| is_homogeneous_constraint_full(Some(expected_ty), abi))
    {
        return Some(
            (*rewrite_constructed_expr(
                &Arc::new(splat),
                abi,
                locals,
                state,
                expected,
                parts,
                definitions,
                rewrite_depth,
                false,
            ))
            .clone(),
        );
    }

    if let Some(summed) =
        try_sum_inserted_float_lanes(&written, &seed, inferred.as_ref(), expected, abi, locals)
    {
        return Some(
            (*rewrite_constructed_expr(
                &Arc::new(summed),
                abi,
                locals,
                state,
                expected,
                parts,
                definitions,
                rewrite_depth,
                false,
            ))
            .clone(),
        );
    }

    if written.is_empty() {
        return None;
    }
    let inferred_ty = inferred?;
    let count = HfaValuePacking::homogeneous_count(&inferred_ty, abi);
    if count <= 1 {
        return None;
    }
    let element = HfaValuePacking::element_type(&inferred_ty, abi, &intrinsic.evidence);
    // 插入链带着显式 lane 宽度时，元素宽与目标 HFA 的分量宽必须一致。
    if *access_width > 0
        && let TypeConstraint::Float {
            width: element_bits,
            ..
        } = &element
        && *element_bits != *access_width * 8
    {
        return None;
    }
    let mut rewritten_lanes: HashMap<i64, SemanticExpression> = HashMap::new();
    for (index, value) in &written {
        if *index >= 0 && *index < count as i64 {
            rewritten_lanes.insert(
                *index,
                (*rewrite_constructed_expr(
                    &Arc::new(value.clone()),
                    abi,
                    locals,
                    state,
                    Some(&element),
                    parts,
                    definitions,
                    rewrite_depth,
                    false,
                ))
                .clone(),
            );
        }
    }
    if rewritten_lanes.is_empty() {
        return None;
    }
    fill_missing_insert_lanes(
        &mut rewritten_lanes,
        &seed,
        count,
        &inferred_ty,
        abi,
        locals,
        &element,
        &intrinsic.evidence,
        definitions,
    );
    let packed =
        create_from_last_writes(&inferred_ty, &rewritten_lanes, count, &intrinsic.evidence)?;
    Some(simplify_constructed(
        &packed,
        abi,
        definitions,
        parts,
        Some(state),
    ))
}

/// C# `TrySumInsertedFloatLanes`（5952–5999）。
fn try_sum_inserted_float_lanes(
    written: &HashMap<i64, SemanticExpression>,
    seed: &SemanticExpression,
    inferred: Option<&TypeConstraint>,
    expected: Option<&TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
) -> Option<SemanticExpression> {
    if written.len() < 2
        || written.values().any(|value| {
            !is_float_constraint(&type_of(value, locals))
                && !matches!(value.ty, TypeConstraint::Float { .. })
                && !matches!(&value.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "*" | "*f"))
        })
    {
        return None;
    }
    let seed_is_misbound = matches!(type_of(seed, locals), TypeConstraint::Enum { .. })
        || (matches!(&type_of(seed, locals), TypeConstraint::ManagedValue { ty: key, .. }
            if !is_nullable_key(key))
            && HfaValuePacking::homogeneous_count(&type_of(seed, locals), abi) <= 1);
    let inferred_count = inferred
        .map(|ty| HfaValuePacking::homogeneous_count(ty, abi))
        .unwrap_or(0);
    // f128 是打包 SIMD，不是水平加。两路平方无论期望宽窄都是标量和。
    let expected_scalar = all_squared_lanes(written)
        || matches!(expected, Some(TypeConstraint::Float { width, .. }) if *width <= 64)
        || matches!(
            expected,
            Some(TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. })
        );
    if !expected_scalar || (!seed_is_misbound && inferred_count as usize == written.len()) {
        return None;
    }
    let mut lanes: Vec<(&i64, &SemanticExpression)> = written.iter().collect();
    lanes.sort_by_key(|(index, _)| **index);
    let mut sum: Option<SemanticExpression> = None;
    for (_, value) in lanes {
        sum = Some(match sum {
            None => value.clone(),
            Some(current) => SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(current),
                    right: Arc::new(value.clone()),
                },
                ty: if matches!(value.ty, TypeConstraint::Float { .. }) {
                    value.ty.clone()
                } else {
                    TypeConstraint::Float {
                        width: 32,
                        evidence: value.evidence.clone(),
                    }
                },
                evidence: value.evidence.clone(),
            },
        });
    }
    sum
}

/// C# `AllSquaredLanes`（6001–6023）。
fn all_squared_lanes(written: &HashMap<i64, SemanticExpression>) -> bool {
    if written.len() < 2 {
        return false;
    }
    written.values().all(|value| {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        {
            matches!(operator.as_ref(), "*" | "*f") && same_lane_value(left, right)
        } else {
            false
        }
    })
}

/// C# `InferPairFromWrittenLanes`（6030–6049）。
fn infer_pair_from_written_lanes(
    written: &HashMap<i64, SemanticExpression>,
    locals: &HashMap<i32, TypeConstraint>,
    evidence: &EvidenceSet,
) -> Option<TypeConstraint> {
    if written.len() != 2 || !written.contains_key(&0) || !written.contains_key(&1) {
        return None;
    }
    if written.values().any(|value| {
        (!is_float_constraint(&type_of(value, locals))
            && !matches!(value.ty, TypeConstraint::Float { .. }))
            || matches!(type_of(value, locals), TypeConstraint::Float { width, .. } if width > 32)
            || matches!(&value.ty, TypeConstraint::Float { width, .. } if *width > 32)
    }) {
        return None;
    }
    let key = pair_type_from_lanes(written).unwrap_or_else(well_known_vector2);
    Some(TypeConstraint::ManagedValue {
        ty: key,
        evidence: evidence.clone(),
    })
}

/// C# `PairTypeFromLanes`（6051–6064）。
fn pair_type_from_lanes(written: &HashMap<i64, SemanticExpression>) -> Option<TypeKey> {
    for value in written.values() {
        if let Some(owner) = try_field_declaring_type(value)
            && matches!(owner.name.as_ref(), "Vector2" | "Vector3" | "Vector4")
        {
            return Some(TypeKey::new(
                owner.assembly.clone(),
                owner.namespace.clone(),
                "Vector2",
            ));
        }
    }
    None
}

/// C# `TryFieldDeclaringType`（6066–6076）。
fn try_field_declaring_type(expression: &SemanticExpression) -> Option<TypeKey> {
    match &expression.kind {
        SemanticExpressionKind::Field { key, .. } => Some(key.declaring_type.clone()),
        SemanticExpressionKind::Binary { left, right, .. } => {
            try_field_declaring_type(left).or_else(|| try_field_declaring_type(right))
        }
        SemanticExpressionKind::Unary { operand, .. } => try_field_declaring_type(operand),
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
            .iter()
            .find_map(|argument| try_field_declaring_type(argument)),
        _ => None,
    }
}

/// C# `TrySplatInsertNest`（6083–6126）。
fn try_splat_insert_nest(
    written: &HashMap<i64, SemanticExpression>,
    seed: &SemanticExpression,
) -> Option<SemanticExpression> {
    if written.len() < 2 {
        return None;
    }
    for lane in 0..written.len() as i64 {
        if !written.contains_key(&lane) {
            return None;
        }
    }
    let seed_covered_by_lane0 = (matches!(&seed.kind, SemanticExpressionKind::Constant { value, .. } if (SemanticConstants::try_int64(seed) == Some(0)) || matches!(value, ConstValue::F32(_) | ConstValue::F64(0.0))))
        || matches!(&seed.ty, TypeConstraint::Float { width, .. } if *width <= 32);
    if !seed_covered_by_lane0 && written.len() < 4 {
        return None;
    }
    let mut first: Option<SemanticExpression> = None;
    for value in written.values() {
        match &first {
            None => first = Some(value.clone()),
            Some(existing) if same_lane_value(existing, value) => {}
            Some(_) => return None,
        }
    }
    first
}

/// C# `SameLaneValue`（6128–6161）。
fn same_lane_value(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    if left == right {
        return true;
    }
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Field {
                key: ka,
                receiver: ra,
                is_static: sa,
            },
            SemanticExpressionKind::Field {
                key: kb,
                receiver: rb,
                is_static: sb,
            },
        ) => {
            ka.name == kb.name
                && sa == sb
                && match (ra, rb) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_lane_value(a, b),
                    _ => false,
                }
        }
        (
            SemanticExpressionKind::Binary {
                operator: oa,
                left: la,
                right: ra,
            },
            SemanticExpressionKind::Binary {
                operator: ob,
                left: lb,
                right: rb,
            },
        ) => oa == ob && same_lane_value(la, lb) && same_lane_value(ra, rb),
        (
            SemanticExpressionKind::Unary {
                operator: oa,
                operand: pa,
            },
            SemanticExpressionKind::Unary {
                operator: ob,
                operand: pb,
            },
        ) => oa == ob && same_lane_value(pa, pb),
        (
            SemanticExpressionKind::Constant { value: va, .. },
            SemanticExpressionKind::Constant { value: vb, .. },
        ) => va == vb,
        (
            SemanticExpressionKind::Call {
                display_name: da,
                arguments: aa,
                receiver: ra,
                ..
            },
            SemanticExpressionKind::Call {
                display_name: db,
                arguments: ab,
                receiver: rb,
                ..
            },
        ) => {
            da == db
                && aa.len() == ab.len()
                && match (ra, rb) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_lane_value(a, b),
                    _ => false,
                }
                && aa.iter().zip(ab.iter()).all(|(x, y)| same_lane_value(x, y))
        }
        _ => false,
    }
}

/// C# `IsQuadRegister`（6204–6207）。
fn is_quad_register(seed: &SemanticExpression, locals: &HashMap<i32, TypeConstraint>) -> bool {
    matches!(type_of(seed, locals), TypeConstraint::Float { width, .. } if width >= 128)
}

/// C# `FillMissingInsertLanes`（6213–6249）。
#[allow(clippy::too_many_arguments)]
fn fill_missing_insert_lanes(
    lanes: &mut HashMap<i64, SemanticExpression>,
    seed: &SemanticExpression,
    count: i32,
    declared: &TypeConstraint,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    element: &TypeConstraint,
    evidence: &EvidenceSet,
    definitions: Option<&DefinitionsMap>,
) {
    let packed_seed = HfaValuePacking::homogeneous_count(&type_of(seed, locals), abi) > 1
        || HfaValuePacking::is_packed_value_with_abi(seed, declared, abi)
        || is_quad_register(seed, locals);
    let ext = try_ext_operands(seed, definitions);
    for index in 0..count as i64 {
        if lanes.contains_key(&index) {
            continue;
        }
        if let Some((left, right, shift)) = &ext {
            lanes.insert(
                index,
                ext_lane(left, right, *shift, index as i32, element, evidence),
            );
            continue;
        }
        lanes.insert(
            index,
            if packed_seed || seed_has_lane(seed, index as i32, definitions, locals, abi, 0) {
                (*HfaValuePacking::compound_part(
                    seed,
                    index as i32,
                    element,
                    evidence,
                ))
                .clone()
            } else {
                seed.clone()
            },
        );
    }
}

/// C# `SeedHasLane`（6254–6280）。
fn seed_has_lane(
    seed: &SemanticExpression,
    index: i32,
    definitions: Option<&DefinitionsMap>,
    locals: &HashMap<i32, TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    depth: i32,
) -> bool {
    if definitions.is_none() || depth > 8 {
        return false;
    }
    let defs = definitions.expect("checked");
    let current = (*SemanticDefinitions::deref(&Arc::new(seed.clone()), defs)).clone();
    match &current.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "insert.compound_part" && arguments.len() == 3 => {
            SemanticConstants::try_int64(&arguments[1]) == Some(index as i64)
                || seed_has_lane(&arguments[0], index, definitions, locals, abi, depth + 1)
        }
        SemanticExpressionKind::NewObject { .. } => {
            HfaValuePacking::homogeneous_count(&current.ty, abi) > 1
                && index < HfaValuePacking::homogeneous_count(&current.ty, abi)
        }
        _ => {
            depth > 0
                && ((matches!(type_of(&current, locals), TypeConstraint::Float { width: bits, .. } if index < bits / 32))
                    || WideAccessEvidence::read(&current.evidence)
                        .is_some_and(|(wide_bytes, _)| index < wide_bytes / 4))
        }
    }
}

/// C# `TryPeelPermutePart`（6379–6423）。
#[allow(clippy::too_many_arguments)]
fn try_peel_permute_part_constructed(
    intrinsic: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    expected: Option<&TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    state: &ConstructedState,
    rewrite_depth: i32,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &intrinsic.kind
    else {
        return None;
    };
    if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
        return None;
    }
    let index = SemanticConstants::try_int64(&arguments[1])?;
    if !(0..=7).contains(&index) {
        return None;
    }
    let host = match definitions {
        None => arguments[0].clone(),
        Some(defs) => (*SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), defs)).clone(),
    };
    let (mnemonic, left, right) = try_permute_operands(&host)?;
    let (source, source_lane) = try_map_permute_lane(&mnemonic, index as i32, &left, &right)?;
    let element_owned: TypeConstraint;
    let element: &TypeConstraint = match expected {
        Some(expected_ty) if matches!(expected_ty, TypeConstraint::Float { .. }) => expected_ty,
        _ if matches!(intrinsic.ty, TypeConstraint::Float { .. }) => &intrinsic.ty,
        _ => {
            element_owned = TypeConstraint::Float {
                width: 32,
                evidence: intrinsic.evidence.clone(),
            };
            &element_owned
        }
    };
    let peeled = permute_source_lane(
        &source,
        source_lane,
        element,
        &intrinsic.evidence,
        locals,
        definitions,
        0,
        state.wide_read_locals(),
    );
    Some(
        (*rewrite_constructed_expr(
            &Arc::new(peeled),
            abi,
            locals,
            state,
            expected,
            parts,
            definitions,
            rewrite_depth,
            false,
        ))
        .clone(),
    )
}

/// C# `TryLaneOfPermute`（6425–6457）。
fn try_lane_of_permute(
    receiver: &SemanticExpression,
    field: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: Option<&DefinitionsMap>,
    state: &ConstructedState,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Field { key, .. } = &field.kind else {
        return None;
    };
    let index = try_homogeneous_lane_index(&key.name)?;
    let host = match definitions {
        None => receiver.clone(),
        Some(defs) => (*SemanticDefinitions::deref(&Arc::new(receiver.clone()), defs)).clone(),
    };
    let (mnemonic, left, right) = try_permute_operands(&host)?;
    let (source, source_lane) = try_map_permute_lane(&mnemonic, index, &left, &right)?;
    let element = if matches!(field.ty, TypeConstraint::Float { .. }) {
        field.ty.clone()
    } else {
        TypeConstraint::Float {
            width: 32,
            evidence: field.evidence.clone(),
        }
    };
    Some(permute_source_lane(
        &source,
        source_lane,
        &element,
        &field.evidence,
        locals,
        definitions,
        0,
        state.wide_read_locals(),
    ))
}

/// C# `TryPeelPermuteArithmetic`（6459–6488）。
fn try_peel_permute_arithmetic_constructed(
    binary: &SemanticExpression,
    expected: Option<&TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: Option<&DefinitionsMap>,
    state: &ConstructedState,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return None;
    };
    if !matches!(
        operator.as_ref(),
        "+" | "+f" | "-" | "-f" | "*" | "*f" | "/" | "/f"
    ) || expected
        .is_some_and(|expected_ty| is_homogeneous_constraint_full(Some(expected_ty), abi))
    {
        return None;
    }
    let new_left = peel_permute_lane_zero(
        left,
        &binary.evidence,
        locals,
        definitions,
        state.wide_read_locals(),
    );
    let new_right = peel_permute_lane_zero(
        right,
        &binary.evidence,
        locals,
        definitions,
        state.wide_read_locals(),
    );
    if new_left.is_none() && new_right.is_none() {
        return None;
    }
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: operator.clone(),
            left: Arc::new(new_left.unwrap_or_else(|| (**left).clone())),
            right: Arc::new(new_right.unwrap_or_else(|| (**right).clone())),
        },
        ty: if matches!(&binary.ty, TypeConstraint::Float { width, .. } if *width > 64) {
            TypeConstraint::Float {
                width: 32,
                evidence: binary.evidence.clone(),
            }
        } else {
            binary.ty.clone()
        },
        evidence: binary.evidence.clone(),
    })
}

/// C# `PeelPermuteLaneZero`（6490–6515）。
fn peel_permute_lane_zero(
    expression: &SemanticExpression,
    evidence: &EvidenceSet,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: Option<&DefinitionsMap>,
    wide_read_locals: &HashSet<i32>,
) -> Option<SemanticExpression> {
    let host = match definitions {
        None => expression.clone(),
        Some(defs) => (*SemanticDefinitions::deref(&Arc::new(expression.clone()), defs)).clone(),
    };
    let (mnemonic, left, right) = try_permute_operands(&host)?;
    let (source, source_lane) = try_map_permute_lane(&mnemonic, 0, &left, &right)?;
    Some(permute_source_lane(
        &source,
        source_lane,
        &TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        },
        evidence,
        locals,
        definitions,
        0,
        wide_read_locals,
    ))
}

/// C# `TryPermuteOperands`（6517–6540）。返回 (mnemonic, left, right)。
fn try_permute_operands(
    seed: &SemanticExpression,
) -> Option<(String, SemanticExpression, SemanticExpression)> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &seed.kind
    else {
        return None;
    };
    if !matches!(
        name.as_ref(),
        "arm64.zip1" | "arm64.zip2" | "arm64.uzp1" | "arm64.uzp2" | "arm64.trn1" | "arm64.trn2"
    ) || arguments.len() < 2
    {
        return None;
    }
    Some((name.to_string(), arguments[0].clone(), arguments[1].clone()))
}

/// C# `PermuteSourceLane`（6588–6628）。
fn permute_source_lane(
    source: &SemanticExpression,
    source_lane: i32,
    element: &TypeConstraint,
    evidence: &EvidenceSet,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: Option<&DefinitionsMap>,
    depth: i32,
    wide_read_locals: &HashSet<i32>,
) -> SemanticExpression {
    if depth > 6 {
        return (*HfaValuePacking::compound_part(
            source,
            source_lane,
            element,
            evidence,
        ))
        .clone();
    }
    let host = match definitions {
        None => source.clone(),
        Some(defs) => (*SemanticDefinitions::deref(&Arc::new(source.clone()), defs)).clone(),
    };
    if let Some((mnemonic, left, right)) = try_permute_operands(&host)
        && let Some((inner, inner_lane)) =
            try_map_permute_lane(&mnemonic, source_lane, &left, &right)
    {
        return permute_source_lane(
            &inner,
            inner_lane,
            element,
            evidence,
            locals,
            definitions,
            depth + 1,
            wide_read_locals,
        );
    }
    if is_scalar_float_host(&host, locals, wide_read_locals) {
        if source_lane == 0 {
            return host;
        }
        return SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::F32(0.0),
                written_to_register: false,
            },
            ty: element.clone(),
            evidence: evidence.clone(),
        };
    }
    (*HfaValuePacking::compound_part(&host, source_lane, element, evidence)).clone()
}

/// C# `IsScalarFloatHost`（6631–6640）。
fn is_scalar_float_host(
    expression: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
    wide_read_locals: &HashSet<i32>,
) -> bool {
    (!matches!(&expression.kind, SemanticExpressionKind::Field { .. })
        || WideAccessEvidence::read(&expression.evidence).is_none_or(|(width, _)| width <= 4))
        && (!if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            wide_read_locals.contains(id)
        } else {
            false
        })
        && matches!(type_of(expression, locals), TypeConstraint::Float { width, .. } if width <= 32)
        || matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::F32(_) | ConstValue::F64(_)))
        || (matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f"))
            && matches!(type_of(expression, locals), TypeConstraint::Float { width, .. } if width <= 64))
}

/// C# `InferHomogeneousFromSeed`（6659–6683）。
fn infer_homogeneous_from_seed(
    seed: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    definitions: Option<&DefinitionsMap>,
) -> Option<TypeConstraint> {
    if HfaValuePacking::homogeneous_count(&type_of(seed, locals), abi) > 1 {
        return Some(type_of(seed, locals));
    }
    let (left, right, _) = try_ext_operands(seed, definitions)?;
    let left_type = type_of(&left, locals);
    if HfaValuePacking::homogeneous_count(&left_type, abi) > 1 {
        return Some(left_type);
    }
    let right_type = type_of(&right, locals);
    if HfaValuePacking::homogeneous_count(&right_type, abi) > 1 {
        Some(right_type)
    } else {
        None
    }
}

/// C# `CreateFromLastWrites`（6815–6838）。
fn create_from_last_writes(
    declared: &TypeConstraint,
    lanes: &HashMap<i64, SemanticExpression>,
    count: i32,
    evidence: &EvidenceSet,
) -> Option<SemanticExpression> {
    if count <= 1 {
        return None;
    }
    let mut parts: Vec<SemanticExpression> = Vec::with_capacity(count as usize);
    for index in 0..count as i64 {
        parts.push(lanes.get(&index)?.clone());
    }
    HfaValuePacking::create(declared, &parts, evidence).map(|created| (*created).clone())
}

/// C# `MaySpliceLane`（6846–6848）。
fn may_splice_lane(
    local: &SemanticExpression,
    lane: i64,
    value: &SemanticExpression,
    uses: &LaneUses,
) -> bool {
    if is_lane_leaf(value) {
        return true;
    }
    if let SemanticExpressionKind::Local { id, .. } = &local.kind {
        return uses.is_only_read(*id, lane);
    }
    false
}

/// C# `IsLaneLeaf`（6850–6858）。
fn is_lane_leaf(value: &SemanticExpression) -> bool {
    match &value.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }) =>
        {
            is_lane_leaf(&arguments[0])
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => is_lane_leaf(receiver),
        _ => false,
    }
}

/// C# `TryPeelInsertedPart`（6939–7069）。
#[allow(clippy::too_many_arguments)]
fn try_peel_inserted_part_constructed(
    intrinsic: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    expected: Option<&TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    state: &ConstructedState,
    rewrite_depth: i32,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &intrinsic.kind
    else {
        return None;
    };
    if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
        return None;
    }
    let wanted = SemanticConstants::try_int64(&arguments[1])?;
    if wanted < 0 || wanted > 7 {
        return None;
    }
    let aggregate = &arguments[0];
    let mut current_owned: SemanticExpression = match definitions {
        None => aggregate.clone(),
        Some(defs) => (*SemanticDefinitions::deref(&Arc::new(aggregate.clone()), defs)).clone(),
    };
    let mut owner: Option<SemanticExpression> = if current_owned == *aggregate {
        None
    } else if matches!(aggregate.kind, SemanticExpressionKind::Local { .. }) {
        Some(aggregate.clone())
    } else {
        None
    };
    let mut walked = false;
    for _depth in 0..8 {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: insert_name,
            arguments: insert_args,
            ..
        } = &current_owned.kind
        else {
            break;
        };
        if insert_name.as_ref() != "insert.compound_part" || insert_args.len() != 3 {
            break;
        }
        let Some(written) = SemanticConstants::try_int64(&insert_args[1]) else {
            break;
        };
        if written < 0 {
            break;
        }
        walked = true;
        let host = insert_args[0].clone();
        let mut value = insert_args[2].clone();
        let width = LaneInserts::read_unit_bytes(intrinsic) as i64;
        let unit_known = LaneInserts::unit_bytes(&current_owned);
        let unit = if unit_known > 0 {
            unit_known as i64
        } else {
            width
        };
        let offset = wanted * width;
        let start = written * unit;
        if start < offset + width && offset < start + unit {
            if start != offset || unit != width {
                if start > offset || offset + width > start + unit || (offset - start) % width != 0
                {
                    return None;
                }
                value = (*LaneInserts::part(
                    &Arc::new(value.clone()),
                    unit as i32,
                    (offset - start) / width,
                    width as i32,
                    &intrinsic.evidence,
                ))
                .clone();
            }
            return if owner
                .as_ref()
                .is_none_or(|owner| may_splice_lane(owner, wanted, &value, state.lane_uses()))
            {
                Some(
                    (*rewrite_constructed_expr(
                        &Arc::new(value),
                        abi,
                        locals,
                        state,
                        expected.or(Some(&intrinsic.ty)),
                        parts,
                        definitions,
                        rewrite_depth,
                        false,
                    ))
                    .clone(),
                )
            } else {
                None
            };
        }
        let next_owned = match definitions {
            None => host.clone(),
            Some(defs) => (*SemanticDefinitions::deref(&Arc::new(host.clone()), defs)).clone(),
        };
        if next_owned != host && matches!(host.kind, SemanticExpressionKind::Local { .. }) {
            owner = Some(host.clone());
        }
        current_owned = next_owned;
    }
    if !walked {
        return None;
    }
    if HfaValuePacking::homogeneous_count(&type_of(&current_owned, locals), abi) <= 1 {
        if wanted == 0 {
            return Some(
                (*rewrite_constructed_expr(
                    &Arc::new(current_owned.clone()),
                    abi,
                    locals,
                    state,
                    expected.or(Some(&intrinsic.ty)),
                    parts,
                    definitions,
                    rewrite_depth,
                    false,
                ))
                .clone(),
            );
        }
        if wanted == 1 && is_zero_seed(&current_owned) {
            return Some(HfaValuePacking::zero(
                &TypeConstraint::Float {
                    width: 32,
                    evidence: intrinsic.evidence.clone(),
                },
                &intrinsic.evidence,
            ));
        }
        let handed = SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.compound_part"),
                arguments: Arc::from(vec![
                    current_owned.clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(wanted),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 32,
                            signedness: khymics_core::ir::Signedness::Signed,
                            evidence: intrinsic.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: intrinsic.evidence.clone(),
                    },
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
            ty: intrinsic.ty.clone(),
            evidence: intrinsic.evidence.clone(),
        };
        if let Some(ext_lane) = try_peel_ext_part(
            &handed,
            abi,
            locals,
            expected.or(Some(&intrinsic.ty)),
            parts,
            definitions,
        ) {
            return Some(ext_lane);
        }
        if let Some(permuted) = try_peel_permute_part_constructed(
            &handed,
            abi,
            locals,
            expected.or(Some(&intrinsic.ty)),
            parts,
            definitions,
            state,
            rewrite_depth,
        ) {
            return Some(permuted);
        }
        if matches!(&current_owned.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "arm64.lane_splat")
            && let Some(broadcast_lane) =
                try_lane_splat(&current_owned, locals, &intrinsic.evidence, definitions)
        {
            return Some(
                (*rewrite_constructed_expr(
                    &Arc::new(broadcast_lane),
                    abi,
                    locals,
                    state,
                    expected.or(Some(&intrinsic.ty)),
                    parts,
                    definitions,
                    rewrite_depth,
                    false,
                ))
                .clone(),
            );
        }
        return None;
    }
    Some(
        (*rewrite_constructed_expr(
            &HfaValuePacking::compound_part(
                &current_owned,
                wanted as i32,
                &intrinsic.ty,
                &intrinsic.evidence,
            ),
            abi,
            locals,
            state,
            expected.or(Some(&intrinsic.ty)),
            parts,
            definitions,
            rewrite_depth,
            false,
        ))
        .clone(),
    )
}

/// C# `IsZeroSeed`（7071–7072）。
fn is_zero_seed(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::I32(0) | ConstValue::I64(0) | ConstValue::U64(0) | ConstValue::F32(0.0) | ConstValue::F64(0.0) | ConstValue::U32(0)))
}

/// C# `RewriteLambda`（7074–7148）。
fn rewrite_lambda_constructed(
    lambda: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    state: &ConstructedState,
) -> SemanticExpression {
    let SemanticExpressionKind::Lambda {
        body,
        graph,
        delegate_type,
        parameters,
        type_parameters,
        structured_body,
    } = &lambda.kind
    else {
        return lambda.clone();
    };
    let mut changed = false;
    let mut new_body: Arc<[SemanticStatement]> = body.clone();
    if !body.is_empty() {
        let mut builder: Vec<SemanticStatement> = Vec::with_capacity(body.len());
        for statement in body.iter() {
            match rewrite_statement(
                statement,
                abi,
                locals,
                &lambda.ty,
                parts,
                definitions,
                state,
            ) {
                Some(next) => {
                    changed = true;
                    builder.push(next);
                }
                None => builder.push(statement.clone()),
            }
        }
        if changed {
            new_body = Arc::from(builder);
        }
    }
    let mut new_graph = graph.clone();
    if let Some(graph_method) = graph {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &graph_method.blocks {
            let mut block_changed = false;
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for statement in block.statements.iter() {
                match rewrite_statement(
                    statement,
                    abi,
                    locals,
                    &graph_method.return_type,
                    parts,
                    definitions,
                    state,
                ) {
                    Some(next) => {
                        block_changed = true;
                        statements.push(next);
                    }
                    None => statements.push(statement.clone()),
                }
            }
            if block_changed {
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
        if !rewritten.is_empty() {
            new_graph = Some(Arc::new(SemanticReachability::keep_reachable(
                graph_method,
                &rewritten,
            )));
            changed = true;
        }
    }
    if !changed {
        return lambda.clone();
    }
    SemanticExpression {
        kind: SemanticExpressionKind::Lambda {
            delegate_type: delegate_type.clone(),
            parameters: parameters.clone(),
            body: new_body,
            graph: new_graph,
            type_parameters: type_parameters.clone(),
            structured_body: structured_body.clone(),
        },
        ty: lambda.ty.clone(),
        evidence: lambda.evidence.clone(),
    }
}

/// C# `SelectArmExpected`（7591–7631）。
fn select_arm_expected<'a>(
    intrinsic: &'a SemanticExpression,
    expected: Option<&'a TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    arm_slot: &'a mut Option<TypeConstraint>,
) -> Option<&'a TypeConstraint> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &intrinsic.kind
    else {
        return expected;
    };
    if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
        return expected;
    }
    let when_true = &arguments[1];
    let when_false = &arguments[2];
    if expected.is_some_and(is_float_constraint) || is_float_constraint(&intrinsic.ty) {
        return expected.or(Some(&intrinsic.ty));
    }
    if expected.is_some_and(|expected_ty| is_homogeneous_constraint_full(Some(expected_ty), abi)) {
        return expected;
    }
    if is_reference_arm(when_true) || is_reference_arm(when_false) {
        return expected;
    }
    if is_integer_arm(when_true) || is_integer_arm(when_false) {
        return expected;
    }
    if looks_scalar_arm(when_true) || looks_scalar_arm(when_false) {
        *arm_slot = Some(TypeConstraint::Float {
            width: 32,
            evidence: intrinsic.evidence.clone(),
        });
        return arm_slot.as_ref();
    }
    expected
}

/// C# `IsIntegerArm`（7633–7636）。
fn is_integer_arm(expression: &SemanticExpression) -> bool {
    !matches!(expression.kind, SemanticExpressionKind::Constant { .. })
        && matches!(expression.ty, TypeConstraint::Integer { .. })
        && !is_float_computation(expression)
}

/// C# `IsFloatComputation`（7639–7650）。
fn is_float_computation(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            operator.ends_with('f')
                || matches!(left.ty, TypeConstraint::Float { .. })
                || matches!(right.ty, TypeConstraint::Float { .. })
        }
        SemanticExpressionKind::Unary { operator, operand } => {
            matches!(operand.ty, TypeConstraint::Float { .. }) || operator.contains("float")
        }
        SemanticExpressionKind::Field { .. } => {
            matches!(expression.ty, TypeConstraint::Float { .. })
        }
        _ => false,
    }
}

/// C# `IsReferenceArm`（7652–7654）。
fn is_reference_arm(expression: &SemanticExpression) -> bool {
    matches!(
        expression.ty,
        TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedValue { .. }
    ) || matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    )
}

/// C# `LooksScalarArm`（7660–7662）。
fn looks_scalar_arm(expression: &SemanticExpression) -> bool {
    matches!(expression.ty, TypeConstraint::Float { .. })
        || matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::F32(_) | ConstValue::F64(_)))
}

/// C# `RewriteSelectArguments`（7664–7685）。
#[allow(clippy::too_many_arguments)]
fn rewrite_select_arguments_constructed(
    arguments: &[SemanticExpression],
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    state: &ConstructedState,
    arm_expected: Option<&TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    rewrite_depth: i32,
) -> Arc<[SemanticExpression]> {
    let condition_arc = Arc::new(arguments[0].clone());
    let condition = rewrite_constructed_expr(
        &condition_arc,
        abi,
        locals,
        state,
        None,
        parts,
        definitions,
        rewrite_depth,
        false,
    );
    let when_true_arc = Arc::new(arguments[1].clone());
    let when_true = rewrite_constructed_expr(
        &when_true_arc,
        abi,
        locals,
        state,
        arm_expected,
        parts,
        definitions,
        rewrite_depth,
        false,
    );
    let when_false_arc = Arc::new(arguments[2].clone());
    let when_false = rewrite_constructed_expr(
        &when_false_arc,
        abi,
        locals,
        state,
        arm_expected,
        parts,
        definitions,
        rewrite_depth,
        false,
    );
    if Arc::ptr_eq(&condition, &condition_arc)
        && Arc::ptr_eq(&when_true, &when_true_arc)
        && Arc::ptr_eq(&when_false, &when_false_arc)
    {
        return Arc::from(arguments.to_vec());
    }
    Arc::from(vec![
        (*condition).clone(),
        (*when_true).clone(),
        (*when_false).clone(),
    ])
}

/// C# `RewriteBinary`（7687–7765）。
#[allow(clippy::too_many_arguments)]
fn rewrite_binary_constructed(
    binary: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    expected: Option<&TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
    definitions: Option<&DefinitionsMap>,
    state: &ConstructedState,
    rewrite_depth: i32,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return Arc::new(binary.clone());
    };
    let left_type = type_of(left, locals);
    let right_type = type_of(right, locals);
    let mut left_expected: Option<TypeConstraint> = expected.cloned();
    let mut right_expected: Option<TypeConstraint> = expected.cloned();
    if matches!(operator.as_ref(), "*" | "*f" | "/" | "/f") {
        if is_operator_overload_type(&left_type) {
            right_expected = if is_scalar_arithmetic(right) {
                None
            } else {
                Some(left_type.clone())
            };
        }
        if is_operator_overload_type(&right_type) {
            left_expected = if is_scalar_arithmetic(left) {
                None
            } else {
                Some(right_type.clone())
            };
        }
    }
    let new_left = rewrite_constructed_expr(
        left,
        abi,
        locals,
        state,
        left_expected.as_ref(),
        parts,
        definitions,
        rewrite_depth,
        true,
    );
    let new_right = rewrite_constructed_expr(
        right,
        abi,
        locals,
        state,
        right_expected.as_ref(),
        parts,
        definitions,
        rewrite_depth,
        true,
    );
    let next = if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
        binary.clone()
    } else {
        SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: new_left.clone(),
                right: new_right.clone(),
            },
            ty: binary.ty.clone(),
            evidence: binary.evidence.clone(),
        }
    };
    let narrowed = narrow_wide_scale(&next);
    if narrowed != next {
        return rewrite_constructed_expr(
            &Arc::new(narrowed),
            abi,
            locals,
            state,
            expected,
            parts,
            definitions,
            rewrite_depth,
            false,
        );
    }
    if let Some(identity) = try_float_zero_identity(&next, locals) {
        return rewrite_constructed_expr(
            &Arc::new(identity),
            abi,
            locals,
            state,
            expected,
            parts,
            definitions,
            rewrite_depth,
            false,
        );
    }
    if let Some(shifted) = try_homogeneous_word_shift(&next, abi, locals, parts) {
        return rewrite_constructed_expr(
            &Arc::new(shifted),
            abi,
            locals,
            state,
            expected,
            parts,
            definitions,
            rewrite_depth,
            false,
        );
    }
    if let Some(lane_wise) = try_lane_wise_packed_arithmetic_constructed(
        &next,
        expected,
        abi,
        locals,
        state.packed_registers(),
    ) {
        return Arc::new(lane_wise);
    }
    if let Some(mixed) = try_peel_mixed_homogeneous_constructed(&next, abi, locals, parts) {
        return Arc::new(mixed);
    }
    if let Some(arithmetic) =
        try_homogeneous_arithmetic_constructed(&next, expected, abi, locals, parts)
    {
        return Arc::new(arithmetic);
    }
    if let Some(permuted) =
        try_peel_permute_arithmetic_constructed(&next, expected, abi, locals, definitions, state)
    {
        return rewrite_constructed_expr(
            &Arc::new(permuted),
            abi,
            locals,
            state,
            expected,
            parts,
            definitions,
            rewrite_depth,
            false,
        );
    }
    let Some(ty) = operator_result_constructed(&next, abi, expected, locals, state.operators) else {
        return Arc::new(retype_scalar_float(&next, locals));
    };
    let narrowed_binary = narrow_exact_float_constant_binary(&next, &ty);
    let mut result = narrowed_binary.clone();
    if !type_constraint_shape_same(&ty, &result.ty) {
        result.ty = ty;
    }
    Arc::new(result)
}

/// C# `IsScalarArithmetic`（7767–7769）。
fn is_scalar_arithmetic(operand: &SemanticExpression) -> bool {
    matches!(&operand.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operand.ty, TypeConstraint::Float { .. }) && matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f"))
        || matches!(&operand.kind, SemanticExpressionKind::Field { .. } if matches!(operand.ty, TypeConstraint::Float { .. }))
}

/// C# `RetypeScalarFloat`（7771–7793）。
fn retype_scalar_float(
    binary: &SemanticExpression,
    locals: &HashMap<i32, TypeConstraint>,
) -> SemanticExpression {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return binary.clone();
    };
    if !matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
        || is_operator_overload_type(&type_of(left, locals))
        || is_operator_overload_type(&type_of(right, locals))
    {
        return binary.clone();
    }
    if !is_scalar_float32(left, locals) || !is_scalar_float32(right, locals) {
        return binary.clone();
    }
    if matches!(&binary.ty, TypeConstraint::Float { width, .. } if *width <= 32) {
        return binary.clone();
    }
    SemanticExpression {
        kind: binary.kind.clone(),
        ty: TypeConstraint::Float {
            width: 32,
            evidence: binary.evidence.clone(),
        },
        evidence: binary.evidence.clone(),
    }
}

// ---------------------------------------------------------------------------
// 第二簇（C# 7812–9376 + Simplify 相关 9900–10200 片段）。
// ---------------------------------------------------------------------------

/// C# `OperatorResult(binary, typeOf, abi, expected, operators)` 的本文件形态。
fn operator_result_constructed(
    binary: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    expected: Option<&TypeConstraint>,
    locals: &HashMap<i32, TypeConstraint>,
    operators: Option<&dyn IOperatorDeclarationLookup>,
) -> Option<TypeConstraint> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "*" | "*f" | "/" | "/f") {
        return None;
    }
    let left_type = type_of(left, locals);
    let right_type = type_of(right, locals);
    let left_overload = is_operator_overload_type(&left_type);
    let right_overload = is_operator_overload_type(&right_type);
    if left_overload == right_overload {
        return None;
    }
    let aggregate = if left_overload {
        left_type.clone()
    } else {
        right_type.clone()
    };
    if matches!(&binary.ty, TypeConstraint::Float { width: 32, .. })
        && HfaValuePacking::homogeneous_count(&aggregate, abi) > 1
        && !(expected.is_some_and(|expected_ty| {
            matches!(expected_ty, TypeConstraint::ManagedValue { .. })
                && matches!(&aggregate, TypeConstraint::ManagedValue { ty: held, .. } if HfaValuePacking::type_key_of(expected_ty).is_some_and(|wanted| TypeKey::same_definition(&wanted, held)))
        }))
    {
        return None;
    }
    let scalar_side = if left_overload { right_type } else { left_type };
    if matches!(operator.as_ref(), "*" | "/")
        && matches!(scalar_side, TypeConstraint::Integer { .. })
    {
        return None;
    }
    // 元数据里该值类型本身没有声明对应的「值类型 × 标量」运算符（例如 Quaternion 没有
    // float * Quaternion / Quaternion * float）时，标量浮点乘除只是取首 lane 参与浮点运算，
    // 结果仍是标量，不能把结果局部误定成该值类型。
    if let Some(operators) = operators
        && let TypeConstraint::ManagedValue { ty: owner, .. } = &aggregate
        && let TypeConstraint::Float { width, .. } = &scalar_side
    {
        let op_name = if matches!(operator.as_ref(), "*" | "*f") {
            "op_Multiply"
        } else {
            "op_Division"
        };
        let exact_operands: [Option<TypeConstraint>; 2] = if left_overload {
            [None, Some(scalar_side.clone())]
        } else {
            [Some(scalar_side.clone()), None]
        };
        let mut declares = operators.declares_operator(owner, op_name, &exact_operands);
        if !declares && *width == 64 && matches!(operator.as_ref(), "*f" | "/f") {
            let narrow = TypeConstraint::Float {
                width: 32,
                evidence: binary.evidence.clone(),
            };
            let narrow_operands: [Option<TypeConstraint>; 2] = if left_overload {
                [None, Some(narrow)]
            } else {
                [Some(narrow), None]
            };
            declares = operators.declares_operator(owner, op_name, &narrow_operands);
        }
        if !declares {
            return None;
        }
    }
    Some(aggregate)
}

/// C# `IsHomogeneousConstraint`（8226–8229）的完整形态（含非 System 值类型）。
fn is_homogeneous_constraint_full(
    ty: Option<&TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> bool {
    let Some(ty) = ty else {
        return false;
    };
    HfaValuePacking::homogeneous_count(ty, abi) > 1
        || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. } if key.namespace.as_ref() != "System")
}

/// C# `NarrowExactFloatConstant(binary, resultType)`（8301–8315）。
fn narrow_exact_float_constant_binary(
    binary: &SemanticExpression,
    result_type: &TypeConstraint,
) -> SemanticExpression {
    if !matches!(result_type, TypeConstraint::ManagedValue { .. }) {
        return binary.clone();
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return binary.clone();
    };
    let new_left = narrow_exact_float_constant(left);
    let new_right = narrow_exact_float_constant(right);
    if new_left == **left && new_right == **right {
        return binary.clone();
    }
    SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: operator.clone(),
            left: Arc::new(new_left),
            right: Arc::new(new_right),
        },
        ty: binary.ty.clone(),
        evidence: binary.evidence.clone(),
    }
}

/// C# `NarrowConstant`（8317–8337）。
fn narrow_constant(
    expression: &SemanticExpression,
    expected: Option<&TypeConstraint>,
) -> SemanticExpression {
    if !matches!(expected, Some(TypeConstraint::Float { width, .. }) if *width <= 32) {
        return expression.clone();
    }
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return expression.clone();
    };
    if matches!(&expression.ty, TypeConstraint::Float { width, .. } if *width <= 32)
        && matches!(value, ConstValue::F32(_))
    {
        return expression.clone();
    }
    if matches!(
        value,
        ConstValue::I32(0)
            | ConstValue::I64(0)
            | ConstValue::U64(0)
            | ConstValue::U32(0)
            | ConstValue::F32(0.0)
            | ConstValue::F64(0.0)
    ) {
        return float32_constant(expression, 0.0);
    }
    narrow_exact_float_constant(expression)
}

/// C# `TryLaneWisePackedArithmetic`（7967–8025）。
#[derive(Clone, Copy, PartialEq, Eq)]
enum OperandLanes {
    Aggregate,
    Packed,
    Scalar,
}

fn try_lane_wise_packed_arithmetic_constructed(
    binary: &SemanticExpression,
    expected: Option<&TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    packed: &HashSet<i32>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") {
        return None;
    }
    let expected_ty = expected?;
    if !is_homogeneous_lane_type(expected_ty, abi) {
        return None;
    }
    let count = HfaValuePacking::homogeneous_count(expected_ty, abi);
    if count < 2 {
        return None;
    }
    let key = HfaValuePacking::type_key_of(expected_ty)?;
    let element = HfaValuePacking::element_type(expected_ty, abi, &binary.evidence);
    if !matches!(&element, TypeConstraint::Float { width: 32, .. }) {
        return None;
    }
    let classify = |operand: &SemanticExpression| -> Option<OperandLanes> {
        let ty = type_of(operand, locals);
        if let Some(operand_key) = HfaValuePacking::type_key_of(&ty)
            && TypeKey::same_definition(&operand_key, &key)
        {
            return Some(OperandLanes::Aggregate);
        }
        if let TypeConstraint::Float { width, .. } = &ty
            && ((*width == 64 && count == 2) || (*width == 128 && count >= 3))
            && is_packed_operand(operand, packed)
        {
            return Some(OperandLanes::Packed);
        }
        if is_scalar_float32(operand, locals) {
            Some(OperandLanes::Scalar)
        } else {
            None
        }
    };
    let left_kind = classify(left)?;
    let right_kind = classify(right)?;
    if left_kind != OperandLanes::Packed && right_kind != OperandLanes::Packed {
        return None;
    }
    if (left_kind == OperandLanes::Scalar || right_kind == OperandLanes::Scalar)
        && matches!(operator.as_ref(), "+f" | "-f")
    {
        return None;
    }
    let lane = |operand: &Arc<SemanticExpression>, kind: OperandLanes, index: i32| {
        if kind == OperandLanes::Scalar {
            (**operand).clone()
        } else {
            (*HfaValuePacking::compound_part(operand, index, &element, &operand.evidence)).clone()
        }
    };
    let mut lanes: Vec<SemanticExpression> = Vec::with_capacity(count as usize);
    for index in 0..count {
        lanes.push(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: Arc::new(lane(left, left_kind, index)),
                right: Arc::new(lane(right, right_kind, index)),
            },
            ty: element.clone(),
            evidence: binary.evidence.clone(),
        });
    }
    HfaValuePacking::create(expected_ty, &lanes, &binary.evidence).map(|created| (*created).clone())
}

/// C# `TryPeelMixedHomogeneous`（8081–8120）。
fn try_peel_mixed_homogeneous_constructed(
    binary: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return None;
    };
    let relational = matches!(
        operator.as_ref(),
        "compare.f" | "==" | "!=" | "<" | "<=" | ">" | ">="
    );
    if !matches!(operator.as_ref(), "+" | "+f" | "-" | "-f") && !relational {
        return None;
    }
    let left_type = type_of(left, locals);
    let right_type = type_of(right, locals);
    let left_hfa = is_homogeneous_lane_type(&left_type, abi)
        && !(matches!(left.kind, SemanticExpressionKind::Parameter { .. })
            && ByRefParameterAccessFolding::is_by_ref(left));
    let right_hfa = is_homogeneous_lane_type(&right_type, abi)
        && !(matches!(right.kind, SemanticExpressionKind::Parameter { .. })
            && ByRefParameterAccessFolding::is_by_ref(right));
    if left_hfa == right_hfa {
        return None;
    }
    let other_type = if left_hfa { &right_type } else { &left_type };
    if matches!(operator.as_ref(), "+" | "-") && !matches!(other_type, TypeConstraint::Float { .. })
    {
        return None;
    }
    let aggregate = if left_hfa { left_type } else { right_type };
    let element = HfaValuePacking::element_type(&aggregate, abi, &binary.evidence);
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: operator.clone(),
            left: Arc::new(if left_hfa {
                first_homogeneous_lane(left, &element, parts)
            } else {
                (**left).clone()
            }),
            right: Arc::new(if right_hfa {
                first_homogeneous_lane(right, &element, parts)
            } else {
                (**right).clone()
            }),
        },
        ty: if relational {
            binary.ty.clone()
        } else {
            element
        },
        evidence: binary.evidence.clone(),
    })
}

/// C# `TryHomogeneousArithmetic`（8127–8180）。
fn try_homogeneous_arithmetic_constructed(
    binary: &SemanticExpression,
    expected: Option<&TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return None;
    };
    if !matches!(
        operator.as_ref(),
        "+" | "+f" | "-" | "-f" | "*" | "*f" | "/" | "/f"
    ) {
        return None;
    }
    let left_type = type_of(left, locals);
    let right_type = type_of(right, locals);
    if !is_operator_overload_type(&left_type) || !is_operator_overload_type(&right_type) {
        return None;
    }
    let left_key = HfaValuePacking::type_key_of(&left_type)?;
    let right_key = HfaValuePacking::type_key_of(&right_type)?;
    if !TypeKey::same_definition(&left_key, &right_key) {
        return None;
    }
    if !is_homogeneous_lane_type(&left_type, abi) {
        return None;
    }
    let element = HfaValuePacking::element_type(&left_type, abi, &binary.evidence);
    let context = expected.unwrap_or(&binary.ty);
    if is_homogeneous_constraint_full(Some(context), abi) || spans_lanes(context, &element) {
        let promoted = narrow_exact_float_constant_binary(binary, &left_type);
        if type_constraint_shape_same(&left_type, &promoted.ty) {
            return Some(promoted);
        }
        return Some(SemanticExpression {
            kind: promoted.kind.clone(),
            ty: left_type.clone(),
            evidence: promoted.evidence.clone(),
        });
    }
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: operator.clone(),
            left: Arc::new(first_homogeneous_lane(left, &element, parts)),
            right: Arc::new(first_homogeneous_lane(right, &element, parts)),
        },
        ty: element,
        evidence: binary.evidence.clone(),
    })
}

/// C# `SpansLanes`（8183–8184）。
fn spans_lanes(ty: &TypeConstraint, element: &TypeConstraint) -> bool {
    matches!((ty, element), (TypeConstraint::Float { width: w, .. }, TypeConstraint::Float { width: l, .. }) if *w > *l)
}

/// C# `PeelIfScalarExpected`（8186–8214）。
fn peel_if_scalar_expected(
    expression: &SemanticExpression,
    expected: Option<&TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    parts: Option<&dyn IValueTypePartLookup>,
) -> SemanticExpression {
    let Some(scalar) = as_scalar_float(expected) else {
        return expression.clone();
    };
    if !matches!(&scalar, TypeConstraint::Float { width, .. } if *width <= 64) {
        return expression.clone();
    }
    if !is_homogeneous_lane_type(&type_of(expression, locals), abi) {
        return expression.clone();
    }
    if matches!(expression.kind, SemanticExpressionKind::Parameter { .. })
        && ByRefParameterAccessFolding::is_by_ref(expression)
    {
        return expression.clone();
    }
    if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part")
    {
        return expression.clone();
    }
    if matches!(expression.kind, SemanticExpressionKind::Binary { .. }) {
        return expression.clone();
    }
    let element =
        HfaValuePacking::element_type(&type_of(expression, locals), abi, &expression.evidence);
    if let (
        TypeConstraint::Float { width: lane, .. },
        TypeConstraint::Float {
            width: scalar_width,
            ..
        },
    ) = (&element, &scalar)
        && lane != scalar_width
    {
        return expression.clone();
    }
    first_homogeneous_lane(expression, &element, parts)
}

/// C# `AsScalarFloat`（8216–8221）。
fn as_scalar_float(ty: Option<&TypeConstraint>) -> Option<TypeConstraint> {
    match ty {
        Some(TypeConstraint::ManagedValue { ty: key, evidence })
            if key.namespace.as_ref() == "System" && key.name.as_ref() == "Single" =>
        {
            Some(TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            })
        }
        Some(TypeConstraint::ManagedValue { ty: key, evidence })
            if key.namespace.as_ref() == "System" && key.name.as_ref() == "Double" =>
        {
            Some(TypeConstraint::Float {
                width: 64,
                evidence: evidence.clone(),
            })
        }
        Some(other) => Some(other.clone()),
        None => None,
    }
}

/// C# `FirstHomogeneousLane`（8231–8262）。
fn first_homogeneous_lane(
    value: &SemanticExpression,
    element: &TypeConstraint,
    parts: Option<&dyn IValueTypePartLookup>,
) -> SemanticExpression {
    if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part")
    {
        return value.clone();
    }
    if !matches!(value.ty, TypeConstraint::ManagedValue { .. })
        || (matches!(value.kind, SemanticExpressionKind::Parameter { .. })
            && ByRefParameterAccessFolding::is_by_ref(value))
    {
        return value.clone();
    }
    if let SemanticExpressionKind::Field { .. } = &value.kind
        && let Some(owner) = HfaValuePacking::type_key_of(&value.ty)
        && let Some(component) = parts
            .and_then(|parts| parts.find_instance_field_by_layout_index(&owner, 0, Some(&owner)))
    {
        return SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: component.key.clone(),
                receiver: Some(Arc::new(value.clone())),
                is_static: false,
            },
            ty: component.ty.clone(),
            evidence: value.evidence.clone(),
        };
    }
    (*HfaValuePacking::compound_part(value, 0, element, &value.evidence)).clone()
}

/// C# `DeclaresOwnTypeFirst`（8401–8405）。
fn declares_own_type_first(created: &SemanticExpression) -> bool {
    let SemanticExpressionKind::NewObject {
        object_type,
        parameter_types,
        members,
        ..
    } = &created.kind
    else {
        return false;
    };
    members.is_empty()
        && !parameter_types.is_empty()
        && HfaValuePacking::type_key_of(&parameter_types[0])
            .is_some_and(|declared| TypeKey::same_definition(&declared, object_type))
}

/// C# `SimplifyConstructed`（8407–8483）。
fn simplify_constructed(
    created: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: Option<&DefinitionsMap>,
    parts: Option<&dyn IValueTypePartLookup>,
    state: Option<&ConstructedState>,
) -> SemanticExpression {
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        parameter_types,
        members,
        collection_items,
    } = &created.kind
    else {
        return created.clone();
    };
    if arguments.is_empty() {
        return created.clone();
    }
    let first = arguments[0].clone();
    if declares_own_type_first(created) {
        return created.clone();
    }
    let mut current = created.clone();
    if matches!(current.ty, TypeConstraint::ManagedValue { .. })
        && abi.is_some()
        && HfaValuePacking::homogeneous_count(&current.ty, abi) > 1
        && HfaValuePacking::type_key_of(&first.ty)
            .is_some_and(|actual| TypeKey::same_definition(&actual, object_type))
    {
        if !has_replaced_packed_lane_constructed(
            &current,
            &first,
            abi,
            definitions,
            parts,
            state.map(|state| state.local_values()),
        ) {
            return first;
        }
        let element = HfaValuePacking::element_type(&current.ty, abi, &current.evidence);
        let mut peeled: Vec<SemanticExpression> = arguments.to_vec();
        peeled[0] = (*HfaValuePacking::compound_part(
            &first,
            0,
            &element,
            &current.evidence,
        ))
        .clone();
        current = SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: object_type.clone(),
                arguments: Arc::from(peeled),
                parameter_types: parameter_types.clone(),
                members: members.clone(),
                collection_items: collection_items.clone(),
            },
            ty: current.ty.clone(),
            evidence: current.evidence.clone(),
        };
    }
    let current_args = match &current.kind {
        SemanticExpressionKind::NewObject { arguments, .. } => arguments.clone(),
        _ => unreachable!(),
    };
    if abi.is_some()
        && HfaValuePacking::is_packed_value_with_abi(&first, &current.ty, abi)
        && current_args
            .iter()
            .skip(1)
            .all(HfaValuePacking::is_placeholder_component)
    {
        return first;
    }
    if let Some(widened) =
        try_widen_from_smaller_aggregate_constructed(&current, abi, definitions, parts)
    {
        return widened;
    }
    if let Some(packed) = try_packed_from_scalar_register_constructed(&current, definitions) {
        return packed;
    }
    if let Some(recovered) =
        try_recover_aggregate_from_leading_lane_constructed(&current, abi, definitions)
    {
        return recovered;
    }
    if let Some(completed) = try_complete_componentwise_operator_constructed(&current, definitions)
    {
        current = completed;
    }
    // C# `state?.Operators`。
    let operators = state.and_then(|state| state.operators);
    if let Some(arithmetic) = try_componentwise_operator_constructed(&current, definitions)
        && declares_every_operator(&arithmetic, operators)
    {
        return arithmetic;
    }
    if let Some(scaled) = try_componentwise_scalar_operator_constructed(&current, definitions)
        && declares_every_operator(&scaled, operators)
    {
        return scaled;
    }
    if let Some(nested) = try_componentwise_nested_operator_constructed(&current, definitions)
        && declares_every_operator(&nested, operators)
    {
        return nested;
    }
    current
}

/// C# `DeclaresEveryOperator`（1757–1795）：表达式里每条值类型二元运算都要在 metadata 上
/// 声明过对应运算符；`operators` 为 `None` 时恒真。
fn declares_every_operator(
    expression: &SemanticExpression,
    operators: Option<&dyn IOperatorDeclarationLookup>,
) -> bool {
    let Some(operators) = operators else {
        return true;
    };
    let root = Arc::new(expression.clone());
    for node in SemanticExpressionWalk::all(Some(&root)) {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &node.kind
        else {
            continue;
        };
        let TypeConstraint::ManagedValue { ty: owner, .. } = &node.ty else {
            continue;
        };
        let name = match operator.as_ref() {
            "+" | "+f" => "op_Addition",
            "-" | "-f" => "op_Subtraction",
            "*" | "*f" => "op_Multiply",
            "/" | "/f" => "op_Division",
            _ => continue,
        };
        // C# `Operand`：是浮点就要那个标量，否则 null（宿主本身）。
        let operand = |operand: &SemanticExpression| match &operand.ty {
            TypeConstraint::Float { .. } => Some(operand.ty.clone()),
            _ => None,
        };
        if !operators.declares_operator(owner, name, &[operand(left), operand(right)]) {
            return false;
        }
    }
    true
}

/// C# `HasReplacedPackedLane`（10657–10682）。
fn has_replaced_packed_lane_constructed(
    created: &SemanticExpression,
    packed: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: Option<&DefinitionsMap>,
    parts: Option<&dyn IValueTypePartLookup>,
    local_values: Option<&HashMap<i32, Vec<SemanticExpression>>>,
) -> bool {
    let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind else {
        return false;
    };
    (1..arguments.len()).any(|index| {
        HfaValuePacking::is_replaced_packed_lane(
            &arguments[index],
            packed,
            index as i32,
            &created.ty,
            abi,
            definitions
                .map(|defs| {
                    defs.iter()
                        .map(|(id, value)| (*id, (**value).clone()))
                        .collect()
                })
                .as_ref(),
            parts,
            local_values,
        )
    })
}

/// C# `TryCompleteComponentwiseOperator`（8491–8577）。
fn try_complete_componentwise_operator_constructed(
    created: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        parameter_types,
        members,
        collection_items,
    } = &created.kind
    else {
        return None;
    };
    if !matches!(arguments.len(), 3 | 4) {
        return None;
    }
    let mut op: Option<String> = None;
    let mut left: Option<SemanticExpression> = None;
    let mut right: Option<SemanticExpression> = None;
    let mut missing: Option<usize> = None;
    let mut leftover: Option<SemanticExpression> = None;
    for (index, argument) in arguments.iter().enumerate() {
        let argument = lane_argument(argument, definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left: binary_left,
            right: binary_right,
        } = &argument.kind
            && let Some(normalized) = is_add_or_sub(operator)
            && let Some(lane_left) = try_lane_aggregate(binary_left, index as i32, definitions)
            && let Some(lane_right) = try_lane_aggregate(binary_right, index as i32, definitions)
        {
            match &op {
                None => {
                    op = Some(normalized.to_string());
                    left = Some(lane_left);
                    right = Some(lane_right);
                }
                Some(existing_op)
                    if existing_op == normalized
                        && same_aggregate(
                            left.as_ref().expect("set with op"),
                            &lane_left,
                            definitions,
                        )
                        && same_aggregate(
                            right.as_ref().expect("set with op"),
                            &lane_right,
                            definitions,
                        ) => {}
                Some(_) => return None,
            }
            continue;
        }
        if missing.is_some() {
            return None;
        }
        let Some(plain) = try_lane_aggregate(&argument, index as i32, definitions) else {
            return None;
        };
        missing = Some(index);
        leftover = Some(plain);
    }
    let missing_index = missing?;
    let op_name = op?;
    let left_agg = left?;
    let right_agg = right?;
    let leftover_agg = leftover?;
    let missing_argument = lane_argument(&arguments[missing_index], definitions);
    let SemanticExpressionKind::Field {
        key: missing_key,
        receiver: Some(_),
        is_static: missing_static,
    } = &missing_argument.kind
    else {
        return None;
    };
    let missing_key = missing_key.clone();
    let missing_static = *missing_static;
    let other = if same_aggregate(&leftover_agg, &left_agg, definitions) {
        right_agg.clone()
    } else if same_aggregate(&leftover_agg, &right_agg, definitions) {
        left_agg.clone()
    } else {
        return None;
    };
    let _other = other;
    let left_lane = if same_aggregate(&leftover_agg, &left_agg, definitions) {
        missing_argument.clone()
    } else if same_aggregate(&leftover_agg, &right_agg, definitions) {
        SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: missing_key.clone(),
                receiver: Some(Arc::new(left_agg.clone())),
                is_static: missing_static,
            },
            ty: missing_argument.ty.clone(),
            evidence: missing_argument.evidence.clone(),
        }
    } else {
        return None;
    };
    let right_lane = if same_aggregate(&leftover_agg, &right_agg, definitions) {
        missing_argument.clone()
    } else {
        SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: missing_key.clone(),
                receiver: Some(Arc::new(right_agg.clone())),
                is_static: missing_static,
            },
            ty: missing_argument.ty.clone(),
            evidence: missing_argument.evidence.clone(),
        }
    };
    let ty = if let TypeConstraint::Float { .. } = arguments[missing_index].ty {
        arguments[missing_index].ty.clone()
    } else {
        TypeConstraint::Float {
            width: 32,
            evidence: created.evidence.clone(),
        }
    };
    let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
    new_arguments[missing_index] = SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(op_name.as_str()),
            left: Arc::new(left_lane),
            right: Arc::new(right_lane),
        },
        ty,
        evidence: created.evidence.clone(),
    };
    Some(SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: object_type.clone(),
            arguments: Arc::from(new_arguments),
            parameter_types: parameter_types.clone(),
            members: members.clone(),
            collection_items: collection_items.clone(),
        },
        ty: created.ty.clone(),
        evidence: created.evidence.clone(),
    })
}

/// C# `TryComponentwiseOperator`（8579–8643）。
fn try_componentwise_operator_constructed(
    created: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind else {
        return None;
    };
    if !matches!(created.ty, TypeConstraint::ManagedValue { .. })
        || !matches!(arguments.len(), 2 | 3 | 4)
    {
        return None;
    }
    let mut op: Option<String> = None;
    let mut left: Option<SemanticExpression> = None;
    let mut right: Option<SemanticExpression> = None;
    for (index, argument) in arguments.iter().enumerate() {
        let argument = lane_argument(argument, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left: binary_left,
            right: binary_right,
        } = &argument.kind
        else {
            return None;
        };
        let normalized = is_add_or_sub(operator)?;
        match &op {
            None => op = Some(normalized.to_string()),
            Some(existing) if existing == normalized => {}
            Some(_) => return None,
        }
        let lane_left = try_lane_aggregate(binary_left, index as i32, definitions)?;
        let lane_right = try_lane_aggregate(binary_right, index as i32, definitions)?;
        match (&left, &right) {
            (None, None) => {
                left = Some(lane_left);
                right = Some(lane_right);
            }
            (Some(existing_left), Some(existing_right))
                if same_aggregate(existing_left, &lane_left, definitions)
                    && same_aggregate(existing_right, &lane_right, definitions) => {}
            _ => return None,
        }
    }
    let left_agg = left?;
    let right_agg = right?;
    if !of_value_type(&left_agg, &created.ty) || !of_value_type(&right_agg, &created.ty) {
        return None;
    }
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(op?.as_str()),
            left: Arc::new(left_agg),
            right: Arc::new(right_agg),
        },
        ty: created.ty.clone(),
        evidence: created.evidence.clone(),
    })
}

/// C# `OfValueType`（8646–8653）。
fn of_value_type(operand: &SemanticExpression, result: &TypeConstraint) -> bool {
    match &operand.ty {
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => false,
        TypeConstraint::ManagedValue { ty: actual, .. } => {
            matches!(result, TypeConstraint::ManagedValue { ty: expected, .. } if TypeKey::same_definition(actual, expected))
        }
        _ => true,
    }
}

/// C# `TryRecoverAggregateFromLeadingLane`（8661–8699）。
fn try_recover_aggregate_from_leading_lane_constructed(
    created: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind else {
        return None;
    };
    if !matches!(created.ty, TypeConstraint::ManagedValue { .. })
        || arguments.len() < 2
        || HfaValuePacking::homogeneous_count(&created.ty, abi) as usize != arguments.len()
    {
        return None;
    }
    let first = lane_argument(&arguments[0], definitions);
    let aggregate = try_lane_aggregate(&first, 0, definitions)?;
    if !HfaValuePacking::is_packed_value_with_abi(&aggregate, &created.ty, abi) {
        return None;
    }
    let mut junk = false;
    for (index, argument) in arguments.iter().enumerate().skip(1) {
        let argument = lane_argument(argument, definitions);
        if let Some(lane) = try_lane_aggregate(&argument, index as i32, definitions)
            && same_aggregate(&lane, &aggregate, definitions)
        {
            continue;
        }
        if HfaValuePacking::is_placeholder_component(&argument)
            || is_float_lane_expression(&argument)
        {
            return None;
        }
        junk = true;
    }
    if junk { Some(aggregate) } else { None }
}

/// C# `TryComponentwiseScalarOperator`（8791–8891）。
fn try_componentwise_scalar_operator_constructed(
    created: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind else {
        return None;
    };
    if !matches!(created.ty, TypeConstraint::ManagedValue { .. })
        || !matches!(arguments.len(), 2 | 3 | 4)
    {
        return None;
    }
    let mut op: Option<String> = None;
    let mut aggregate: Option<SemanticExpression> = None;
    let mut scalar: Option<SemanticExpression> = None;
    let mut scalar_source: Option<SemanticExpression> = None;
    for (index, argument) in arguments.iter().enumerate() {
        let argument = lane_argument(argument, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left: binary_left,
            right: binary_right,
        } = &argument.kind
        else {
            return None;
        };
        let normalized = is_mul_or_div(operator)?;
        match &op {
            None => op = Some(normalized.to_string()),
            Some(existing) if existing == normalized => {}
            Some(_) => return None,
        }
        let (lane, other) = if let Some(lane) =
            try_vector_operand_constructed(binary_left, index as i32, definitions, &created.ty)
        {
            (lane, (**binary_right).clone())
        } else if normalized == "*f"
            && let Some(lane) =
                try_vector_operand_constructed(binary_right, index as i32, definitions, &created.ty)
        {
            (lane, (**binary_left).clone())
        } else {
            return None;
        };
        match &aggregate {
            None => aggregate = Some(lane),
            Some(existing) if same_aggregate(existing, &lane, definitions) => {}
            Some(_) => return None,
        }
        let factor = lane_argument(&other, definitions);
        if is_float_lane_expression(&factor) {
            match &scalar {
                None => {
                    scalar = Some(factor);
                    scalar_source = Some(other);
                    continue;
                }
                Some(existing)
                    if same_aggregate(existing, &factor, definitions) || *existing == factor =>
                {
                    continue;
                }
                Some(_) => return None,
            }
        }
        if HfaValuePacking::is_placeholder_component(&factor) {
            return None;
        }
    }
    if let Some(aggregate_expr) = &aggregate
        && !of_value_type(aggregate_expr, &created.ty)
    {
        return None;
    }
    let scalar_expr = scalar?;
    let forwarded = match (definitions, &scalar_source) {
        (Some(defs), Some(source)) => (*SemanticForwarding::forwardable(
            &Arc::new(source.clone()),
            &Arc::new(scalar_expr.clone()),
            defs,
        ))
        .clone(),
        _ => scalar_expr,
    };
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(op?.as_str()),
            left: Arc::new(aggregate?),
            right: Arc::new(forwarded),
        },
        ty: created.ty.clone(),
        evidence: created.evidence.clone(),
    })
}

/// C# `TryLiftFirstLane`（8897–8980）。`expected=None` 与 C# 的 null 对应。
fn try_lift_first_lane(
    expression: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
    expected: Option<&TypeConstraint>,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> Option<SemanticExpression> {
    if let Some(expected_ty) = expected
        && HfaValuePacking::homogeneous_count(expected_ty, abi) <= 1
    {
        return None;
    }
    if let Some(expected_ty) = expected
        && HfaValuePacking::is_packed_value_with_abi(expression, expected_ty, abi)
    {
        return Some(expression.clone());
    }
    let current = lane_argument(expression, definitions);
    if let Some(expected_ty) = expected
        && HfaValuePacking::is_packed_value_with_abi(&current, expected_ty, abi)
    {
        return Some(current);
    }
    if expected.is_none()
        && matches!(current.ty, TypeConstraint::ManagedValue { .. })
        && HfaValuePacking::homogeneous_count(&current.ty, abi) > 1
    {
        return Some(current);
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
        && let Some(op) = is_mul_or_div(operator)
        && let Some((inner, scalar)) = try_split_lane_and_scalar(left, right, op, 0, definitions)
        && let Some(scaled) = try_lift_first_lane(&inner, definitions, expected, abi)
        && !matches!(scaled.ty, TypeConstraint::ManagedReference { .. })
    {
        if !is_scale_factor(&scalar, &scaled, definitions, abi) {
            return None;
        }
        let ty = expected.cloned().unwrap_or_else(|| scaled.ty.clone());
        let factor = lane_argument(&scalar, definitions);
        let forwarded = match definitions {
            None => factor,
            Some(defs) => (*SemanticForwarding::forwardable(
                &Arc::new(scalar.clone()),
                &Arc::new(factor),
                defs,
            ))
            .clone(),
        };
        return Some(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(op),
                left: Arc::new(scaled),
                right: Arc::new(forwarded),
            },
            ty,
            evidence: current.evidence.clone(),
        });
    }
    let vector_type_owned: TypeConstraint;
    let vector_type: &TypeConstraint = match expected {
        Some(expected_ty) => expected_ty,
        None => match try_infer_first_lane_type(&current, definitions) {
            Some(inferred) => {
                vector_type_owned = inferred;
                &vector_type_owned
            }
            None => return None,
        },
    };
    if HfaValuePacking::homogeneous_count(vector_type, abi) <= 1 {
        return None;
    }
    let vector = try_vector_operand_constructed(&current, 0, definitions, vector_type)?;
    if let Some(expected_ty) = expected
        && let Some(expected_key) = HfaValuePacking::type_key_of(expected_ty)
        && let Some(actual_key) = HfaValuePacking::type_key_of(&vector.ty)
        && !TypeKey::same_definition(&expected_key, &actual_key)
    {
        return None;
    }
    Some(vector)
}

/// C# `TryInferFirstLaneType`（8982–9005）。
fn try_infer_first_lane_type(
    expression: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> Option<TypeConstraint> {
    if let Some(aggregate) = try_lane_aggregate(expression, 0, definitions)
        && matches!(aggregate.ty, TypeConstraint::ManagedValue { .. })
    {
        return Some(aggregate.ty);
    }
    if let SemanticExpressionKind::Binary { operator, left, .. } = &expression.kind
        && is_add_or_sub(operator).is_some()
        && let Some(left_agg) = try_lane_aggregate(left, 0, definitions)
        && matches!(left_agg.ty, TypeConstraint::ManagedValue { .. })
    {
        return Some(left_agg.ty);
    }
    None
}

/// C# `IsScaleFactor`（9007–9021）。
fn is_scale_factor(
    scalar: &SemanticExpression,
    lifted: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> bool {
    let factor = lane_argument(scalar, definitions);
    if let Some(other) = try_lift_first_lane(&factor, definitions, Some(&lifted.ty), abi)
        && same_aggregate(&other, lifted, definitions)
    {
        return false;
    }
    is_float_lane_expression(&factor)
}

/// C# `TryVectorOperand`（9026–9055）。
fn try_vector_operand_constructed(
    expression: &SemanticExpression,
    index: i32,
    definitions: Option<&DefinitionsMap>,
    vector_type: &TypeConstraint,
) -> Option<SemanticExpression> {
    if let Some(vector) = try_lane_aggregate(expression, index, definitions) {
        return Some(vector);
    }
    let current = lane_argument(expression, definitions);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
    else {
        return None;
    };
    let normalized = is_add_or_sub(operator)?;
    let left_agg = try_lane_aggregate(left, index, definitions)?;
    let right_agg = try_lane_aggregate(right, index, definitions)?;
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(normalized),
            left: Arc::new(left_agg),
            right: Arc::new(right_agg),
        },
        ty: vector_type.clone(),
        evidence: current.evidence.clone(),
    })
}

/// C# `TryComponentwiseNestedOperator`（9061–9130）。
fn try_componentwise_nested_operator_constructed(
    created: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        parameter_types,
        members,
        collection_items,
    } = &created.kind
    else {
        return None;
    };
    if !matches!(created.ty, TypeConstraint::ManagedValue { .. })
        || !matches!(arguments.len(), 2 | 3 | 4)
    {
        return None;
    }
    let mut op: Option<String> = None;
    let mut scalar: Option<SemanticExpression> = None;
    let mut inners: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
    for (index, argument) in arguments.iter().enumerate() {
        let argument = lane_argument(argument, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left: binary_left,
            right: binary_right,
        } = &argument.kind
        else {
            return None;
        };
        let normalized = is_mul_or_div(operator)?;
        let (inner_lane, other) = try_split_lane_and_scalar(
            binary_left,
            binary_right,
            normalized,
            index as i32,
            definitions,
        )?;
        match &op {
            None => op = Some(normalized.to_string()),
            Some(existing) if existing == normalized => {}
            Some(_) => return None,
        }
        inners.push(inner_lane);
        let factor = lane_argument(&other, definitions);
        match &scalar {
            None => scalar = Some(factor),
            Some(existing) if same_peeled(existing, &factor, definitions) => {}
            Some(_) => return None,
        }
    }
    let op_name = op?;
    let mut scalar_expr = scalar?;
    scalar_expr = reduce_splat_scale(&op_name, &scalar_expr, &inners[0], definitions);
    let inner_created = SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: object_type.clone(),
            arguments: Arc::from(inners),
            parameter_types: parameter_types.clone(),
            members: members.clone(),
            collection_items: collection_items.clone(),
        },
        ty: created.ty.clone(),
        evidence: created.evidence.clone(),
    };
    let completed = try_complete_componentwise_operator_constructed(&inner_created, definitions)
        .unwrap_or(inner_created);
    let packed = try_componentwise_operator_constructed(&completed, definitions)
        .or_else(|| try_componentwise_scalar_operator_constructed(&completed, definitions))
        .unwrap_or(completed);
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(op_name.as_str()),
            left: Arc::new(packed),
            right: Arc::new(scalar_expr),
        },
        ty: created.ty.clone(),
        evidence: created.evidence.clone(),
    })
}

/// C# `TrySplitLaneAndScalar`（9132–9157）。
fn try_split_lane_and_scalar(
    left: &SemanticExpression,
    right: &SemanticExpression,
    normalized: &str,
    index: i32,
    definitions: Option<&DefinitionsMap>,
) -> Option<(SemanticExpression, SemanticExpression)> {
    if is_lane_or_nested_lane(left, index, definitions, &mut HashSet::new(), 0) {
        return Some((left.clone(), right.clone()));
    }
    if normalized == "*f"
        && is_lane_or_nested_lane(right, index, definitions, &mut HashSet::new(), 0)
    {
        return Some((right.clone(), left.clone()));
    }
    None
}

/// C# `IsLaneOrNestedLane`（9159–9197）。
fn is_lane_or_nested_lane(
    expression: &SemanticExpression,
    index: i32,
    definitions: Option<&DefinitionsMap>,
    visiting: &mut HashSet<i32>,
    depth: i32,
) -> bool {
    if depth > 64 {
        return false;
    }
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && !visiting.insert(*id)
    {
        return false;
    }
    let current = lane_argument(expression, definitions);
    if try_vector_operand_constructed(&current, index, definitions, &current.ty).is_some() {
        return true;
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
        && let Some(normalized) = is_mul_or_div(operator)
    {
        return is_lane_or_nested_lane(left, index, definitions, visiting, depth + 1)
            || (normalized == "*f"
                && is_lane_or_nested_lane(right, index, definitions, visiting, depth + 1));
    }
    false
}

/// C# `ReduceSplatScale`（9199–9226）。
fn reduce_splat_scale(
    op: &str,
    scalar: &SemanticExpression,
    first_inner: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> SemanticExpression {
    if op != "*f" {
        return scalar.clone();
    }
    let splat = lane_argument(scalar, definitions);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &splat.kind
    else {
        return scalar.clone();
    };
    let Some(splat_op) = is_mul_or_div(operator) else {
        return scalar.clone();
    };
    if splat_op != "*f" {
        return scalar.clone();
    }
    if same_peeled(left, first_inner, definitions)
        && is_float_lane_expression(&lane_argument(right, definitions))
    {
        return (**right).clone();
    }
    if same_peeled(right, first_inner, definitions)
        && is_float_lane_expression(&lane_argument(left, definitions))
    {
        return (**left).clone();
    }
    scalar.clone()
}

/// C# `SamePeeled`（9228–9233）。
fn same_peeled(
    left: &SemanticExpression,
    right: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> bool {
    same_aggregate(left, right, definitions)
        || lane_argument(left, definitions) == lane_argument(right, definitions)
}

/// C# `TrySplatScalarStore`（9241–9288）。
fn try_splat_scalar_store(
    target: &SemanticExpression,
    value: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    evidence: &EvidenceSet,
    locals: Option<&HashMap<i32, TypeConstraint>>,
    doubled_splat_locals: Option<&HashSet<i32>>,
) -> Option<Arc<SemanticExpression>> {
    if !matches!(target.ty, TypeConstraint::ManagedValue { .. }) {
        return None;
    }
    let count = HfaValuePacking::homogeneous_count(&target.ty, abi);
    let doubled_half = if let SemanticExpressionKind::Local { id, .. } = &target.kind {
        doubled_splat_locals.is_some_and(|locals_set| locals_set.contains(id))
    } else {
        false
    };
    if count > 1
        && let Some(locals_map) = locals
        && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup"))
        && let TypeConstraint::Float {
            width: register_bits,
            ..
        } = &value.ty
        && matches!(*register_bits, 64 | 128)
        && (*register_bits / 32 >= count || (doubled_half && *register_bits == 64 && count == 4))
        && let Some(broadcast) = try_lane_splat(value, locals_map, evidence, None)
        && matches!(broadcast.ty, TypeConstraint::Float { width, .. } if width <= 32)
    {
        return HfaValuePacking::create(&target.ty, &vec![broadcast; count as usize], evidence);
    }
    if count <= 1
        || HfaValuePacking::is_packed_value_with_abi(value, &target.ty, abi)
        || !is_splat_immediate(value)
    {
        return None;
    }
    let element = HfaValuePacking::element_type(&target.ty, abi, evidence);
    let lane = if let SemanticExpressionKind::Constant {
        value: ConstValue::F64(number),
        ..
    } = &value.kind
    {
        SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::F32(*number as f32),
                written_to_register: false,
            },
            ty: element.clone(),
            evidence: evidence.clone(),
        }
    } else {
        value.clone()
    };
    HfaValuePacking::create(&target.ty, &vec![lane; count as usize], evidence)
}

/// C# `IsSplatImmediate`（9290–9291）。
fn is_splat_immediate(value: &SemanticExpression) -> bool {
    matches!(&value.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::F32(_) | ConstValue::F64(_)))
}

/// C# `TryRetypeHomogeneousConstruction`（9299–9321）。
fn try_retype_homogeneous_construction(
    target: &SemanticExpression,
    value: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    let abi = abi?;
    let TypeConstraint::ManagedValue { ty: wanted, .. } = &target.ty else {
        return None;
    };
    let SemanticExpressionKind::NewObject {
        object_type: built,
        arguments,
        members,
        ..
    } = &value.kind
    else {
        return None;
    };
    if !members.is_empty()
        || !matches!(value.ty, TypeConstraint::ManagedValue { .. })
        || TypeKey::same_definition(wanted, built)
    {
        return None;
    }
    let count = HfaValuePacking::homogeneous_count(&target.ty, Some(abi));
    if count <= 1 || arguments.len() != count as usize {
        return None;
    }
    if abi.classify(&target.ty) != abi.classify(&value.ty) {
        return None;
    }
    HfaValuePacking::create(&target.ty, arguments, evidence)
}

/// C# `TryFirstLaneScalarStore`（9328–9360）。
fn try_first_lane_scalar_store(
    target: &SemanticExpression,
    value: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    locals: &HashMap<i32, TypeConstraint>,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    if !matches!(target.ty, TypeConstraint::ManagedValue { .. }) {
        return None;
    }
    let count = HfaValuePacking::homogeneous_count(&target.ty, abi);
    if count <= 1
        || HfaValuePacking::is_packed_value_with_abi(value, &target.ty, abi)
        || !is_first_lane_scalar(value, locals)
    {
        return None;
    }
    let element = HfaValuePacking::element_type(&target.ty, abi, evidence);
    let mut lanes: Vec<SemanticExpression> = Vec::with_capacity(count as usize);
    lanes.push(
        if matches!(&value.ty, TypeConstraint::Float { width, .. } if *width <= 32) {
            value.clone()
        } else {
            SemanticExpression {
                kind: value.kind.clone(),
                ty: element.clone(),
                evidence: value.evidence.clone(),
            }
        },
    );
    let zero = HfaValuePacking::zero(&element, evidence);
    for _ in 1..count {
        lanes.push(zero.clone());
    }
    HfaValuePacking::create(&target.ty, &lanes, evidence)
}

/// C# `IsFirstLaneScalar`（9362–9371）。
fn is_first_lane_scalar(value: &SemanticExpression, locals: &HashMap<i32, TypeConstraint>) -> bool {
    if is_scalar_float32(value, locals) {
        return true;
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &value.kind
    {
        return matches!(
            operator.as_ref(),
            "+" | "+f" | "-" | "-f" | "*" | "*f" | "/" | "/f"
        ) && is_scalar_float32(left, locals)
            && is_scalar_float32(right, locals);
    }
    false
}

/// C# `TryPackedFromScalarRegister`（9900–9927）。
fn try_packed_from_scalar_register_constructed(
    created: &SemanticExpression,
    definitions: Option<&DefinitionsMap>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind else {
        return None;
    };
    if arguments.len() < 2 || !matches!(created.ty, TypeConstraint::ManagedValue { .. }) {
        return None;
    }
    let first = arguments[0].clone();
    for (index, argument) in arguments.iter().enumerate().skip(1) {
        let Some(source) = try_part_source(argument, index as i32, definitions) else {
            return None;
        };
        if !same_aggregate(&source, &first, definitions) {
            return None;
        }
    }
    if matches!(first.ty, TypeConstraint::ManagedValue { .. }) {
        return Some(first);
    }
    Some(
        try_lift_first_lane(&first, definitions, Some(&created.ty), None).unwrap_or_else(|| {
            SemanticExpression {
                kind: first.kind.clone(),
                ty: created.ty.clone(),
                evidence: first.evidence.clone(),
            }
        }),
    )
}

/// C# `TryWidenFromSmallerAggregate`（10012–10057）。
fn try_widen_from_smaller_aggregate_constructed(
    created: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: Option<&DefinitionsMap>,
    parts: Option<&dyn IValueTypePartLookup>,
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind else {
        return None;
    };
    let destination = HfaValuePacking::homogeneous_count(&created.ty, abi);
    if destination <= 1 {
        return None;
    }
    if let Some(packed) = try_packed_source(&arguments[0], abi, destination)
        && trailing_args_are_placeholders_or_lanes_of_constructed(arguments, &packed, parts)
    {
        return Some(packed);
    }
    if let Some(source) = try_part_source(&arguments[0], 0, definitions) {
        let count = HfaValuePacking::homogeneous_count(&source.ty, abi);
        if count > 1 && count <= destination && count as usize <= arguments.len() {
            let mut ok = true;
            for index in 1..count as usize {
                match try_part_source(&arguments[index], index as i32, definitions) {
                    Some(next) if same_source_expr(&next, &source) => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok
                && arguments
                    .iter()
                    .skip(count as usize)
                    .all(HfaValuePacking::is_placeholder_component)
            {
                return Some(source);
            }
        }
    }
    try_field_source_constructed(arguments, abi, destination, definitions, parts)
}

/// C# `TryPackedSource`（10059–10072）。
fn try_packed_source(
    expression: &SemanticExpression,
    abi: Option<&dyn AbiLayoutClassifier>,
    destination: i32,
) -> Option<SemanticExpression> {
    let source = HfaValuePacking::homogeneous_count(&expression.ty, abi);
    if source > 1
        && source < destination
        && HfaValuePacking::type_key_of(&expression.ty).is_some()
        && !matches!(
            expression.kind,
            SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Unknown { .. }
        )
    {
        Some(expression.clone())
    } else {
        None
    }
}

/// C# `TrailingArgsArePlaceholdersOrLanesOf`（10078–10094）。
fn trailing_args_are_placeholders_or_lanes_of_constructed(
    arguments: &[SemanticExpression],
    packed: &SemanticExpression,
    parts: Option<&dyn IValueTypePartLookup>,
) -> bool {
    arguments
        .iter()
        .skip(1)
        .enumerate()
        .all(|(offset, argument)| {
            HfaValuePacking::is_placeholder_component(argument)
                || is_lane_of_packed_constructed(argument, packed, (offset + 1) as i32, parts)
        })
}

/// C# 另一 overload 的 `IsLaneOf(expression, source, index, parts)`（10100–10115）。
fn is_lane_of_packed_constructed(
    expression: &SemanticExpression,
    source: &SemanticExpression,
    index: i32,
    parts: Option<&dyn IValueTypePartLookup>,
) -> bool {
    if let Some(from) = try_part_source(expression, index, None)
        && same_source_expr(&from, source)
    {
        return true;
    }
    if index <= 0 {
        return false;
    }
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &expression.kind
    {
        return is_lane_field_constructed(key, index, parts) && same_source_expr(receiver, source);
    }
    false
}

/// C# `IsLaneField`（10120–10124）。
fn is_lane_field_constructed(
    key: &FieldKey,
    index: i32,
    parts: Option<&dyn IValueTypePartLookup>,
) -> bool {
    let has_layout = parts.and_then(|parts| {
        parts.find_instance_field_by_layout_index(&key.declaring_type, 0, Some(&key.declaring_type))
    });
    match has_layout {
        None => is_lane_name(&key.name, index),
        Some(_) => parts
            .and_then(|parts| {
                parts.find_instance_field_by_layout_index(
                    &key.declaring_type,
                    index,
                    Some(&key.declaring_type),
                )
            })
            .is_some_and(|placed| placed.key.name == key.name),
    }
}

/// C# `TryFieldSource`（10151–10183）。
fn try_field_source_constructed(
    arguments: &[SemanticExpression],
    abi: Option<&dyn AbiLayoutClassifier>,
    destination: i32,
    definitions: Option<&DefinitionsMap>,
    parts: Option<&dyn IValueTypePartLookup>,
) -> Option<SemanticExpression> {
    let first = lane_argument(&arguments[0], definitions);
    let SemanticExpressionKind::Field {
        receiver: Some(receiver),
        ..
    } = &first.kind
    else {
        return None;
    };
    let receiver = (**receiver).clone();
    let count = HfaValuePacking::homogeneous_count(&receiver.ty, abi);
    if count <= 1 || count > destination || count as usize > arguments.len() {
        return None;
    }
    for index in 0..count as usize {
        let field_arg = lane_argument(&arguments[index], definitions);
        let SemanticExpressionKind::Field {
            key: field_key,
            receiver: Some(field_receiver),
            ..
        } = &field_arg.kind
        else {
            return None;
        };
        if !is_lane_field_constructed(field_key, index as i32, parts)
            || !same_source_expr(&receiver, field_receiver)
        {
            return None;
        }
    }
    if arguments
        .iter()
        .skip(count as usize)
        .all(HfaValuePacking::is_placeholder_component)
    {
        Some(receiver)
    } else {
        None
    }
}
