//! Port of `IncomingStackArgumentFolding` from
//! `Khymics.Decompiler/Semantics/IncomingStackArgumentFolding.cs`:
//! 把 AAPCS64 溢出到入口栈上的入参从丢失的帧基址读回收成形参。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, MemoryRegion, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionRewrite, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::call_abi;
use khymics_frontend::disasm::aapcs64_models::{
    Aapcs64HiddenArgumentKind, Aapcs64Location, Aapcs64LocationKind, Aapcs64MethodSignature,
    Aapcs64Parameter, Aapcs64Type, Aapcs64TypeKind,
};

use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::register_lanes::RegisterLanes;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dump::SemanticDump;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    AbiLayoutClassifier, IInstanceFieldLookup, is_two_register_aggregate,
};
use khymics_core::ir::SemanticExpressionWalk;

use std::collections::HashSet;

/// `RegisterLanes.LaneBytes`.
pub const LANE_BYTES: i32 = 8;

struct PackedFieldWord {
    receiver: Arc<SemanticExpression>,
    owner: TypeKey,
    base_offset: i64,
    word_bytes: i32,
}

pub struct IncomingStackArgumentFolding;

impl IncomingStackArgumentFolding {
    /// 只按签名排出落在入口栈上的形参：形参下标、相对入口 sp 的位移、字节数、是否间接传。
    pub fn stack_locations(
        is_static: bool,
        return_type: &TypeConstraint,
        parameters: &[(i32, String, TypeConstraint)],
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Vec<(i32, i64, i32, bool)> {
        if parameters.is_empty()
            || (abi.is_none()
                && parameters
                    .iter()
                    .any(|parameter| !Self::can_fallback_classify(&parameter.2)))
        {
            return Vec::new();
        }

        let signature = Self::signature(is_static, return_type, parameters, abi);
        let users: Vec<_> = call_abi::classify(&signature)
            .parameters
            .into_iter()
            .filter(|entry| entry.parameter.hidden_kind == Aapcs64HiddenArgumentKind::None)
            .collect();
        if users.len() != parameters.len() {
            return Vec::new();
        }

        let mut homes: Vec<(i32, i64, i32, bool)> = Vec::new();
        for (index, entry) in users.iter().enumerate() {
            let location = &entry.location;
            if matches!(
                location.kind,
                Aapcs64LocationKind::Stack | Aapcs64LocationKind::IndirectStack
            ) && let Some(offset) = location.stack_offset
            {
                let indirect = location.kind == Aapcs64LocationKind::IndirectStack;
                homes.push((
                    parameters[index].0,
                    offset as i64,
                    if indirect { LANE_BYTES } else { location.size },
                    indirect,
                ));
            }
        }

        homes
    }

    /// 只按签名排出每个形参交在哪里（寄存器名或入口栈位移）。
    pub fn parameter_locations(
        is_static: bool,
        return_type: &TypeConstraint,
        parameters: &[(i32, String, TypeConstraint)],
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Vec<(i32, Aapcs64Location)> {
        if parameters.is_empty()
            || (abi.is_none()
                && parameters
                    .iter()
                    .any(|parameter| !Self::can_fallback_classify(&parameter.2)))
        {
            return Vec::new();
        }

        let signature = Self::signature(is_static, return_type, parameters, abi);
        let users: Vec<_> = call_abi::classify(&signature)
            .parameters
            .into_iter()
            .filter(|entry| entry.parameter.hidden_kind == Aapcs64HiddenArgumentKind::None)
            .collect();
        if users.len() != parameters.len() {
            return Vec::new();
        }

        users
            .into_iter()
            .enumerate()
            .map(|(index, entry)| (parameters[index].0, entry.location))
            .collect()
    }

    fn signature(
        is_static: bool,
        return_type: &TypeConstraint,
        parameters: &[(i32, String, TypeConstraint)],
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Aapcs64MethodSignature {
        let mut signature = Aapcs64MethodSignature::new(
            Self::classify(return_type, abi),
            parameters
                .iter()
                .map(|parameter| {
                    Aapcs64Parameter::new(
                        parameter.1.clone(),
                        Self::classify_parameter(&parameter.2, abi),
                    )
                })
                .collect(),
        );
        signature.has_this = !is_static;
        signature
    }

    fn classify(ty: &TypeConstraint, abi: Option<&dyn AbiLayoutClassifier>) -> Aapcs64Type {
        match abi {
            Some(abi) => abi.classify(ty),
            None => Self::fallback_classify(ty),
        }
    }

    /// 形参按值传的形状：不是 HFA 的 9–16 字节值类型占两个通用寄存器。
    fn classify_parameter(
        ty: &TypeConstraint,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Aapcs64Type {
        match abi {
            Some(abi) => abi.classify_parameter(ty),
            None => Self::fallback_classify(ty),
        }
    }

    /// 没有画像分类器时，只认约束自己就能定寄存器族的类型。
    fn can_fallback_classify(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer { .. }
            | TypeConstraint::Float { .. }
            | TypeConstraint::Enum { .. }
            | TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => true,
            TypeConstraint::ManagedValue { ty: key, .. } => Self::is_system_numeric_primitive(key),
            _ => false,
        }
    }

    fn fallback_classify(ty: &TypeConstraint) -> Aapcs64Type {
        match ty {
            TypeConstraint::Float { width: 32, .. } => Aapcs64Type::float32(),
            TypeConstraint::Float { .. } => Aapcs64Type::float64(),
            TypeConstraint::Integer { width, .. } if *width <= 32 => Aapcs64Type::int32(),
            TypeConstraint::Integer { .. } => Aapcs64Type::int64(),
            TypeConstraint::Enum { underlying, .. } if matches!(underlying.as_ref(), TypeConstraint::Integer { width, .. } if *width <= 32) => {
                Aapcs64Type::int32()
            }
            TypeConstraint::Enum { .. } => Aapcs64Type::int64(),
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Single" =>
            {
                Aapcs64Type::float32()
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Double" =>
            {
                Aapcs64Type::float64()
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System"
                    && matches!(
                        key.name.as_ref(),
                        "Boolean" | "SByte" | "Byte" | "Int16" | "UInt16" | "Int32" | "UInt32"
                    ) =>
            {
                Aapcs64Type::int32()
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Int64" | "UInt64" | "IntPtr" | "UIntPtr") =>
            {
                Aapcs64Type::int64()
            }
            _ => Aapcs64Type::pointer(),
        }
    }

    fn is_system_numeric_primitive(key: &khymics_core::model::TypeKey) -> bool {
        key.namespace.as_ref() == "System"
            && matches!(
                key.name.as_ref(),
                "Boolean"
                    | "SByte"
                    | "Byte"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "IntPtr"
                    | "UIntPtr"
                    | "Single"
                    | "Double"
                    | "Char"
            )
    }
}

/// C# `IncomingStackArgumentFoldingResult`。
#[derive(Clone, Debug)]
pub struct IncomingStackArgumentFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// C# `IncomingStackLayout`（偏移 → 形参与该槽占位字节数）。
#[derive(Clone, Debug, Default)]
pub struct IncomingStackLayout {
    pub slots: IndexMap<i64, Arc<SemanticExpression>>,
    pub held: IndexMap<i64, i32>,
}

/// 按值落在入口栈上的一颗 HFA 形参：起点、每路宽、路数。
#[derive(Clone)]
struct StackHfa {
    start: i64,
    width: i32,
    count: i32,
    parameter: Arc<SemanticExpression>,
}

impl StackHfa {
    /// 入口偏移 `offset` 落在第几路上；不在这颗形参里、或不在路的起点上为 None。
    fn lane_at(&self, offset: i64) -> Option<i32> {
        if offset >= self.start
            && offset < self.start + i64::from(self.width) * i64::from(self.count)
            && (offset - self.start) % i64::from(self.width) == 0
        {
            Some(((offset - self.start) / i64::from(self.width)) as i32)
        } else {
            None
        }
    }
}

const LIVE_IN_PREFIX: &str = "未绑定的 SSA live-in ";

type Slots = IndexMap<i64, Arc<SemanticExpression>>;
type Held = IndexMap<i64, i32>;

#[derive(Clone)]
struct SplitStackTail {
    start: i64,
    head_bytes: i64,
    tail_size: i64,
    parameter: Arc<SemanticExpression>,
}

impl IncomingStackArgumentFolding {
    /// 把 AAPCS64 溢出到入口栈上的入参从丢失的帧基址读回收成形参。
    /// 超过 `x0–x7` / `v0–v7` 的整数、指针、间接大结构体落在调用方 `sp` 上。
    pub fn apply(
        method: &SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> IncomingStackArgumentFoldingResult {
        let Some((slots, held, lanes, high_words)) =
            Self::try_stack_parameters(method, abi, fields)
        else {
            return IncomingStackArgumentFoldingResult {
                method: method.clone(),
                folded: 0,
            };
        };

        let assignments = SemanticDefinitions::collect(method);
        let split_homes = Self::arm32_split_aggregate_homes(method, abi);
        let split_tails = Self::arm32_split_stack_tails(method, abi, fields);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let folded = std::cell::Cell::new(0i32);
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            if !split_homes.is_empty() {
                let before = statements.len();
                statements.retain(|statement| {
                    !Self::is_arm32_split_spill(statement, &assignments, &slots, &split_homes)
                });
                if statements.len() != before {
                    changed = true;
                    folded.set(folded.get() + 1);
                }
            }
            for index in 0..statements.len() {
                let next = SemanticExpressionRewrite::statement(
                    &statements[index],
                    &|expression: Arc<SemanticExpression>| {
                        let parameter = if let Some(p) = Self::try_rewrite_pair_lane(
                            &expression,
                            &assignments,
                            &slots,
                            &held,
                            &lanes,
                            &high_words,
                        ) {
                            Some(p)
                        } else {
                            Self::try_rewrite_load(
                                &expression,
                                &assignments,
                                &slots,
                                &held,
                                &lanes,
                                &high_words,
                                &split_tails,
                                fields,
                            )
                        };
                        match parameter {
                            Some(parameter) => {
                                folded.set(folded.get() + 1);
                                parameter
                            }
                            None => expression,
                        }
                    },
                    false,
                );
                if next == statements[index] {
                    continue;
                }
                statements[index] = next;
                changed = true;
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        let recovered = if folded.get() == 0 {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        };
        let mut packed_folded = 0i32;
        let recovered = Self::fold_packed_field_word_loads(
            &recovered,
            &slots,
            &held,
            fields,
            &mut packed_folded,
        );
        if folded.get() == 0 && packed_folded == 0 {
            return IncomingStackArgumentFoldingResult {
                method: method.clone(),
                folded: 0,
            };
        }
        let cleaned = Self::substitute_byref_parameter_aliases(
            &Self::drop_unused_lost_frame_opens(&recovered),
        );
        IncomingStackArgumentFoldingResult {
            method: cleaned,
            folded: folded.get() + packed_folded,
        }
    }

    /// 入栈传递的 `ref` / `out` 形参从入口栈格读入寄存器后，语义 IR 会落成
    /// `assign xK = param`；将全部单定义别名直接代回 `method` 的形参节点本身。
    fn substitute_byref_parameter_aliases(method: &SemanticMethod) -> SemanticMethod {
        let mut assign_counts: std::collections::HashMap<i32, i32> =
            std::collections::HashMap::new();
        let mut candidate_aliases: std::collections::HashMap<i32, Arc<SemanticExpression>> =
            std::collections::HashMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *assign_counts.entry(*id).or_default() += 1;
                if ByRefParameterAccessFolding::is_by_ref(value) {
                    candidate_aliases.insert(*id, value.clone());
                }
            }
        }
        if candidate_aliases.is_empty() {
            return method.clone();
        }
        let aliases: std::collections::HashMap<i32, Arc<SemanticExpression>> = candidate_aliases
            .into_iter()
            .filter(|(id, _)| assign_counts.get(id).copied().unwrap_or(0) == 1)
            .collect();
        if aliases.is_empty() {
            return method.clone();
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && aliases.contains_key(id)
                {
                    changed = true;
                    continue;
                }
                let mapped = SemanticExpressionRewrite::statement(
                    stmt,
                    &|expression: Arc<SemanticExpression>| {
                        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                            && let Some(param) = aliases.get(id)
                        {
                            param.clone()
                        } else {
                            expression
                        }
                    },
                    false,
                );
                if mapped != *stmt {
                    changed = true;
                }
                statements.push(mapped);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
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

    /// 隐藏实参也会落在入口栈上：末尾的 `const MethodInfo* method`（和它前面完全
    /// 共享的 `il2cppRetVal`）在入口 sp 的固定位移上。在降层收尾时做。
    pub fn bind_hidden_arguments(
        method: &SemanticMethod,
        runtime_method: Option<i64>,
        shared_return: Option<i64>,
    ) -> SemanticMethod {
        let trace_hidden = crate::cached_env!("IL2CPP_TRACE_HIDDENARGS") == Some("1");
        if trace_hidden {
            eprintln!(
                "[hidden-args] {} methodinfo@{} retval@{}",
                method.method,
                runtime_method
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".into()),
                shared_return
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".into())
            );
        }
        if runtime_method.is_none() && shared_return.is_none() {
            return method.clone();
        }

        let assignments = SemanticDefinitions::collect(method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let next = SemanticExpressionRewrite::statement(
                    &statements[index],
                    &|expression: Arc<SemanticExpression>| {
                        Self::hidden_argument(
                            &expression,
                            &assignments,
                            runtime_method,
                            shared_return,
                            trace_hidden,
                        )
                    },
                    false,
                );
                if !next.ptr_eq(&statements[index]) {
                    statements[index] = next;
                    changed = true;
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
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

    fn hidden_argument(
        expression: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        runtime_method: Option<i64>,
        shared_return: Option<i64>,
        trace_hidden: bool,
    ) -> Arc<SemanticExpression> {
        // 一次 8 字节的读正好落在那一格上；成对读的第 k 路按 +8k 算。
        let offset: i64 = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                access_width,
                arguments,
                ..
            } if name.as_ref() == "load.unknown" && matches!(access_width, 0 | 8) => {
                match Self::try_load_entry_offset(expression, assignments) {
                    Some(offset) => offset,
                    None => return expression.clone(),
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                access_width,
                arguments,
                ..
            } if name.as_ref() == "load.compound_part"
                && *access_width == LANE_BYTES
                && arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1])
                    .is_some_and(|k| (0..=1).contains(&k)) =>
            {
                let k = SemanticConstants::try_int64(&arguments[1]).unwrap();
                let token =
                    SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), assignments);
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name: pair_name,
                    access_width: pair_width,
                    ..
                } = &token.kind
                else {
                    return expression.clone();
                };
                if pair_name.as_ref() != "load.compound" || !matches!(pair_width, 0 | 16) {
                    return expression.clone();
                }
                match Self::try_load_entry_offset(&token, assignments) {
                    Some(start) => start + k * i64::from(LANE_BYTES),
                    None => return expression.clone(),
                }
            }
            _ => return expression.clone(),
        };

        if trace_hidden {
            eprintln!(
                "[hidden-args]   入口栈 +{offset}：{}",
                SemanticDump::expression(expression)
            );
        }

        if runtime_method == Some(offset) {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("runtime.methodinfo"),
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
                ty: TypeConstraint::ManagedReference {
                    ty: Some(TypeKey::new("mscorlib", "System.Reflection", "MethodInfo")),
                    evidence: expression.evidence.clone(),
                },
                evidence: expression.evidence.clone(),
            });
        }

        if shared_return == Some(offset) {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("runtime.shared_return"),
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
                ty: TypeConstraint::NativePointer {
                    pointee: None,
                    address_space: MemoryRegion::UnknownHeap,
                    evidence: expression.evidence.clone(),
                },
                evidence: expression.evidence.clone(),
            });
        }

        expression.clone()
    }

    /// 本方法经栈传进来的形参：相对入口 sp 的位移 → 形参。算不出时为空。
    pub fn stack_parameters(
        method: &SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Option<Slots> {
        Self::try_stack_parameters(method, abi, None).map(|(slots, _, _, _)| slots)
    }

    /// 落在入口栈上的形参：相对入口 sp 的位移 → 形参（交回方法体里的那颗形参）。
    pub fn stack_parameter_slots(
        method: &SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Slots {
        match Self::try_stack_parameters(method, abi, fields) {
            Some((slots, _, _, _)) => {
                let declared: std::collections::HashMap<i32, Arc<SemanticExpression>> = method
                    .parameters
                    .iter()
                    .filter_map(|p| match &p.kind {
                        SemanticExpressionKind::Parameter { index, .. } => {
                            Some((*index, Arc::new(p.clone())))
                        }
                        _ => None,
                    })
                    .collect();
                slots
                    .into_iter()
                    .filter_map(|(offset, param)| {
                        let SemanticExpressionKind::Parameter { index, .. } = &param.kind else {
                            return None;
                        };
                        declared.get(index).map(|decl| (offset, decl.clone()))
                    })
                    .collect()
            }
            None => Slots::new(),
        }
    }

    /// 计算当前方法的 AAPCS64 入栈实参字节布局；无栈传实参或无法分类时返回 None。
    pub fn try_incoming_stack_layout(
        method: &SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<IncomingStackLayout> {
        Self::try_stack_parameters(method, abi, fields)
            .map(|(slots, held, _, _)| IncomingStackLayout { slots, held })
    }

    /// 宽读指令指向当前方法入口栈传实参区时，算出相对入口 `sp` 的偏移。
    pub fn try_incoming_load_offset(
        load: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i64> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &load.kind else {
            return None;
        };
        if !Self::is_incoming_load(name) {
            return None;
        }
        Self::try_load_entry_offset(load, assignments)
    }

    fn try_stack_parameters(
        method: &SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<(Slots, Held, Vec<StackHfa>, Slots)> {
        let mut slots: Slots = IndexMap::new();
        let mut held: Held = IndexMap::new();
        let mut lanes: Vec<StackHfa> = Vec::new();
        let mut high_words: Slots = IndexMap::new();
        if method.parameters.is_empty() {
            return None;
        }
        let param_tuples: Vec<(i32, String, TypeConstraint)> = method
            .parameters
            .iter()
            .map(|p| match &p.kind {
                SemanticExpressionKind::Parameter { index, name } => {
                    (*index, name.to_string(), p.ty.clone())
                }
                _ => (0, String::new(), p.ty.clone()),
            })
            .collect();
        if abi.is_none()
            && param_tuples
                .iter()
                .any(|parameter| !Self::can_fallback_classify(&parameter.2))
        {
            return None;
        }

        let signature = Self::signature(method.is_static, &method.return_type, &param_tuples, abi);
        let layout = call_abi::classify(&signature);
        let users: Vec<_> = layout
            .parameters
            .into_iter()
            .filter(|entry| entry.parameter.hidden_kind == Aapcs64HiddenArgumentKind::None)
            .collect();
        if users.len() != method.parameters.len() {
            return None;
        }

        for (index, entry) in users.iter().enumerate() {
            let location = &entry.location;
            let (offset, indirect) = match location.kind {
                Aapcs64LocationKind::Stack => (location.stack_offset? as i64, false),
                Aapcs64LocationKind::IndirectStack => (location.stack_offset? as i64, true),
                Aapcs64LocationKind::GeneralRegisters
                    if khymics_frontend::disasm::call_abi::is_arm32()
                        && location.stack_offset.is_some()
                        && !location.registers.is_empty()
                        && location.size > (location.registers.len() as i32) * 4 =>
                {
                    // AAPCS32 大结构体按值拆开：前几个字在通用寄存器，余下的在入口栈。
                    // 被调方把它们拷到入口 sp 紧下方，和栈上余部连成完整的形参栈副本。
                    let register_bytes = location.registers.len() as i64 * 4;
                    (location.stack_offset? as i64 - register_bytes, false)
                }
                _ => continue,
            };

            let body_param = Self::body_parameter(
                &Arc::new(method.parameters[index].clone()),
                fields,
                &method.method.declaring_type,
            );
            if slots.insert(offset, body_param).is_some() {
                return None;
            }
            let held_size = if indirect {
                if call_abi::is_arm32() {
                    4
                } else {
                    LANE_BYTES
                }
            } else if call_abi::is_arm32()
                && location.kind == Aapcs64LocationKind::Stack
            {
                (location.size.max(1) + 3) & !3
            } else {
                location.size
            };
            held.insert(offset, held_size);

            let type_ = &entry.parameter.type_;
            if !indirect && is_two_register_aggregate(Some(type_)) {
                high_words.insert(
                    offset + i64::from(LANE_BYTES),
                    Arc::new(method.parameters[index].clone()),
                );
            }

            if !indirect && type_.is_homogeneous_aggregate() {
                let lane_width = match type_.homogeneous_element_kind {
                    Some(Aapcs64TypeKind::Float16) => 2,
                    Some(Aapcs64TypeKind::Float32) => 4,
                    Some(Aapcs64TypeKind::Float64) | Some(Aapcs64TypeKind::Vector64) => 8,
                    Some(Aapcs64TypeKind::Vector128) => 16,
                    _ => 4,
                };
                lanes.push(StackHfa {
                    start: offset,
                    width: lane_width,
                    count: type_.homogeneous_element_count,
                    parameter: Arc::new(method.parameters[index].clone()),
                });
            }
        }

        if slots.is_empty() {
            None
        } else {
            Some((slots, held, lanes, high_words))
        }
    }

    /// AAPCS32 按值拆开的大结构体形参：栈副本基址相对入口 sp 的偏移与寄存器字数。
    fn arm32_split_aggregate_homes(
        method: &SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Vec<(i64, i64)> {
        if !khymics_frontend::disasm::call_abi::is_arm32() || method.parameters.is_empty() {
            return Vec::new();
        }
        let param_tuples: Vec<(i32, String, TypeConstraint)> = method
            .parameters
            .iter()
            .map(|p| match &p.kind {
                SemanticExpressionKind::Parameter { index, name } => {
                    (*index, name.to_string(), p.ty.clone())
                }
                _ => (0, String::new(), p.ty.clone()),
            })
            .collect();
        if abi.is_none()
            && param_tuples
                .iter()
                .any(|parameter| !Self::can_fallback_classify(&parameter.2))
        {
            return Vec::new();
        }
        let signature = Self::signature(method.is_static, &method.return_type, &param_tuples, abi);
        let layout = call_abi::classify(&signature);
        let users: Vec<_> = layout
            .parameters
            .into_iter()
            .filter(|entry| entry.parameter.hidden_kind == Aapcs64HiddenArgumentKind::None)
            .collect();
        if users.len() != method.parameters.len() {
            return Vec::new();
        }
        let mut homes = Vec::new();
        for entry in users.iter() {
            let location = &entry.location;
            if location.kind == Aapcs64LocationKind::GeneralRegisters
                && !location.registers.is_empty()
                && location.size > (location.registers.len() as i32) * 4
                && let Some(stack_offset) = location.stack_offset
            {
                let register_bytes = location.registers.len() as i64 * 4;
                homes.push((stack_offset as i64 - register_bytes, register_bytes));
            }
        }
        homes
    }

    /// AAPCS32 寄存器/栈分裂聚合的栈尾：栈尾起点、头部寄存器字节数、尾部字节数与形参。
    fn arm32_split_stack_tails(
        method: &SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Vec<SplitStackTail> {
        if !khymics_frontend::disasm::call_abi::is_arm32() || method.parameters.is_empty() {
            return Vec::new();
        }
        let param_tuples: Vec<(i32, String, TypeConstraint)> = method
            .parameters
            .iter()
            .map(|p| match &p.kind {
                SemanticExpressionKind::Parameter { index, name } => {
                    (*index, name.to_string(), p.ty.clone())
                }
                _ => (0, String::new(), p.ty.clone()),
            })
            .collect();
        if abi.is_none()
            && param_tuples
                .iter()
                .any(|parameter| !Self::can_fallback_classify(&parameter.2))
        {
            return Vec::new();
        }
        let signature = Self::signature(method.is_static, &method.return_type, &param_tuples, abi);
        let layout = call_abi::classify(&signature);
        let users: Vec<_> = layout
            .parameters
            .into_iter()
            .filter(|entry| entry.parameter.hidden_kind == Aapcs64HiddenArgumentKind::None)
            .collect();
        if users.len() != method.parameters.len() {
            return Vec::new();
        }
        let mut tails = Vec::new();
        for (index, entry) in users.iter().enumerate() {
            let location = &entry.location;
            if location.kind == Aapcs64LocationKind::GeneralRegisters
                && !location.registers.is_empty()
                && location.size > (location.registers.len() as i32) * 4
                && let Some(stack_offset) = location.stack_offset
            {
                let head_bytes = location.registers.len() as i64 * 4;
                let tail_size = (location.size as i64 - head_bytes).max(0);
                if tail_size > 0 {
                    let parameter = Self::body_parameter(
                        &Arc::new(method.parameters[index].clone()),
                        fields,
                        &method.method.declaring_type,
                    );
                    tails.push(SplitStackTail {
                        start: stack_offset as i64,
                        head_bytes,
                        tail_size,
                        parameter,
                    });
                }
            }
        }
        tails
    }

    fn is_arm32_split_spill(
        statement: &SemanticStatement,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        slots: &Slots,
        homes: &[(i64, i64)],
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            value_count,
            arguments,
            ..
        } = &statement.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "store.compound" | "store.unknown") || *value_count <= 0 {
            return false;
        }
        let count = *value_count as usize;
        if arguments.len() < count + 1 || arguments.len() > count + 2 {
            return false;
        }
        let Some(mut offset) = Self::try_entry_pointer_offset(&arguments[count], assignments) else {
            return false;
        };
        if arguments.len() == count + 2 {
            let Some(delta) = SemanticConstants::try_int64(&arguments[count + 1]) else {
                return false;
            };
            offset += delta;
        }
        let Some((_, register_bytes)) = homes.iter().find(|(home, _)| *home == offset) else {
            return false;
        };
        let store_bytes: i32 = arguments[..count]
            .iter()
            .map(|value| Self::value_bytes(&value.ty).max(0))
            .sum();
        if store_bytes as i64 > *register_bytes {
            return false;
        }
        let Some(parameter) = slots.get(&offset) else {
            return false;
        };
        let SemanticExpressionKind::Parameter { index, .. } = &parameter.kind else {
            return false;
        };
        arguments[..count]
            .iter()
            .all(|value| Self::is_parameter_word(value, *index))
    }

    fn is_parameter_word(expression: &SemanticExpression, index: i32) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index: found, .. } => *found == index,
            SemanticExpressionKind::Unary { operand, .. } => Self::is_parameter_word(operand, index),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "load.register_lane" | "load.compound_part" | "copy" | "bit_cast"
            ) && !arguments.is_empty() =>
            {
                Self::is_parameter_word(&arguments[0], index)
            }
            _ => false,
        }
    }

    fn try_rewrite_load(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        slots: &Slots,
        held: &Held,
        lanes: &[StackHfa],
        high_words: &Slots,
        split_tails: &[SplitStackTail],
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !Self::is_incoming_load(name) || arguments.is_empty() {
            return None;
        }
        let offset = Self::try_load_entry_offset(expression, assignments)?;

        // HFA/HVA 的第 k 路（含 k == 0！）：必须在 whole 匹配之前先拦截。
        for hfa in lanes {
            if let Some(lane) = hfa.lane_at(offset)
                && *access_width == hfa.width
            {
                return Some(Self::lane(hfa, lane, &expression.evidence));
            }
        }

        if let Some(whole) = slots.get(&offset)
            && {
                let arm32_stack_word_scalar = call_abi::is_arm32()
                    && *access_width > 0
                    && *access_width <= 4
                    && held
                        .get(&offset)
                        .is_some_and(|stored| *stored > 0 && *stored >= *access_width)
                    && (matches!(&whole.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
                        || matches!(&whole.ty, TypeConstraint::Enum { .. })
                        || matches!(&whole.ty, TypeConstraint::ManagedValue { ty, .. }
                            if ty.full_name() == "System.Boolean"));
                !(*access_width > 0
                    && Self::value_bytes(&whole.ty) > 0
                    && *access_width > Self::value_bytes(&whole.ty)
                    && !arm32_stack_word_scalar)
                    && !(*access_width > 0
                        && held
                            .get(&offset)
                            .is_some_and(|stored| *stored > 0 && *access_width > *stored))
            }
        {
            // 非 HFA 按值栈传结构体在 +0 处的窄子字段读：解析为偏移 0 处的子字段。
            if let TypeConstraint::ManagedValue {
                ty: struct_type, ..
            } = &whole.ty
                && *access_width > 0
                && held
                    .get(&offset)
                    .is_some_and(|struct_bytes| *struct_bytes > *access_width)
                && let Some(first_field) =
                    fields.and_then(|f| f.find_instance_field(struct_type, 0, None))
                && (Self::value_bytes(&first_field.ty) <= 0
                    || Self::value_bytes(&first_field.ty) == *access_width)
            {
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: first_field.key.clone(),
                        receiver: Some(whole.clone()),
                        is_static: false,
                    },
                    ty: first_field.ty.clone(),
                    evidence: expression.evidence.clone(),
                }));
            }
            return Some(whole.clone());
        }

        // 栈上两寄存器值类型的后 8 字节：是它的第 1 个寄存器字。
        if *access_width == LANE_BYTES
            && let Some(pair) = high_words.get(&offset)
        {
            return Some(RegisterLanes::load_lane(pair, 1, &expression.evidence));
        }

        // 非 HFA 按值栈传结构体的非零偏移子字段读。
        if let Some(fields) = fields
            && *access_width > 0
        {
            for tail in split_tails {
                let TypeConstraint::ManagedValue { ty: owner_key, .. } = &tail.parameter.ty else {
                    continue;
                };
                if offset >= tail.start
                    && offset + i64::from(*access_width) <= tail.start + tail.tail_size
                    && let Some(tail_field) = fields.find_instance_field(
                        owner_key,
                        tail.head_bytes + (offset - tail.start),
                        None,
                    )
                    && (Self::value_bytes(&tail_field.ty) <= 0
                        || Self::value_bytes(&tail_field.ty) == *access_width)
                {
                    return Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: tail_field.key.clone(),
                            receiver: Some(tail.parameter.clone()),
                            is_static: false,
                        },
                        ty: tail_field.ty.clone(),
                        evidence: expression.evidence.clone(),
                    }));
                }
            }

            for (slot_offset, slot_param) in slots.iter() {
                let TypeConstraint::ManagedValue { ty: owner_key, .. } = &slot_param.ty else {
                    continue;
                };
                let Some(slot_size) = held.get(slot_offset).copied() else {
                    continue;
                };
                if slot_size > *access_width
                    && offset > *slot_offset
                    && offset + i64::from(*access_width) <= *slot_offset + i64::from(slot_size)
                    && let Some(sub_field) =
                        fields.find_instance_field(owner_key, offset - *slot_offset, None)
                    && (Self::value_bytes(&sub_field.ty) <= 0
                        || Self::value_bytes(&sub_field.ty) == *access_width)
                {
                    return Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: sub_field.key.clone(),
                            receiver: Some(slot_param.clone()),
                            is_static: false,
                        },
                        ty: sub_field.ty.clone(),
                        evidence: expression.evidence.clone(),
                    }));
                }
            }
        }

        None
    }

    fn fold_packed_field_word_loads(
        method: &SemanticMethod,
        slots: &Slots,
        held: &Held,
        fields: Option<&dyn IInstanceFieldLookup>,
        folded: &mut i32,
    ) -> SemanticMethod {
        if !call_abi::is_arm32() {
            return method.clone();
        }
        let Some(fields) = fields else {
            return method.clone();
        };
        let mut current = method.clone();
        loop {
            let definitions = SemanticDefinitions::collect(&current);
            let mut assign_counts: std::collections::HashMap<i32, i32> =
                std::collections::HashMap::new();
            for block in current.blocks.iter() {
                for statement in block.statements.iter() {
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        *assign_counts.entry(*id).or_default() += 1;
                    }
                }
            }
            let mut candidate: Option<(i32, PackedFieldWord)> = None;
            'blocks: for block in current.blocks.iter() {
                for statement in block.statements.iter() {
                    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                        continue;
                    };
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        continue;
                    };
                    if assign_counts.get(id).copied().unwrap_or(0) != 1 {
                        continue;
                    }
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } = &value.kind
                    else {
                        continue;
                    };
                    if !Self::is_incoming_load(name) || arguments.is_empty() {
                        continue;
                    }
                    let width = *access_width;
                    if width <= 0 || width > 8 {
                        continue;
                    }
                    let Some(offset) = Self::try_load_entry_offset(value, &definitions) else {
                        continue;
                    };
                    for (slot_offset, slot_param) in slots.iter() {
                        let TypeConstraint::ManagedValue { ty: owner, .. } = &slot_param.ty
                        else {
                            continue;
                        };
                        let Some(slot_size) = held.get(slot_offset).copied() else {
                            continue;
                        };
                        if offset <= *slot_offset
                            || offset + i64::from(width) > *slot_offset + i64::from(slot_size)
                        {
                            continue;
                        }
                        let base_offset = offset - *slot_offset;
                        let Some(field) =
                            fields.find_instance_field(owner, base_offset, None)
                        else {
                            continue;
                        };
                        let field_bytes = Self::value_bytes(&field.ty);
                        if field_bytes <= 0 || field_bytes >= width {
                            continue;
                        }
                        candidate = Some((
                            *id,
                            PackedFieldWord {
                                receiver: slot_param.clone(),
                                owner: owner.clone(),
                                base_offset,
                                word_bytes: width,
                            },
                        ));
                        break 'blocks;
                    }
                }
            }
            let Some((id, info)) = candidate else {
                break;
            };
            let handled = std::cell::Cell::new(0i32);
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            let mut changed = false;
            for block in current.blocks.iter() {
                let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
                let mut block_changed = false;
                for statement in block.statements.iter() {
                    let mapped = SemanticExpressionRewrite::statement_reads(
                        statement,
                        &|expression: Arc<SemanticExpression>| {
                            if let Some(field) = Self::try_extract_packed_word_field(
                                &expression,
                                id,
                                &info,
                                fields,
                            ) {
                                handled.set(handled.get() + 1);
                                field
                            } else {
                                expression
                            }
                        },
                        false,
                    );
                    if mapped != *statement {
                        block_changed = true;
                    }
                    statements.push(mapped);
                }
                if block_changed {
                    rewritten.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            Arc::from(statements),
                            block.exception_successors.clone(),
                        ),
                    );
                } else {
                    rewritten.insert(block.id, block.clone());
                }
            }
            if handled.get() == 0 {
                break;
            }
            let mut next = SemanticReachability::keep_reachable(&current, &rewritten);
            let mut still_used = false;
            'scan: for block in next.blocks.iter() {
                for statement in block.statements.iter() {
                    let roots: Vec<Arc<SemanticExpression>> =
                        if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
                            vec![value.clone()]
                        } else {
                            SemanticExpressionWalk::roots(statement)
                        };
                    for root in roots {
                        for node in SemanticExpressionWalk::all(Some(&root)) {
                            if let SemanticExpressionKind::Local { id: used, .. } = &node.kind
                                && *used == id
                            {
                                still_used = true;
                                break 'scan;
                            }
                        }
                    }
                }
            }
            if still_used {
                break;
            }
            let mut removed_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
            let mut removed_any = false;
            for block in next.blocks.iter() {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .filter(|statement| {
                        let keep = !matches!(
                            &statement.kind,
                            SemanticStatementKind::Assign { target, .. }
                                if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == id)
                        );
                        if !keep {
                            removed_any = true;
                        }
                        keep
                    })
                    .cloned()
                    .collect();
                removed_blocks.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
            if !removed_any {
                break;
            }
            next = SemanticReachability::keep_reachable(&next, &removed_blocks);
            current = next;
            *folded += 1;
        }
        current
    }

    fn try_extract_packed_word_field(
        expression: &Arc<SemanticExpression>,
        id: i32,
        info: &PackedFieldWord,
        fields: &dyn IInstanceFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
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
        let (shift, mask) = if let Some(mask) = SemanticConstants::try_int64(right) {
            (left, mask)
        } else if let Some(mask) = SemanticConstants::try_int64(left) {
            (right, mask)
        } else {
            return None;
        };
        if mask <= 0 {
            return None;
        }
        let SemanticExpressionKind::Binary {
            operator: shift_op,
            left: shift_left,
            right: shift_right,
        } = &shift.kind
        else {
            return None;
        };
        if !matches!(shift_op.as_ref(), ">>u" | ">>") {
            return None;
        }
        let bits = SemanticConstants::try_int64(shift_right)?;
        if bits <= 0 || bits % 8 != 0 {
            return None;
        }
        let shifted_id = Self::peel_packed_local(shift_left)?;
        if shifted_id != id {
            return None;
        }
        let byte_offset = bits / 8;
        if byte_offset >= i64::from(info.word_bytes) {
            return None;
        }
        let field_offset = info.base_offset + byte_offset;
        let field = fields.find_instance_field(&info.owner, field_offset, None)?;
        let field_bytes = Self::value_bytes(&field.ty);
        if field_bytes <= 0 || byte_offset + i64::from(field_bytes) > i64::from(info.word_bytes) {
            return None;
        }
        let full_mask: u64 = if field_bytes >= 8 {
            u64::MAX
        } else {
            (1u64 << (field_bytes as u32 * 8)) - 1
        };
        let mask = mask as u64;
        if mask != full_mask && !(field_bytes == 1 && mask == 1) {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(info.receiver.clone()),
                is_static: false,
            },
            ty: field.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn peel_packed_local(expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast"
                        | "int_convert"
                        | "uint_convert"
                        | "truncate"
                        | "zero_extend"
                        | "sign_extend"
                ) =>
            {
                Self::peel_packed_local(operand)
            }
            _ => None,
        }
    }

    /// 成对读的一路：`ldp s1, s14, [entry, #off]` 降成 `p = load.compound(entry, off)`
    /// 再取 `compound_part(p, k)`，第 k 路在入口偏移 `off + k × 路宽` 上。
    fn try_rewrite_pair_lane(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        slots: &Slots,
        held: &Held,
        lanes: &[StackHfa],
        high_words: &Slots,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
            return None;
        }
        let k = SemanticConstants::try_int64(&arguments[1])?;
        if !(0..=3).contains(&k) {
            return None;
        }
        let token = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: pair_name,
            access_width: pair_width,
            ..
        } = &token.kind
        else {
            return None;
        };
        if pair_name.as_ref() != "load.compound" {
            return None;
        }
        let offset = Self::try_load_entry_offset(&token, assignments)?;

        for hfa in lanes {
            if hfa.lane_at(offset).is_some()
                && (*pair_width == 0 || *pair_width % hfa.width == 0)
                && let Some(lane) = hfa.lane_at(offset + k * i64::from(hfa.width))
            {
                return Some(Self::lane(hfa, lane, &expression.evidence));
            }
        }

        // 成对读跨过两个形参：第 k 路按路宽落在哪个形参上就是哪个。
        let lane_bytes = if *access_width > 0 {
            *access_width
        } else if *pair_width > 0 {
            pair_width / 2
        } else {
            0
        };
        if matches!(lane_bytes, 4 | 8) {
            let at = offset + k * i64::from(lane_bytes);
            for hfa in lanes {
                if hfa.width == lane_bytes
                    && let Some(covering) = hfa.lane_at(at)
                {
                    return Some(Self::lane(hfa, covering, &expression.evidence));
                }
            }
            if let Some(scalar) = slots.get(&at) {
                let scalar_bytes = match &scalar.ty {
                    TypeConstraint::Float { width, .. } => *width / 8,
                    TypeConstraint::Integer { width, .. } if matches!(width, 32 | 64) => *width / 8,
                    _ => 0,
                };
                if scalar_bytes == lane_bytes {
                    return Some(scalar.clone());
                }
            }
        }

        // 两个指针宽的栈传形参一次读进来：第 k 路是入口偏移 off + 8k 上的形参。
        if matches!(access_width, 0 | 8)
            && matches!(pair_width, 0 | 16)
            && let Some(neighbour) = slots.get(&(offset + k * 8))
            && (matches!(
                neighbour.ty,
                TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. }
                    | TypeConstraint::ManagedByRef { .. }
                    | TypeConstraint::Integer { width: 64, .. }
            ) || held.get(&(offset + k * 8)) == Some(&LANE_BYTES))
        {
            return Some(neighbour.clone());
        }

        // 成对读的另一路正好是栈上两寄存器值类型的高 8 字节。
        if matches!(access_width, 0 | 8)
            && matches!(pair_width, 0 | 16)
            && let Some(high_pair) = high_words.get(&(offset + k * 8))
        {
            return Some(RegisterLanes::load_lane(high_pair, 1, &expression.evidence));
        }

        None
    }

    /// 方法体里用的形参节点：签名上的 `out T x` / `ref T x` 在体内就是被引用的
    /// 那个变量（判不出是不是值类型时照旧当值）。
    fn body_parameter(
        parameter: &Arc<SemanticExpression>,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Arc<SemanticExpression> {
        if let Some(fields) = fields
            && let TypeConstraint::ManagedByRef {
                ty: Some(key),
                evidence,
                ..
            } = &parameter.ty
        {
            let new_ty = if ManagedArrayType::is_array_key(key)
                || fields.is_value_type(key, Some(context)) == Some(false)
            {
                TypeConstraint::ManagedReference {
                    ty: Some(key.clone()),
                    evidence: evidence.clone(),
                }
            } else {
                TypeConstraint::ManagedValue {
                    ty: key.clone(),
                    evidence: evidence.clone(),
                }
            };
            return Arc::new(SemanticExpression {
                kind: parameter.kind.clone(),
                ty: new_ty,
                evidence: parameter.evidence.clone(),
            });
        }
        parameter.clone()
    }

    /// 标量形参的值宽：引用、指针、按引用都是 8 字节，整数 / 浮点按位宽；值类型说不清（0）。
    fn value_bytes(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => {
                if khymics_frontend::disasm::call_abi::is_arm32() {
                    4
                } else {
                    8
                }
            }
            TypeConstraint::Integer { width, .. } => (*width / 8).max(1),
            TypeConstraint::Float { width, .. } => *width / 8,
            _ => 0,
        }
    }

    fn lane(
        hfa: &StackHfa,
        lane: i32,
        evidence: &khymics_core::evidence::EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.compound_part"),
                arguments: Arc::from(vec![
                    (*hfa.parameter).clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(i64::from(lane)),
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
            ty: TypeConstraint::Float {
                width: hfa.width * 8,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        })
    }

    fn try_load_entry_offset(
        load: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i64> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return None;
        };
        let mut displacement: i64 = 0;
        if arguments.len() >= 2 {
            displacement = SemanticConstants::try_int64(&arguments[1])?;
        }
        let mut offset = Self::try_entry_pointer_offset(&arguments[0], assignments)?;
        offset += displacement;
        Some(offset)
    }

    fn try_entry_pointer_offset(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i64> {
        if let Some(offset) =
            FramePointerAddressFolding::try_offset_from_lost_frame(expression, Some(assignments))
        {
            return Some(offset);
        }

        let mut current: Arc<SemanticExpression> = Arc::new(expression.clone());
        for _depth in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = assignments.get(id)
            {
                current = definition.clone();
                continue;
            }
            break;
        }

        if Self::is_entry_stack_pointer(&current) {
            Some(0)
        } else {
            None
        }
    }

    fn drop_unused_lost_frame_opens(method: &SemanticMethod) -> SemanticMethod {
        let mut uses: HashSet<i32> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            for expression in Self::uses(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    uses.insert(*id);
                }
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut kept: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && !uses.contains(id)
                    && FramePointerAddressFolding::is_lost_stack_allocation(value)
                {
                    changed = true;
                    continue;
                }
                kept.push(stmt.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(kept),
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

    fn uses(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
        {
            SemanticExpressionWalk::all(Some(value))
        } else {
            SemanticExpressionWalk::all_statement(statement)
        }
    }

    fn is_incoming_load(name: &str) -> bool {
        matches!(name, "load.unknown" | "load.compound")
    }

    fn is_entry_stack_pointer(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Unknown { reason, .. } = &expression.kind else {
            return false;
        };
        if !reason.starts_with(LIVE_IN_PREFIX) {
            return false;
        }
        let variable = &reason[LIVE_IN_PREFIX.len()..];
        variable.starts_with("sp#")
            || variable.starts_with("wsp#")
            || variable == "sp"
            || variable == "wsp"
    }
}
