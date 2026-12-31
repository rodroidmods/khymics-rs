//! Port of `Khymics.Decompiler/Semantics/ConstantPoolFolding.cs`.
//!
//! 把 rodata 上的字面量读折回 C# 常量。
//!
//! il2cpp 不会把 `0.15f` / `1000.0` 嵌进指令，而是 `adrp + ldr s/d`。语义层看到
//! `load.unknown(页基址, 位移)`。地址能算、镜像能读、位型像「好看的」浮点时才折——
//! 先试 4 字节 float，再试 8 字节 double。指针和整数常量不碰。
//! 赋给 HFA 字段时按 ABI 元素数一次读整颗聚合：`new Color(0,0,0,1)` 不能先被
//! 首 lane 收成标量。
//!
//! NOTE(port): 静态存储那一路（C# `fields is IStaticFieldLookup` 的开窗）在本趟
//! 已落地的签名里够不到——`fields` 只剩 `&dyn IInstanceFieldLookup`，Rust trait
//! 对象无法向下转型、该面也没有静态字段访问器，故 `TryRodataImageStore` 的静态
//! 分支不可达，留待接线暴露静态面时补齐。其余各函数按 C# 顺序原样移植。
//! `FieldPayload` 的 `IValueTypePartLookup` 转型同理，改按
//! `value_type_instance_fields` 的单字段布局判定（语义同：布局下标 0 有字段、下标 1 无）。

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use indexmap::IndexMap;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::array_addressing::ArrayAddressing;
use super::frame_address_slot_folding::FrameAddressSlotFolding;
use super::hfa_value_packing::HfaValuePacking;
use super::proposal_verifier::ProposalVerifier;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    AbiLayoutClassifier, IConstantMemoryReader, IInstanceFieldLookup, InstanceFieldBinding,
};
use super::semantic_value_stability::SemanticValueStability;
use super::unknown_store_folding::UnknownStoreFolding;
use super::value_image_decoding::ValueImageDecoding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

/// <summary>
/// 降层按用法先定下的常量池字面量（只读段上的字节被标量浮点指令当操作数）记在常量证据上的规则号：
/// 它们不经过这一趟，可方法照样读过常量池（见 `Apply` 的 accountLoweredLiterals）。
/// </summary>
pub const LOWERED_LITERAL_RULE: &str = "rodata.scalar-float-operand";

/// 源码字面量的有效数字上限：随机位型的 double 要 15–17 位、float 要 8–9 位才能往返。
const LITERAL_DIGITS: usize = 6;

pub struct ConstantPoolFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把 rodata 上的字面量读折回 C# 常量。
pub struct ConstantPoolFolding;

impl ConstantPoolFolding {
    /// <param name="account_lowered_literals">
    /// 这一趟的改写只在方法读过常量池时保留（见方法末尾的说明）。为真时，降层已经定下的字面量（`LOWERED_LITERAL_RULE`）也算读过：
    /// 降层之后的第一次调用传真，与「这些字面量由这一趟来折」时同一个判定；后面几次调用不传，那时它们本来就早折完了。
    /// </param>
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        method: SemanticMethod,
        memory: Option<&dyn IConstantMemoryReader>,
        abi: Option<&dyn AbiLayoutClassifier>,
        fields: Option<&dyn IInstanceFieldLookup>,
        account_lowered_literals: bool,
    ) -> SemanticMethod {
        apply_inner(method, memory, abi, fields, account_lowered_literals).method
    }

    /// C# `TryNiceFloat(uint)`：只收「源码里会写成小数或短整数」的浮点。
    pub fn try_nice_float(bits: u32) -> Option<f32> {
        try_nice_float(bits)
    }

    pub fn try_nice_float_bytes(bytes: &[u8]) -> Option<f32> {
        try_nice_float_bytes(bytes)
    }

    /// C# `TryTypedFloat(uint)`。
    pub fn try_typed_float(bits: u32) -> Option<f32> {
        try_typed_float(bits)
    }

    pub fn try_typed_float_bytes(bytes: &[u8]) -> Option<f32> {
        try_typed_float_bytes(bytes)
    }

    /// C# `TryNiceDouble(ulong)`。
    pub fn try_nice_double(bits: u64) -> Option<f64> {
        try_nice_double(bits)
    }

    pub fn try_nice_double_bytes(bytes: &[u8]) -> Option<f64> {
        try_nice_double_bytes(bytes)
    }

    /// C# `TryRecoverFloat32(object)`：只认高 32 位为 0、低 32 位又是「好看的」float32 的 ABI 形状。
    pub fn try_recover_float32(value: &ConstValue) -> Option<f32> {
        try_recover_float32(value)
    }

    /// C# `TryIntegerBitsForEmit(object)`。
    pub fn try_integer_bits_for_emit(value: &ConstValue) -> Option<u32> {
        try_integer_bits(value)
    }

    /// C# `IsDegreeRadian(float/double/object)`。
    pub fn is_degree_radian_value(value: &ConstValue) -> bool {
        is_degree_radian_value(value)
    }

    /// C# `IsRadianDegree(float/double/object)`。
    pub fn is_radian_degree_value(value: &ConstValue) -> bool {
        is_radian_degree_value(value)
    }
}

pub fn apply_result(
    method: SemanticMethod,
    memory: Option<&dyn IConstantMemoryReader>,
    account_lowered_literals: bool,
) -> ConstantPoolFoldingResult {
    apply_inner(method, memory, None, None, account_lowered_literals)
}

fn ignore_lowered_literals() -> bool {
    // C# `s_ignoreLoweredLiterals`：IL2CPP_NO_LOWERED_LITERAL_ACCOUNT=1 时降层字面量不算「方法读过常量池」（对照用）。
    static IGNORE: OnceLock<bool> = OnceLock::new();
    *IGNORE.get_or_init(|| crate::cached_env!("IL2CPP_NO_LOWERED_LITERAL_ACCOUNT") == Some("1"))
}

fn apply_inner(
    method: SemanticMethod,
    memory: Option<&dyn IConstantMemoryReader>,
    abi: Option<&dyn AbiLayoutClassifier>,
    fields: Option<&dyn IInstanceFieldLookup>,
    account_lowered_literals: bool,
) -> ConstantPoolFoldingResult {
    let method = forward_read_only_spills(method, memory);
    let (method, use_typed) = type_read_only_phis(method, memory, fields);
    let address_definitions = SemanticDefinitions::collect(&method);
    let method = constant_address_loads(method, memory, &address_definitions);
    let definitions = SemanticDefinitions::collect(&method);
    let stability = SemanticValueStability::new(&method);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded: i32 = 0;
    let fold_context = FoldContext {
        definitions: definitions.clone(),
        loop_boundaries: LoopBoundaries::for_method(&method),
        wide_lane_locals: collect_wide_lane_locals(&method),
        wide_value_locals: collect_wide_value_locals(&method, fields),
        use_typed_locals: use_typed,
    };
    fold_blocks(
        &method,
        memory,
        abi,
        fields,
        &definitions,
        &stability,
        &fold_context,
        &mut rewritten,
        &mut folded,
    );

    // 改写里不只有常量：顺着单赋值定义把拷贝的右侧展开也在这一趟（见 FoldAssigned，后面的守卫折叠、分量配对都建立在它上面）。
    // 这份改写历来只在方法读过常量池时保留，后面各趟是在这个前提下调出来的：对没有常量的方法也一律保留（按理应当如此）会让
    // 它们的输出大面积改变，所以门留着，要拆得连同下游一起改。门的含义是「方法读过常量池」，不是「常量恰好由这一趟折出来」。
    let reads_pool = folded > 0
        || account_lowered_literals && !ignore_lowered_literals() && has_lowered_literal(&method);
    if rewritten.is_empty() || !reads_pool {
        ConstantPoolFoldingResult { method, folded: 0 }
    } else {
        ConstantPoolFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }
}

/// <summary>IL2CPP_NO_LOWERED_LITERAL_ACCOUNT=1：降层定下的字面量不算「方法读过常量池」（对照用）。</summary>
fn has_lowered_literal(method: &SemanticMethod) -> bool {
    method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .flat_map(SemanticExpressionWalk::all_statement)
        .any(|expression| {
            matches!(&expression.kind, SemanticExpressionKind::Constant { .. })
                && expression
                    .evidence
                    .items()
                    .iter()
                    .any(|item| item.rule_id.as_ref() == LOWERED_LITERAL_RULE)
        })
}

// ---------------------------------------------------------------------------
// 构造与重建小工具（C# 里是 record `with` / 位置构造，Rust 里克隆后改字段）。

fn wrap(expression: &SemanticExpression) -> Arc<SemanticExpression> {
    Arc::new(expression.clone())
}

fn wrap_all(arguments: &[SemanticExpression]) -> Vec<Arc<SemanticExpression>> {
    arguments.iter().map(wrap).collect()
}

fn args_of(arguments: &[Arc<SemanticExpression>]) -> Arc<[SemanticExpression]> {
    Arc::from(
        arguments
            .iter()
            .map(|argument| (**argument).clone())
            .collect::<Vec<_>>(),
    )
}

fn const_expr(
    value: ConstValue,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::constant(value, ty, evidence))
}

fn float_ty(width: i32, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Float {
        width,
        evidence: evidence.clone(),
    }
}

fn int_ty(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn intrinsic_expr(
    name: &str,
    arguments: &[Arc<SemanticExpression>],
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from(name),
            arguments: args_of(arguments),
            access: None,
            is_slot_address: false,
            access_width: 0,
            structure_return: None,
            calls_resolved_method: false,
            float_registers: Arc::from(Vec::new()),
            argument_registers: Arc::from(Vec::new()),
            usage_method: None,
            usage_field: None,
        },
        ty,
        evidence,
    })
}

fn binary_expr(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence,
    })
}

fn field_expr(
    key: khymics_core::model::FieldKey,
    receiver: Option<Arc<SemanticExpression>>,
    is_static: bool,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        },
        ty,
        evidence: evidence.clone(),
    })
}

fn with_arguments(
    expression: &Arc<SemanticExpression>,
    arguments: &[Arc<SemanticExpression>],
) -> Arc<SemanticExpression> {
    let mut next = (**expression).clone();
    if let SemanticExpressionKind::RuntimeIntrinsic {
        arguments: target, ..
    } = &mut next.kind
    {
        *target = args_of(arguments);
    }
    Arc::new(next)
}

fn with_access_width(
    expression: &Arc<SemanticExpression>,
    access_width: i32,
) -> Arc<SemanticExpression> {
    let mut next = (**expression).clone();
    if let SemanticExpressionKind::RuntimeIntrinsic {
        access_width: target,
        ..
    } = &mut next.kind
    {
        *target = access_width;
    }
    Arc::new(next)
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn is_local(expression: &SemanticExpression) -> bool {
    matches!(expression.kind, SemanticExpressionKind::Local { .. })
}

fn read_mem(memory: &dyn IConstantMemoryReader, address: u64, size: i32) -> Option<Vec<u8>> {
    if size < 0 {
        return None;
    }
    memory
        .try_read(address, size)
        .filter(|bytes| bytes.len() >= size as usize)
}

fn deref_peel(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Arc<SemanticExpression> {
    peel_conversions(&SemanticDefinitions::deref(expression, definitions))
}

fn deref_if_local(
    expression: &Arc<SemanticExpression>,
    definitions: Option<&Definitions>,
) -> Arc<SemanticExpression> {
    match definitions {
        Some(definitions) => SemanticDefinitions::deref(expression, definitions),
        None => expression.clone(),
    }
}

/// <summary>
/// 只读段上的读，地址的页在一颗局部里（循环外 `adrp x29, page` 一次、几条路各装一次同一页）：
/// 定义表里它就是那颗常量，按它读。只换落在只读段上的那几处读。
/// </summary>
fn constant_address_loads(
    method: SemanticMethod,
    memory: Option<&dyn IConstantMemoryReader>,
    definitions: &Definitions,
) -> SemanticMethod {
    let Some(memory) = memory else {
        return method;
    };

    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for statement in block.statements.iter() {
            let next = SemanticExpressionRewrite::statement(
                statement,
                &|expression: Arc<SemanticExpression>| {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } = &expression.kind
                    else {
                        return expression;
                    };
                    if !is_rodata_load(name, true)
                        || arguments.is_empty()
                        || !arguments.iter().any(is_local)
                    {
                        return expression;
                    }
                    let resolved: Vec<Arc<SemanticExpression>> = arguments
                        .iter()
                        .map(|argument| {
                            let argument = wrap(argument);
                            if is_local(&argument) {
                                SemanticDefinitions::deref(&argument, definitions)
                            } else {
                                argument
                            }
                        })
                        .collect();
                    let resolved_values: Vec<SemanticExpression> =
                        resolved.iter().map(|item| (**item).clone()).collect();
                    if !resolved_values.iter().all(|argument| {
                        matches!(argument.kind, SemanticExpressionKind::Constant { .. })
                    }) {
                        return expression;
                    }
                    match try_address(&resolved_values) {
                        Some(address)
                            if memory.is_read_only(
                                address,
                                if *access_width > 0 { *access_width } else { 4 },
                            ) =>
                        {
                            with_arguments(&expression, &resolved)
                        }
                        _ => expression,
                    }
                },
                true,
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
                    Arc::from(statements),
                    block.exception_successors.clone(),
                ),
            );
        }
    }

    if rewritten.is_empty() {
        method
    } else {
        super::access_path_folding::AccessPathFolding::with_blocks(&method, {
            let mut out: Vec<SemanticBlock> = Vec::new();
            for block in &method.blocks {
                out.push(
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone()),
                );
            }
            out
        })
    }
}

/// <summary>
/// 寄存器在几条路上各装一颗只读段上的整颗常量、汇合后整颗赋给一个值类型的目标：
/// 每处定义都是这样一次读、每处使用都是整颗赋给同一个值类型 T 时，这颗局部就是 T。
/// </summary>
fn type_read_only_phis(
    method: SemanticMethod,
    memory: Option<&dyn IConstantMemoryReader>,
    fields: Option<&dyn IInstanceFieldLookup>,
) -> (SemanticMethod, HashSet<i32>) {
    let mut typed_locals: HashSet<i32> = HashSet::new();
    let (Some(memory), Some(fields)) = (memory, fields) else {
        return (method, typed_locals);
    };

    let mut candidates: HashSet<i32> = HashSet::new();
    let mut rejected: HashSet<i32> = HashSet::new();
    let mut occurrences: IndexMap<i32, i32> = IndexMap::new();
    let mut accounted: IndexMap<i32, i32> = IndexMap::new();
    // 值类型键；`None` 是 C# 的 `TypeKey?` 空槽（冲突过后记 null），再赋值时按原式覆写回 wanted。
    let mut use_types: IndexMap<i32, Option<TypeKey>> = IndexMap::new();
    for statement in method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
    {
        for local in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                *occurrences.entry(*id).or_insert(0) += 1;
            }
        }

        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };

        if let SemanticExpressionKind::Local { id, .. } = &target.kind
            && matches!(target.ty, TypeConstraint::Unknown { .. })
        {
            *accounted.entry(*id).or_insert(0) += 1;
            let peeled = peel_conversions(value);
            let accepted = matches!(&peeled.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, access_width, .. }
            if is_rodata_load(name, true)
                && !arguments.is_empty()
                && try_address(arguments).is_some_and(|address| {
                    memory.is_read_only(address, if *access_width > 0 { *access_width } else { 16 })
                }));
            if accepted {
                candidates.insert(*id);
            } else {
                rejected.insert(*id);
            }
        }

        let peeled = peel_conversions(value);
        if let SemanticExpressionKind::Local { id: used_id, .. } = &peeled.kind
            && let TypeConstraint::ManagedValue { ty: wanted, .. } = &target.ty
            && !(matches!(&target.kind, SemanticExpressionKind::Local { id: self_id, .. } if self_id == used_id))
        {
            *accounted.entry(*used_id).or_insert(0) += 1;
            let next = match use_types.get(used_id) {
                Some(Some(seen)) if seen != wanted => None,
                _ => Some(wanted.clone()),
            };
            use_types.insert(*used_id, next);
        }
    }

    let mut typed: IndexMap<i32, TypeKey> = IndexMap::new();
    for id in &candidates {
        if !rejected.contains(id)
            && let Some(Some(value_type)) = use_types.get(id)
            && occurrences.get(id).copied().unwrap_or(0) == accounted.get(id).copied().unwrap_or(0)
            && fields.is_value_type(value_type, Some(&method.method.declaring_type)) == Some(true)
        {
            typed.insert(*id, value_type.clone());
            typed_locals.insert(*id);
        }
    }

    if typed.is_empty() {
        return (method, typed_locals);
    }
    let mapped =
        SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(type_key) = typed.get(id)
            {
                let mut next = (*expression).clone();
                next.ty = TypeConstraint::ManagedValue {
                    ty: type_key.clone(),
                    evidence: expression.evidence.clone(),
                };
                Arc::new(next)
            } else {
                expression
            }
        });
    (mapped, typed_locals)
}

/// <summary>
/// `ldr q0, [常量池]; str q0, [sp, #k]` …调用… `ldr q0, [sp, #k]; str q0, [obj, #16]`：
/// 这一格整个方法只写过这一次、读的都是整颗 16 字节时，读回来的就是那次只读段读。
/// </summary>
fn forward_read_only_spills(
    method: SemanticMethod,
    memory: Option<&dyn IConstantMemoryReader>,
) -> SemanticMethod {
    let Some(memory) = memory else {
        return method;
    };

    // 单赋值局部 → 定义式（C# 这里自建表，不走 SemanticDefinitions.Collect 的均匀合并）。
    let single: IndexMap<i32, Arc<SemanticExpression>> = {
        let mut groups: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let Some(id) = local_id(&**target)
            {
                groups.entry(id).or_default().push(value.clone());
            }
        }
        groups
            .into_iter()
            .filter_map(|(id, values)| (values.len() == 1).then(|| (id, values[0].clone())))
            .collect()
    };

    type Spill = Option<(i32, i32, Arc<SemanticExpression>)>;
    let mut spills: IndexMap<i64, Spill> = IndexMap::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind else {
                continue;
            };
            if *access_width != 16 {
                continue;
            }
            let Some((stored, at)) = store_slot(statement, &single) else {
                continue;
            };
            if spills.contains_key(&at) {
                spills.insert(at, None);
            } else {
                let info = read_only_definition(block, index, &stored, memory)
                    .map(|constant| (block.id, index as i32, constant));
                spills.insert(at, info);
            }
        }
    }

    if spills.values().all(Option::is_none) {
        return method;
    }

    // 任何与 [at, at + 16) 字节区间重叠的其它写、窄读、或帧地址逃逸（取址/传参给调用），都会使该溢出格失效。
    fn ranges_overlap(start_a: i64, width_a: i64, start_b: i64, width_b: i64) -> bool {
        start_a < start_b + width_b && start_b < start_a + width_a
    }
    fn invalidate_overlapping(
        spills: &mut IndexMap<i64, Option<(i32, i32, Arc<SemanticExpression>)>>,
        start: i64,
        width: i64,
        skip: Option<(i32, i32)>,
    ) {
        let mut to_remove: Vec<i64> = Vec::new();
        for (slot_at, info) in spills.iter() {
            let Some((block_id, statement_index, _)) = info else {
                continue;
            };
            if let Some((skip_block, skip_index)) = skip
                && *block_id == skip_block
                && *statement_index == skip_index
                && *slot_at == start
                && width == 16
            {
                continue;
            }
            if ranges_overlap(*slot_at, 16, start, width) {
                to_remove.push(*slot_at);
            }
        }
        for key in to_remove {
            spills.shift_remove(&key);
        }
    }

    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind
                && let Some((_, written)) = store_slot(statement, &single)
            {
                let width = if *access_width > 0 { *access_width } else { 16 } as i64;
                invalidate_overlapping(&mut spills, written, width, Some((block.id, index as i32)));
            }

            for node in SemanticExpressionWalk::all_statement(statement) {
                match &node.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        structure_return,
                        ..
                    } if (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
                        && *access_width != 16 =>
                    {
                        if let Some(narrowed) = load_slot(arguments, &single) {
                            let width = if *access_width > 0 { *access_width } else { 8 } as i64;
                            invalidate_overlapping(&mut spills, narrowed, width, None);
                        }
                        let _ = structure_return;
                    }
                    SemanticExpressionKind::AddressOf { target }
                        if FrameAddressSlotFolding::frame_offset(target, &single, 0).is_some() =>
                    {
                        let at = FrameAddressSlotFolding::frame_offset(target, &single, 0).unwrap();
                        invalidate_overlapping(&mut spills, at, 1, None);
                    }
                    SemanticExpressionKind::Call {
                        arguments,
                        structure_return,
                        ..
                    } => {
                        for argument in arguments.iter() {
                            if let Some(escaped) =
                                FrameAddressSlotFolding::frame_offset(argument, &single, 0)
                            {
                                invalidate_overlapping(&mut spills, escaped, 1, None);
                            }
                        }
                        if let Some(sret) = structure_return
                            && let Some(at) =
                                FrameAddressSlotFolding::frame_offset(sret, &single, 0)
                        {
                            invalidate_overlapping(&mut spills, at, 1, None);
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        structure_return,
                        ..
                    } if !matches!(
                        name.as_ref(),
                        "load.unknown" | "load.compound" | "ptr.add" | "ptr.sub"
                    ) =>
                    {
                        for argument in arguments.iter() {
                            if let Some(escaped) =
                                FrameAddressSlotFolding::frame_offset(argument, &single, 0)
                            {
                                invalidate_overlapping(&mut spills, escaped, 1, None);
                            }
                        }
                        if let Some(sret) = structure_return
                            && let Some(at) =
                                FrameAddressSlotFolding::frame_offset(sret, &single, 0)
                        {
                            invalidate_overlapping(&mut spills, at, 1, None);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if spills.values().all(Option::is_none) {
        return method;
    }

    let dominators = SemanticDominators::compute(&method);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        let mut changed = false;
        for (index, statement) in block.statements.iter().enumerate() {
            let next = SemanticExpressionRewrite::statement(
                statement,
                &|expression: Arc<SemanticExpression>| {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } = &expression.kind
                    else {
                        return expression;
                    };
                    if name.as_ref() != "load.compound" || *access_width != 16 {
                        return expression;
                    }
                    let Some(slot) = load_slot(arguments, &single) else {
                        return expression;
                    };
                    let Some(Some((spill_block, spill_index, constant))) = spills.get(&slot) else {
                        return expression;
                    };
                    let visible = if block.id == *spill_block {
                        (index as i32) > *spill_index
                    } else {
                        dominators.dominates(*spill_block, block.id)
                    };
                    if visible {
                        constant.clone()
                    } else {
                        expression
                    }
                },
                true,
            );
            if next != *statement {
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
        method
    } else {
        SemanticReachability::keep_reachable(&method, &rewritten)
    }
}

fn store_slot(
    statement: &SemanticStatement,
    definitions: &Definitions,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
        return None;
    }
    match arguments.len() {
        2 => {
            let at = FrameAddressSlotFolding::frame_offset(&arguments[1], definitions, 0)?;
            Some((wrap(&arguments[0]), at))
        }
        3 => {
            let offset = SemanticConstants::try_int64(&arguments[2])?;
            let at = FrameAddressSlotFolding::frame_offset(&arguments[1], definitions, 0)?;
            Some((wrap(&arguments[0]), at + offset))
        }
        _ => None,
    }
}

fn load_slot(arguments: &[SemanticExpression], definitions: &Definitions) -> Option<i64> {
    match arguments.len() {
        1 => FrameAddressSlotFolding::frame_offset(&arguments[0], definitions, 0),
        2 => {
            let offset = SemanticConstants::try_int64(&arguments[1])?;
            FrameAddressSlotFolding::frame_offset(&arguments[0], definitions, 0)
                .map(|at| at + offset)
        }
        _ => None,
    }
}

fn read_only_definition(
    block: &SemanticBlock,
    index: usize,
    value: &Arc<SemanticExpression>,
    memory: &dyn IConstantMemoryReader,
) -> Option<Arc<SemanticExpression>> {
    let local = local_id(value)?;
    for earlier in (0..index).rev() {
        let SemanticStatementKind::Assign {
            target,
            value: defined,
        } = &block.statements[earlier].kind
        else {
            continue;
        };
        if local_id(target) != Some(local) {
            continue;
        }
        return match &defined.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound"
                && arguments.len() == 2
                && try_address(arguments)
                    .is_some_and(|address| memory.is_read_only(address, 16)) =>
            {
                Some(with_access_width(defined, 16))
            }
            _ => None,
        };
    }
    None
}

struct FoldContext {
    definitions: Definitions,
    loop_boundaries: Option<LoopBoundaries>,
    wide_lane_locals: HashSet<i32>,
    wide_value_locals: HashSet<i32>,
    use_typed_locals: HashSet<i32>,
}

/// <summary>
/// 定成值类型、却被比它体积宽的一路写整颗写进内存的局部。
/// </summary>
fn collect_wide_value_locals(
    method: &SemanticMethod,
    fields: Option<&dyn IInstanceFieldLookup>,
) -> HashSet<i32> {
    let mut locals: HashSet<i32> = HashSet::new();
    let Some(fields) = fields else {
        return locals;
    };
    let context = &method.method.declaring_type;
    for statement in method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
    {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            continue;
        };
        if !matches!(name.as_ref(), "store.compound" | "store.unknown")
            || !matches!(arguments.len(), 2 | 3)
            || (arguments.len() == 3 && SemanticConstants::try_int64(&arguments[2]).is_none())
        {
            continue;
        }
        let SemanticExpressionKind::Local { id: stored_id, .. } = &arguments[0].kind else {
            continue;
        };
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &arguments[0].ty else {
            continue;
        };
        let width = if *access_width > 0 {
            *access_width
        } else if name.as_ref() == "store.compound" {
            16
        } else {
            0
        };
        if width > 0
            && let Some(size) = fields.unboxed_instance_size(value_type, Some(context))
            && width > size
        {
            locals.insert(*stored_id);
        }
    }
    locals
}

/// <summary>
/// 定成 f32、却有用到第一条 lane 之外的用法的局部。
/// </summary>
fn collect_wide_lane_locals(method: &SemanticMethod) -> HashSet<i32> {
    let mut locals: HashSet<i32> = HashSet::new();
    for statement in method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
    {
        if let SemanticStatementKind::StoreIntrinsic {
            arguments,
            access_width,
            ..
        } = &statement.kind
            && *access_width > 4
            && matches!(arguments.len(), 2 | 3)
            && (arguments.len() == 2 || SemanticConstants::try_int64(&arguments[2]).is_some())
            && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if matches!(arguments[0].ty, TypeConstraint::Float { width: 32, .. }))
            && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
        {
            locals.insert(*id);
        }

        for expression in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "load.compound_part"
                && matches!(arguments.as_ref(), [source, lane] if matches!(source.kind, SemanticExpressionKind::Local { .. }) && SemanticConstants::try_int64(lane).is_some_and(|index| index >= 1))
                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
            {
                locals.insert(*id);
            }
        }
    }
    locals
}

/// <summary>
/// 8 字节的只读段读进了定成 f32 的局部，而这个局部被当整颗 d 寄存器用：先不折。
/// </summary>
fn is_wide_register_load(
    target: &SemanticExpression,
    value: &SemanticExpression,
    fold_context: Option<&FoldContext>,
) -> bool {
    matches!(target.ty, TypeConstraint::Float { width: 32, .. })
        && local_id(target).is_some_and(|id| {
            fold_context.is_some_and(|context| context.wide_lane_locals.contains(&id))
        })
        && matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { ref name, access_width: 8, .. } if name.as_ref() == "load.unknown")
}

struct UseSite<'a> {
    stability: &'a SemanticValueStability,
    block: i32,
    index: i32,
}

fn fold_blocks(
    method: &SemanticMethod,
    memory: Option<&dyn IConstantMemoryReader>,
    abi: Option<&dyn AbiLayoutClassifier>,
    fields: Option<&dyn IInstanceFieldLookup>,
    definitions: &Definitions,
    stability: &SemanticValueStability,
    fold_context: &FoldContext,
    rewritten: &mut IndexMap<i32, SemanticBlock>,
    folded: &mut i32,
) {
    let upper_bounds = if memory.is_some() {
        Some(collect_block_upper_bounds(method))
    } else {
        None
    };
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        let mut expansions: IndexMap<usize, Vec<SemanticStatement>> = IndexMap::new();
        let mut changed = false;
        let block_bounds: Option<&Vec<IndexUpperBound>> = upper_bounds
            .as_ref()
            .and_then(|bounds| bounds.get(&block.id))
            .filter(|bounds| !bounds.is_empty());
        for index in 0..statements.len() {
            if let Some(expanded) = try_rodata_image_store(
                &statements[index],
                memory,
                definitions,
                fields,
                method,
                block,
                index,
            ) {
                expansions.insert(index, expanded);
                *folded += 1;
                changed = true;
                continue;
            }

            if let (Some(memory_reader), Some(bounds)) = (memory, block_bounds)
                && let Some(table_folded) = try_fold_bounded_rodata_table_statement(
                    &statements[index],
                    bounds,
                    memory_reader,
                    definitions,
                    folded,
                )
            {
                statements[index] = table_folded;
                changed = true;
                continue;
            }

            let next = rewrite_statement(
                &statements[index],
                memory,
                abi,
                definitions,
                Some(UseSite {
                    stability,
                    block: block.id,
                    index: index as i32,
                }),
                &method.return_type,
                &method.method.declaring_type,
                fields,
                Some(fold_context),
                folded,
            );
            if next == statements[index] {
                continue;
            }
            statements[index] = next;
            changed = true;
        }

        if changed {
            let final_statements: Vec<SemanticStatement> = if expansions.is_empty() {
                statements
            } else {
                let mut out = Vec::new();
                for (index, statement) in statements.into_iter().enumerate() {
                    match expansions.get(&index) {
                        Some(replaced) => out.extend(replaced.iter().cloned()),
                        None => out.push(statement),
                    }
                }
                out
            };
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(final_statements),
                    block.exception_successors.clone(),
                ),
            );
        }
    }
}

struct IndexUpperBound {
    index: Arc<SemanticExpression>,
    max_value: i32,
}

/// <summary>
/// 收集由无符号范围检查守卫的单前驱基本块索引上界。
/// </summary>
fn collect_block_upper_bounds(method: &SemanticMethod) -> IndexMap<i32, Vec<IndexUpperBound>> {
    let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
    for block in &method.blocks {
        for succ in SemanticReachability::statement_successors(block) {
            predecessors.entry(succ).or_default().push(block.id);
        }
    }

    let mut direct: IndexMap<i32, Vec<IndexUpperBound>> = IndexMap::new();
    for block in &method.blocks {
        let Some(SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        }) = block.statements.last().map(|statement| &statement.kind)
        else {
            continue;
        };
        if let Some(bound) = extract_unsigned_upper_bound(condition, true)
            && predecessors
                .get(true_block)
                .is_some_and(|preds| preds.len() == 1)
        {
            direct.entry(*true_block).or_default().push(bound);
        }
        if let Some(bound) = extract_unsigned_upper_bound(condition, false)
            && predecessors
                .get(false_block)
                .is_some_and(|preds| preds.len() == 1)
        {
            direct.entry(*false_block).or_default().push(bound);
        }
    }
    direct
}

fn extract_unsigned_upper_bound(
    condition: &Arc<SemanticExpression>,
    on_true_edge: bool,
) -> Option<IndexUpperBound> {
    fn extract(condition: &Arc<SemanticExpression>, on_true_edge: bool) -> Option<IndexUpperBound> {
        if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind
            && operator.as_ref() == "!"
        {
            return extract(operand, !on_true_edge);
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        let effective_op: &str = if on_true_edge {
            operator.as_ref()
        } else {
            match operator.as_ref() {
                ">" => "<=",
                ">u" => "<=u",
                ">=" => "<",
                ">=u" => "<u",
                "<" => ">=",
                "<u" => ">=u",
                "<=" => ">",
                "<=u" => ">u",
                _ => return None,
            }
        };
        let (idx, limit, inclusive, unsigned_op): (Arc<SemanticExpression>, i64, bool, bool) =
            if let Some(limit) = SemanticConstants::try_int64(right) {
                let unsigned_op = matches!(effective_op, "<u" | "<=u")
                    || is_unsigned_expression(left)
                    || is_unsigned_expression(right);
                let inclusive = match effective_op {
                    "<" | "<u" => false,
                    "<=" | "<=u" => true,
                    _ => return None,
                };
                (left.clone(), limit, inclusive, unsigned_op)
            } else if let Some(limit) = SemanticConstants::try_int64(left) {
                let unsigned_op = matches!(effective_op, ">u" | ">=u")
                    || is_unsigned_expression(right)
                    || is_unsigned_expression(left);
                let inclusive = match effective_op {
                    ">" | ">u" => false,
                    ">=" | ">=u" => true,
                    _ => return None,
                };
                (right.clone(), limit, inclusive, unsigned_op)
            } else {
                return None;
            };
        if !unsigned_op {
            return None;
        }
        let max_val = if inclusive { limit } else { limit - 1 };
        (1..=15).contains(&max_val).then(|| IndexUpperBound {
            index: peel_conversions(&idx),
            max_value: max_val as i32,
        })
    }
    extract(condition, on_true_edge)
}

fn is_unsigned_expression(expression: &SemanticExpression) -> bool {
    matches!(
        expression.ty,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        }
    )
}

fn try_fold_bounded_rodata_table_statement(
    statement: &SemanticStatement,
    bounds: &[IndexUpperBound],
    memory: &dyn IConstantMemoryReader,
    definitions: &Definitions,
    folded: &mut i32,
) -> Option<SemanticStatement> {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    let peeled = peel_conversions(value);
    let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &peeled.kind else {
        return None;
    };
    if !is_rodata_load(name, false) {
        return None;
    }
    let table_expr =
        try_fold_bounded_rodata_load(&peeled, Some(target), bounds, memory, definitions)?;
    *folded += 1;
    Some(SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: target.clone(),
            value: table_expr,
        },
        evidence: statement.evidence.clone(),
    })
}

fn try_fold_bounded_rodata_load(
    load: &Arc<SemanticExpression>,
    target: Option<&Arc<SemanticExpression>>,
    bounds: &[IndexUpperBound],
    memory: &dyn IConstantMemoryReader,
    definitions: &Definitions,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name: _, arguments, ..
    } = &load.kind
    else {
        return None;
    };
    let (base_address, index_expr, stride) = try_base_and_scaled_index(arguments, definitions)?;

    let resolved_index = {
        let peeled = peel_conversions(&index_expr);
        SemanticDefinitions::deref(&peeled, definitions)
    };
    let mut matched: Option<&IndexUpperBound> = None;
    for bound in bounds {
        let resolved_bound = SemanticDefinitions::deref(&bound.index, definitions);
        if same_index_expression(&resolved_index, &resolved_bound) {
            matched = Some(bound);
            break;
        }
    }
    let max_val = matched?.max_value;
    let count = (max_val + 1) as usize;
    let total_bytes = count as i32 * stride;
    if !memory.is_read_only(base_address, total_bytes) {
        return None;
    }
    let bytes = read_mem(memory, base_address, total_bytes)?;
    // 8 字节格里有重定位项的是指针表（文件里一片 0）：认不出各格指向什么就不要当成整数表折成一串 0，
    // 留给后面的 usage 表折叠按重定位解成字面量 / typeof / 方法组。
    if stride == 8
        && (0..count).any(|slot| {
            memory
                .try_read_pointer(base_address + (slot * 8) as u64)
                .is_some_and(|pointer| {
                    pointer
                        != u64::from_le_bytes(
                            bytes[slot * 8..slot * 8 + 8].try_into().unwrap_or([0; 8]),
                        )
                })
        })
    {
        return None;
    }

    let target_is_fp_reg = target.is_some_and(|target| {
        matches!(&target.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. }
        if {
            let mut chars = name.chars();
            matches!(chars.next(), Some('v' | 's' | 'd'))
                && matches!(chars.next(), Some(c) if c.is_ascii_digit())
        })
    });
    let prefer_float = is_float_typed(load)
        || target.is_some_and(|target| matches!(target.ty, TypeConstraint::Float { .. }))
        || target_is_fp_reg;

    let mut entries: Vec<Arc<SemanticExpression>> = Vec::new();
    let elem_type: TypeConstraint;
    if stride == 4
        && prefer_float
        && try_decode_all_float32(&bytes, count, &load.evidence, &mut entries)
    {
        elem_type = float_ty(32, &load.evidence);
    } else if stride == 8
        && prefer_float
        && try_decode_all_float64(&bytes, count, &load.evidence, &mut entries)
    {
        elem_type = float_ty(64, &load.evidence);
    } else if matches!(stride, 1 | 2 | 4 | 8) {
        let signedness = if stride == 1 {
            Signedness::Unsigned
        } else {
            Signedness::Signed
        };
        elem_type = int_ty(stride * 8, signedness, &load.evidence);
        for i in 0..count {
            let slice = &bytes[i * stride as usize..(i + 1) * stride as usize];
            let val: i64 = match stride {
                1 => slice[0] as i64,
                2 => i16::from_le_bytes(slice[..2].try_into().ok()?) as i64,
                4 => i32::from_le_bytes(slice[..4].try_into().ok()?) as i64,
                _ => i64::from_le_bytes(slice[..8].try_into().ok()?),
            };
            entries.push(const_expr(
                ConstValue::I64(val),
                elem_type.clone(),
                load.evidence.clone(),
            ));
        }
    } else {
        return None;
    }

    if count >= 3 {
        let mut args: Vec<Arc<SemanticExpression>> = vec![index_expr];
        args.extend(entries);
        return Some(intrinsic_expr(
            "const.lookup",
            &args,
            elem_type,
            load.evidence.clone(),
        ));
    }

    let bool_type = int_ty(1, Signedness::Unsigned, &load.evidence);
    let idx_type = if matches!(index_expr.ty, TypeConstraint::Integer { .. }) {
        index_expr.ty.clone()
    } else {
        int_ty(32, Signedness::Signed, &load.evidence)
    };
    let mut result = entries[count - 1].clone();
    for i in (0..count - 1).rev() {
        let cond = binary_expr(
            "==",
            index_expr.clone(),
            const_expr(
                ConstValue::I64(i as i64),
                idx_type.clone(),
                load.evidence.clone(),
            ),
            bool_type.clone(),
            load.evidence.clone(),
        );
        result = intrinsic_expr(
            "ssa.select",
            &[cond, entries[i].clone(), result],
            elem_type.clone(),
            load.evidence.clone(),
        );
    }
    Some(result)
}

fn try_decode_all_float32(
    raw: &[u8],
    n: usize,
    evidence: &EvidenceSet,
    output: &mut Vec<Arc<SemanticExpression>>,
) -> bool {
    let f32_type = float_ty(32, evidence);
    let mut decoded = Vec::new();
    for i in 0..n {
        let Some(f) = try_typed_float_bytes(&raw[i * 4..(i + 1) * 4]) else {
            return false;
        };
        decoded.push(const_expr(
            ConstValue::F32(f),
            f32_type.clone(),
            evidence.clone(),
        ));
    }
    *output = decoded;
    true
}

fn try_decode_all_float64(
    raw: &[u8],
    n: usize,
    evidence: &EvidenceSet,
    output: &mut Vec<Arc<SemanticExpression>>,
) -> bool {
    let f64_type = float_ty(64, evidence);
    let mut decoded = Vec::new();
    for i in 0..n {
        let Some(d) = try_nice_double_bytes(&raw[i * 8..(i + 1) * 8]) else {
            return false;
        };
        decoded.push(const_expr(
            ConstValue::F64(d),
            f64_type.clone(),
            evidence.clone(),
        ));
    }
    *output = decoded;
    true
}

fn try_base_and_scaled_index(
    arguments: &[SemanticExpression],
    definitions: &Definitions,
) -> Option<(u64, Arc<SemanticExpression>, i32)> {
    let (base_addr, scaled): (u64, Arc<SemanticExpression>) = if arguments.len() == 2
        && let Some(base) = try_constant(&SemanticDefinitions::deref(
            &wrap(&arguments[0]),
            definitions,
        )) {
        (
            base,
            SemanticDefinitions::deref(&wrap(&arguments[1]), definitions),
        )
    } else if arguments.len() == 1
        && let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &SemanticDefinitions::deref(&wrap(&arguments[0]), definitions).kind
        && operator.as_ref() == "+"
    {
        let left_arc = left.clone();
        let right_arc = right.clone();
        if let Some(base) = try_constant(&SemanticDefinitions::deref(&left_arc, definitions)) {
            (base, SemanticDefinitions::deref(&right_arc, definitions))
        } else if let Some(base) =
            try_constant(&SemanticDefinitions::deref(&right_arc, definitions))
        {
            (base, SemanticDefinitions::deref(&left_arc, definitions))
        } else {
            return None;
        }
    } else {
        return None;
    };

    let scaled = peel_conversions(&scaled);
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &scaled.kind
        && operator.as_ref() == "<<"
        && let Some(shift) = SemanticConstants::try_int64(right)
        && (0..=3).contains(&shift)
    {
        return Some((base_addr, peel_conversions(left), 1 << (shift as i32)));
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &scaled.kind
        && matches!(operator.as_ref(), "*" | "*i")
    {
        if let Some(mr) = SemanticConstants::try_int64(right)
            && matches!(mr, 1 | 2 | 4 | 8)
        {
            return Some((base_addr, peel_conversions(left), mr as i32));
        }
        if let Some(ml) = SemanticConstants::try_int64(left)
            && matches!(ml, 1 | 2 | 4 | 8)
        {
            return Some((base_addr, peel_conversions(right), ml as i32));
        }
    }
    None
}

fn same_index_expression(a: &Arc<SemanticExpression>, b: &Arc<SemanticExpression>) -> bool {
    if SemanticDefinitions::structurally_equal(a, b) {
        return true;
    }
    match (&a.kind, &b.kind) {
        (
            SemanticExpressionKind::Local { id: la, .. },
            SemanticExpressionKind::Local { id: lb, .. },
        ) => la == lb,
        (
            SemanticExpressionKind::Parameter { index: pa, .. },
            SemanticExpressionKind::Parameter { index: pb, .. },
        ) => pa == pb,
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
            sa == sb
                && ka == kb
                && match (ra, rb) {
                    (None, None) => true,
                    (Some(ra), Some(rb)) => same_index_expression(ra, rb),
                    _ => false,
                }
        }
        _ => false,
    }
}

/// <summary>
/// 只读段上的一次 q / d 读原样写进值类型的一段：按目标布局解成这一段里各字段的值，逐个写成字段赋值。
/// 段两端得落在字段边界上、填充得是 0，否则保持原样。
/// NOTE(port): 静态存储分支（C# `fields is IStaticFieldLookup` 转型 + 静态字段表开窗）够不到：
/// 本趟落地的 `fields` 面没有静态访问器（见文件头），该分支跳过。
/// </summary>
fn try_rodata_image_store(
    statement: &SemanticStatement,
    memory: Option<&dyn IConstantMemoryReader>,
    definitions: &Definitions,
    fields: Option<&dyn IInstanceFieldLookup>,
    method: &SemanticMethod,
    block: &SemanticBlock,
    site: usize,
) -> Option<Vec<SemanticStatement>> {
    let memory = memory?;
    let fields = fields?;
    let SemanticStatementKind::StoreIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &statement.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "store.compound" | "store.unknown") {
        return None;
    }
    let context = &method.method.declaring_type;

    // 成对写（`stp q0, q1, [x8]`）的每一路各是一次同宽的只读段读时，几路字节依次拼起来就是这一段的字面量。
    let address_count = if arguments.len() >= 3
        && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
    {
        2
    } else {
        1
    };
    if arguments.len() <= address_count {
        return None;
    }
    let values = wrap_all(&arguments[..arguments.len() - address_count]);
    let mut destination = wrap(&arguments[arguments.len() - address_count]);
    let mut offset: i64 = if address_count == 2 {
        SemanticConstants::try_int64(&arguments[arguments.len() - 1]).unwrap_or(0)
    } else {
        0
    };
    let reaching = |value: &Arc<SemanticExpression>| {
        SemanticDefinitions::reaching(value, method, block, site, None)
    };
    // 写基址是对象里的一处内部地址：按约定它定成 ref T，却不是对象本身，位移并回对象上。
    let derefed_destination = SemanticDefinitions::deref(&reaching(&destination), definitions);
    if let Some((root, displacement)) = UnknownStoreFolding::try_address(&derefed_destination)
        && matches!(
            root.ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. }
        )
    {
        destination = root;
        offset += displacement;
    }

    let lane_width = if values.len() > 1 && *access_width > 0 {
        *access_width / values.len() as i32
    } else {
        0
    };
    if offset < 0
        || offset > i32::MAX as i64
        || (values.len() > 1 && (*access_width <= 0 || *access_width % values.len() as i32 != 0))
    {
        return None;
    }

    let mut image: Vec<u8> = Vec::new();
    let mut load: Option<Arc<SemanticExpression>> = None;
    for value in &values {
        let reached = reaching(value);
        let derefed = SemanticDefinitions::deref(&reached, definitions);
        let peeled = peel_conversions(&derefed);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: read_name,
            arguments: load_arguments,
            access_width: read_access_width,
            ..
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(read_name.as_ref(), "load.compound" | "load.unknown")
            || load_arguments.len() != 2
        {
            return None;
        }
        // 读宽来自指令（ldr d 8、ldr q 16）；没记下时只有 compound 说得清是一颗 q 寄存器。
        let read_width = if *read_access_width > 0 {
            *read_access_width
        } else if read_name.as_ref() == "load.compound" {
            16
        } else {
            0
        };
        let address = try_address(load_arguments)?;
        if read_width != 8 && read_width != 16 {
            return None;
        }
        if values.len() > 1 && read_width != lane_width {
            return None;
        }
        if values.len() == 1 && *access_width > 0 && *access_width != read_width {
            return None;
        }
        if !memory.is_read_only(address, read_width) {
            return None;
        }
        let read_bytes = read_mem(memory, address, read_width)?;
        image.extend_from_slice(&read_bytes[..read_width as usize]);
        if load.is_none() {
            load = Some(peeled.clone());
        }
    }
    let load = load?;
    let width = image.len() as i64;

    // NOTE(port): 静态存储开窗不可达（见文件头）。目标是值本身（值局部 / 值类型字段）就在它里面开窗；
    // 是对象就先落到这一位移上的那个值类型字段。
    let (owner, owner_type, start): (Arc<SemanticExpression>, TypeKey, i32) = match &destination.ty
    {
        TypeConstraint::ManagedValue { ty: value_type, .. } => {
            (destination.clone(), value_type.clone(), offset as i32)
        }
        TypeConstraint::ManagedReference { .. }
            if ManagedArrayType::is_single_dimensional(&destination.ty)
                && let Some(element) = ManagedArrayType::try_element(&destination.ty)
                && let Some(element_key) = ArrayAddressing::element_key(&element)
                && fields.is_value_type(&element_key, Some(context)) == Some(true)
                && let Some(element_size) =
                    fields.unboxed_instance_size(&element_key, Some(context))
                && element_size > 0
                && offset >= ManagedArrayType::VECTOR_OFFSET as i64
                && (offset - ManagedArrayType::VECTOR_OFFSET as i64) % element_size as i64
                    + width
                    <= element_size as i64 =>
        {
            // 值类型元素的一维数组：按元素体积算出是第几颗、在元素里的起点，就在那颗元素里开窗。
            let owner = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: destination.clone(),
                    index: const_expr(
                        ConstValue::I64(
                            (offset - ManagedArrayType::VECTOR_OFFSET as i64) / element_size as i64,
                        ),
                        int_ty(32, Signedness::Signed, &statement.evidence),
                        statement.evidence.clone(),
                    ),
                    second: None,
                    extra_indices: Arc::from(Vec::new()),
                },
                ty: TypeConstraint::ManagedValue {
                    ty: element_key.clone(),
                    evidence: statement.evidence.clone(),
                },
                evidence: statement.evidence.clone(),
            });
            (
                owner,
                element_key,
                ((offset - ManagedArrayType::VECTOR_OFFSET as i64) % element_size as i64) as i32,
            )
        }
        TypeConstraint::ManagedReference {
            ty: Some(object_type),
            ..
        } if fields.is_value_type(object_type, Some(context)) == Some(false)
            && let Some(binding) =
                fields.find_instance_field(object_type, offset, Some(context))
            && let TypeConstraint::ManagedValue { ty: field_type, .. } = &binding.ty =>
        {
            let owner = field_expr(
                binding.key.clone(),
                Some(destination.clone()),
                false,
                binding.ty.clone(),
                &statement.evidence,
            );
            (owner, field_type.clone(), 0)
        }
        _ => return None,
    };

    let evidence = load.evidence.union(&statement.evidence);
    let leaves =
        ValueImageDecoding::window(&owner_type, start, &image, fields, Some(context), &evidence)?;
    if leaves.is_empty() {
        return None;
    }
    Some(
        leaves
            .iter()
            .map(|leaf| {
                let target = leaf.path.iter().fold(owner.clone(), |receiver, part| {
                    field_expr(
                        part.key.clone(),
                        Some(receiver),
                        false,
                        part.ty.clone(),
                        &statement.evidence,
                    )
                });
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target,
                        value: leaf.value.clone(),
                    },
                    evidence: statement.evidence.clone(),
                }
            })
            .collect(),
    )
}

#[allow(clippy::too_many_arguments)]
fn rewrite_statement(
    statement: &SemanticStatement,
    memory: Option<&dyn IConstantMemoryReader>,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: &Definitions,
    site: Option<UseSite<'_>>,
    return_type: &TypeConstraint,
    context: &TypeKey,
    fields: Option<&dyn IInstanceFieldLookup>,
    fold_context: Option<&FoldContext>,
    folded: &mut i32,
) -> SemanticStatement {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value }
            if is_wide_register_load(target, value, fold_context) =>
        {
            statement.clone()
        }
        SemanticStatementKind::Assign { target, value } => {
            // 按使用处整颗赋给的字段 / 数组元素定的型（见 TypeReadOnlyPhis）和那个目标一样是 metadata 定的。
            let prefer_float: bool = matches!(
                target.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            ) || (local_id(target).is_some_and(|id| {
                fold_context.is_some_and(|context| context.use_typed_locals.contains(&id))
            }));
            let new_value = fold_assigned(
                value.clone(),
                &target.ty,
                memory,
                abi,
                definitions,
                site,
                fold_context,
                folded,
                prefer_float,
                fields,
                Some(context),
                Some(target),
            );
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: new_value,
                },
                evidence: statement.evidence.clone(),
            }
        }
        SemanticStatementKind::Expression { value } => SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: rewrite_expression(value, memory, fold_context, folded),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: Some(fold_assigned(
                    value.clone(),
                    return_type,
                    memory,
                    abi,
                    definitions,
                    site,
                    fold_context,
                    folded,
                    false,
                    fields,
                    Some(context),
                    None,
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
                value: rewrite_expression(value, memory, fold_context, folded),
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
                condition: rewrite_expression(condition, memory, fold_context, folded),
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
                arguments: rewrite_store(statement, arguments, name, memory, fold_context, folded),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            },
            evidence: statement.evidence.clone(),
        },
        _ => statement.clone(),
    }
}

/// <summary>
/// 赋值 / 返回的目标已经是 HFA 时，先按整颗聚合读 rodata。否则 `new Color(1,1,1,1)` 的首 lane 会被 4 字节路径收成 `1f`。
/// </summary>
#[allow(clippy::too_many_arguments)]
fn fold_assigned(
    expression: Arc<SemanticExpression>,
    expected: &TypeConstraint,
    memory: Option<&dyn IConstantMemoryReader>,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: &Definitions,
    site: Option<UseSite<'_>>,
    fold_context: Option<&FoldContext>,
    folded: &mut i32,
    prefer_float: bool,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: Option<&TypeKey>,
    target: Option<&Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    // 读得比类型宽（16 字节的 ldr q 进了一颗 12 字节的 Vector3 局部），而这颗局部又被整颗按更宽的写写进内存：先不收。
    if let Some(target_expr) = target
        && let SemanticExpressionKind::Local { id, .. } = &target_expr.kind
        && let TypeConstraint::ManagedValue { ty: wide_type, .. } = &target_expr.ty
        && fold_context.is_some_and(|context| context.wide_value_locals.contains(id))
        && let wide_load = deref_peel(&expression, definitions)
        && matches!(&wide_load.kind, SemanticExpressionKind::RuntimeIntrinsic { name, access_width, .. } if matches!(name.as_ref(), "load.compound" | "load.unknown") && {
            let load_width = if *access_width > 0 { *access_width } else if name.as_ref() == "load.compound" { 16 } else { 0 };
            fields.and_then(|lookup| lookup.unboxed_instance_size(wide_type, context)).is_some_and(|wide_size| load_width > wide_size)
        })
    {
        return expression;
    }

    if let Some(packed) = try_fold_rodata_hfa(
        &expression,
        expected,
        memory,
        abi,
        definitions,
        fields,
        context,
        target,
        folded,
        prefer_float,
    ) {
        return packed;
    }

    // bool + float 这种非 HFA 值类型同样整颗躺在 rodata 上（ldr q / ldr d）。
    if let Some(structured) = try_fold_rodata_struct(
        &expression,
        expected,
        memory,
        definitions,
        fields,
        context,
        target,
        folded,
    ) {
        return structured;
    }

    // 比值类型窄的一次只读段访存只写了前几格；上面没收成的话照原样留着，
    // 不能按访存寄存器自己的位型落成一个标量。
    if is_narrow_rodata_load(&expression, expected, definitions, abi, fields, context) {
        return expression;
    }

    // 只读段上一次 4 字节的读进了浮点寄存器，类型却因为别处的证据成了 Conflict：判据与只读段上 ldr d 那一路相同。
    if let Some(target_expr) = target
        && matches!(&target_expr.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. }
        if {
            let mut chars = name.chars();
            matches!(chars.next(), Some('v' | 's')) && matches!(chars.next(), Some(c) if c.is_ascii_digit())
        })
        && !matches!(
            target_expr.ty,
            TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
        )
        && let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width: 4,
            ..
        } = &expression.kind
        && name.as_ref() == "load.unknown"
        && !arguments.is_empty()
        && let Some(memory_reader) = memory
        && let Some(single_address) = try_address(arguments)
        && memory_reader.is_read_only(single_address, 4)
        && let Some(single_bytes) = read_mem(memory_reader, single_address, 4)
        && let Some(short_single) = short_float_lane(
            u32::from_le_bytes(single_bytes[..4].try_into().expect("4 bytes")),
            &expression.evidence,
        )
    {
        *folded += 1;
        return short_single;
    }

    // 目标是元数据定型的字段 / 数组元素 / 方法返回值且类型为 float / double 时，只读段上对应宽度的读就是精确的 IEEE-754 浮点常量。
    if (target.is_none()
        || target.is_some_and(|target| {
            matches!(
                target.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            )
        }))
        && let Some(proven_float) =
            proven_rodata_float(&deref_peel(&expression, definitions), expected, memory)
    {
        *folded += 1;
        return proven_float;
    }

    // 标量 float 目标直接消费只读段 16 字节 load.compound 的第 0 条 lane。
    if matches!(expected, TypeConstraint::Float { width: 32, .. })
        && !target.is_some_and(|target| {
            local_id(target).is_some_and(|id| {
                fold_context.is_some_and(|context| context.wide_lane_locals.contains(&id))
            })
        })
        && let compound = deref_peel(&expression, definitions)
        && let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &compound.kind
        && name.as_ref() == "load.compound"
        && !arguments.is_empty()
        && let Some(memory_reader) = memory
        && let Some(compound_address) = try_address(arguments)
        && memory_reader.is_read_only(compound_address, 4)
        && let Some(lane0_bytes) = read_mem(memory_reader, compound_address, 4)
    {
        let lane0_float = f32::from_le_bytes(lane0_bytes[..4].try_into().expect("4 bytes"));
        if lane0_float.is_finite() {
            *folded += 1;
            return const_expr(
                ConstValue::F32(lane0_float),
                float_ty(32, &compound.evidence),
                compound.evidence.clone(),
            );
        }
    }

    // 整数字段的初值同样在 rodata：`adrp + ldr d` 一次搬两个 int。64 位不读：那一格经常是指针。
    if let Some(integer_literal) = try_rodata_integer(&expression, expected, memory) {
        *folded += 1;
        return integer_literal;
    }

    // 顺着单赋值定义把 `x1 = x0` 的右侧展开（调用 / 分配绝不能抄到这里）。
    let rewritten = rewrite_expression(&expression, memory, fold_context, folded);
    let peeked = deref_stable(rewritten.clone(), definitions, site, fold_context);
    let floated = float_if_needed(peeked.clone(), Some(expected), folded, prefer_float);
    if !Arc::ptr_eq(&floated, &peeked) {
        return floated;
    }

    // 未折成常量的 load.compound_part / load.register_lane 仍是内存/向量读的某一条 lane：保留承载该 lane 的局部。
    if is_local(&rewritten)
        && matches!(&peeked.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.compound_part" | "load.register_lane"))
    {
        return rewritten;
    }

    if Arc::ptr_eq(&peeked, &rewritten) || !has_side_effects(&peeked) {
        peeked
    } else {
        rewritten
    }
}

fn deref_stable(
    expression: Arc<SemanticExpression>,
    definitions: &Definitions,
    site: Option<UseSite<'_>>,
    fold_context: Option<&FoldContext>,
) -> Arc<SemanticExpression> {
    let mut expression = expression;
    let mut visited: HashSet<i32> = HashSet::new();
    while let SemanticExpressionKind::Local { id, .. } = &expression.kind {
        let id = *id;
        if !visited.insert(id) {
            break;
        }
        let Some(definition) = definitions.get(&id) else {
            break;
        };
        if let Some(use_site) = &site
            && (!use_site
                .stability
                .is_stable_at(id, definition, use_site.block, use_site.index)
                || (fold_context
                    .and_then(|context| context.loop_boundaries.as_ref())
                    .is_some_and(|boundaries| {
                        boundaries.crosses_changed_operands(
                            id,
                            use_site.block,
                            use_site.index,
                            definition,
                        )
                    })
                    && !is_invariant(definition)))
        {
            break;
        }
        expression = definition.clone();
    }
    expression
}

/// <summary>定义式不读局部 / 形参（常量、metadata、页地址、静态字段）：抄到哪里都是同一个求值。</summary>
fn is_invariant(definition: &Arc<SemanticExpression>) -> bool {
    !SemanticExpressionWalk::all(Some(definition))
        .iter()
        .any(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
        })
}

/// <summary>
/// 单赋值局部定义在哪些自然循环的体里。拷贝点在其中某个循环之外时不抄（除出口边整值拷贝且路上没改写操作数）。
/// 自然循环按 C# `InductionPointerFolding.NaturalLoops` 本地镜像（该面在 Rust 未落地）。
/// </summary>
struct LoopBoundaries {
    defined_in: IndexMap<i32, i32>,
    bodies: Vec<HashSet<i32>>,
    successors: IndexMap<i32, Vec<i32>>,
    predecessors: IndexMap<i32, Vec<i32>>,
    assigned_in: IndexMap<i32, HashSet<i32>>,
    blocks: IndexMap<i32, SemanticBlock>,
}

impl LoopBoundaries {
    fn for_method(method: &SemanticMethod) -> Option<Self> {
        let dominators = SemanticDominators::compute(method);
        let bodies = natural_loop_bodies(method, &dominators);
        if bodies.is_empty() {
            return None;
        }

        let mut defined_in: IndexMap<i32, i32> = IndexMap::new();
        let mut repeated: HashSet<i32> = HashSet::new();
        let mut assigned_in: IndexMap<i32, HashSet<i32>> = IndexMap::new();
        let mut blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            blocks.insert(block.id, block.clone());
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let Some(id) = local_id(&**target)
                {
                    assigned_in.entry(id).or_default().insert(block.id);
                    if defined_in.contains_key(&id) {
                        repeated.insert(id);
                    } else {
                        defined_in.insert(id, block.id);
                    }
                }
            }
        }
        for id in &repeated {
            defined_in.shift_remove(id);
        }

        // Prepare()：后继（含异常边、去重）、前驱、每块赋值表。
        let mut successors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in &method.blocks {
            let mut targets: Vec<i32> = Vec::new();
            for target in SemanticReachability::successors(block) {
                if !targets.contains(&target) {
                    targets.push(target);
                }
            }
            successors.insert(block.id, targets);
        }
        let mut predecessors: IndexMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();
        for (from, targets) in &successors {
            for to in targets {
                if let Some(list) = predecessors.get_mut(to) {
                    list.push(*from);
                }
            }
        }

        Some(Self {
            defined_in,
            bodies,
            successors,
            predecessors,
            assigned_in,
            blocks,
        })
    }

    fn leaves(&self, local: i32, use_block: i32) -> bool {
        self.defined_in.get(&local).is_some_and(|block| {
            self.bodies
                .iter()
                .any(|body| body.contains(block) && !body.contains(&use_block))
        })
    }

    fn crosses_changed_operands(
        &self,
        local: i32,
        use_block: i32,
        use_index: i32,
        definition: &Arc<SemanticExpression>,
    ) -> bool {
        if !self.leaves(local, use_block) {
            return false;
        }
        let Some(defining_block) = self.defined_in.get(&local).copied() else {
            return false;
        };
        self.crosses_changed_operands_inner(local, use_block, use_index, definition, defining_block)
    }

    fn crosses_changed_operands_inner(
        &self,
        local: i32,
        use_block: i32,
        use_index: i32,
        definition: &Arc<SemanticExpression>,
        defining_block: i32,
    ) -> bool {
        if !self.is_exit_edge_copy(local, use_block, use_index, defining_block) {
            return true;
        }

        let nodes = SemanticExpressionWalk::all(Some(definition));
        let operands: HashSet<i32> = nodes
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        if nodes
            .iter()
            .any(|node| matches!(node.kind, SemanticExpressionKind::Parameter { .. }))
        {
            return true;
        }
        if operands.is_empty() {
            return false;
        }

        let Some(defining_statements) = self
            .blocks
            .get(&defining_block)
            .map(|block| &block.statements)
        else {
            return true;
        };
        let at = defining_statements.iter().position(|statement| {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if local_id(target) == Some(local))
        });
        let Some(at) = at else {
            return true;
        };
        if defining_statements[at + 1..].iter().any(|statement| {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if local_id(target).is_some_and(|id| operands.contains(&id)))
        }) {
            return true;
        }

        let mut forward = reach(&self.successors, defining_block, defining_block);
        let mut backward = reach(&self.predecessors, use_block, defining_block);
        backward.insert(use_block);
        forward.retain(|block| backward.contains(block));
        forward.iter().any(|block| {
            operands.iter().any(|operand| {
                self.assigned_in
                    .get(operand)
                    .is_some_and(|sites| sites.contains(block))
            })
        })
    }

    /// <summary>用处那句是整值拷贝 `y = t`，所在块有前驱在定义所在的（某个不含用处块的）循环里。</summary>
    fn is_exit_edge_copy(
        &self,
        local: i32,
        use_block: i32,
        use_index: i32,
        defining_block: i32,
    ) -> bool {
        let Some(block) = self.blocks.get(&use_block) else {
            return false;
        };
        if use_index < 0 || use_index as usize >= block.statements.len() {
            return false;
        }
        let copied = matches!(&block.statements[use_index as usize].kind, SemanticStatementKind::Assign { value, .. } if local_id(value) == Some(local));
        copied
            && self.bodies.iter().any(|body| {
                body.contains(&defining_block)
                    && !body.contains(&use_block)
                    && self
                        .predecessors
                        .get(&use_block)
                        .is_some_and(|preds| preds.iter().any(|pred| body.contains(pred)))
            })
    }
}

/// <summary>从 `start` 的邻居起沿边走到的块，不经过 `barrier`。</summary>
fn reach(edges: &IndexMap<i32, Vec<i32>>, start: i32, barrier: i32) -> HashSet<i32> {
    let mut seen: HashSet<i32> = HashSet::new();
    let mut pending: Vec<i32> = edges.get(&start).cloned().unwrap_or_default();
    while let Some(next) = pending.pop() {
        if next == barrier || !seen.insert(next) {
            continue;
        }
        if let Some(neighbours) = edges.get(&next) {
            pending.extend(neighbours.iter().copied());
        }
    }
    seen
}

fn natural_loop_bodies(
    method: &SemanticMethod,
    dominators: &SemanticDominators,
) -> Vec<HashSet<i32>> {
    // C# InductionPointerFolding.NaturalLoops：回边按头块归组，体 = 头块 + 从各尾块逆走不经头块可达的块。
    let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
    let mut latches: IndexMap<i32, Vec<i32>> = IndexMap::new();
    for block in &method.blocks {
        for successor in SemanticReachability::successors(block) {
            predecessors.entry(successor).or_default().push(block.id);
            if dominators.dominates(successor, block.id) {
                latches.entry(successor).or_default().push(block.id);
            }
        }
    }
    let mut bodies = Vec::new();
    for (header, tails) in &latches {
        let mut body: HashSet<i32> = HashSet::from([*header]);
        let mut pending: Vec<i32> = tails.clone();
        while let Some(current) = pending.pop() {
            if !body.insert(current) {
                continue;
            }
            if let Some(preds) = predecessors.get(&current) {
                pending.extend(preds.iter().copied());
            }
        }
        bodies.push(body);
    }
    bodies
}

fn has_side_effects(expression: &Arc<SemanticExpression>) -> bool {
    SemanticExpressionWalk::all(Some(expression))
        .iter()
        .any(|item| match &item.kind {
            SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::Lambda { .. }
            | SemanticExpressionKind::Await { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.as_ref().starts_with("call.")
                    || name.as_ref().starts_with("yield.")
                    || name.as_ref().starts_with("alloc")
                    || name.as_ref().starts_with("object_new")
            }
            _ => false,
        })
}

/// <summary>
/// 非 HFA 的小结构体（`bool` 后面跟 float）也是一次 `ldr q` / `ldr d`。
/// 字段偏移来自 metadata，位型按字段类型读。对不上就保持原样。
/// </summary>
fn try_fold_rodata_struct(
    expression: &Arc<SemanticExpression>,
    expected: &TypeConstraint,
    memory: Option<&dyn IConstantMemoryReader>,
    definitions: &Definitions,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: Option<&TypeKey>,
    target: Option<&Arc<SemanticExpression>>,
    folded: &mut i32,
) -> Option<Arc<SemanticExpression>> {
    let fields = fields?;
    let memory = memory?;
    let TypeConstraint::ManagedValue {
        ty: struct_type, ..
    } = expected
    else {
        return None;
    };
    if fields.is_value_type(struct_type, context) != Some(true) {
        return None;
    }
    let size = fields.unboxed_instance_size(struct_type, context)?;
    if !matches!(size, 8 | 12 | 16) {
        return None;
    }
    let current = deref_peel(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &current.kind
    else {
        return None;
    };
    if arguments.is_empty() || !is_rodata_load(name, true) {
        return None;
    }
    let address = try_address(arguments)?;
    // 只读访存指令的宽度之内（ldr d 只搬 8 字节）；之外的字段这次没写，是目标原来的值。
    let width = if *access_width > 0 {
        size.min(*access_width)
    } else {
        size
    };
    let bytes = read_mem(memory, address, width)?;
    let lanes = decode_struct_literals(
        struct_type,
        &bytes[..width as usize],
        size,
        fields,
        context,
        &current.evidence,
        target,
    )?;
    let lane_values: Vec<SemanticExpression> = lanes.iter().map(|lane| (**lane).clone()).collect();
    let created = HfaValuePacking::create(expected, &lane_values, &current.evidence)?;
    *folded += 1;
    Some(created)
}

fn decode_struct_literals(
    struct_type: &TypeKey,
    bytes: &[u8],
    size: i32,
    fields: &dyn IInstanceFieldLookup,
    context: Option<&TypeKey>,
    evidence: &EvidenceSet,
    target: Option<&Arc<SemanticExpression>>,
) -> Option<Vec<Arc<SemanticExpression>>> {
    let mut lanes: Vec<Arc<SemanticExpression>> = Vec::new();
    let mut cursor: i32 = 0;
    while cursor < size {
        let Some(binding) = fields.find_instance_field(struct_type, cursor as i64, context) else {
            if (cursor as usize) < bytes.len() && bytes[cursor as usize] != 0 {
                return None;
            }
            cursor += 1;
            continue;
        };
        let payload = field_payload(&binding.ty, fields, context)?;
        if cursor as usize >= bytes.len() {
            let kept = untouched(target, &binding, evidence)?;
            lanes.push(kept);
        } else if cursor + payload.width > bytes.len() as i32
            || decode_scalar(
                &bytes[cursor as usize..(cursor + payload.width) as usize],
                &payload,
                evidence,
            )
            .is_none()
        {
            return None;
        } else {
            lanes.push(
                decode_scalar(
                    &bytes[cursor as usize..(cursor + payload.width) as usize],
                    &payload,
                    evidence,
                )
                .expect("checked above"),
            );
        }
        cursor += payload.width;
    }
    (lanes.len() >= 2).then_some(lanes)
}

/// <summary>
/// 这次没写到的字段写成目标自己的那个字段。目标要能无副作用地再求值一次。
/// </summary>
fn untouched(
    target: Option<&Arc<SemanticExpression>>,
    binding: &InstanceFieldBinding,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    let target = target?;
    is_pure_target(target).then(|| {
        field_expr(
            binding.key.clone(),
            Some(target.clone()),
            false,
            binding.ty.clone(),
            evidence,
        )
    })
}

fn is_pure_target(target: &SemanticExpression) -> bool {
    match &target.kind {
        SemanticExpressionKind::Local { .. } => true,
        SemanticExpressionKind::Field { receiver: None, .. } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => {
            matches!(receiver.kind, SemanticExpressionKind::Parameter { .. })
                || is_pure_target(receiver)
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second: None,
            ..
        } => {
            is_pure_target(array)
                && matches!(
                    index.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. }
                )
        }
        _ => false,
    }
}

/// <summary>值类型目标的一次只读段访存比它窄（访存宽度已知）。</summary>
fn is_narrow_rodata_load(
    expression: &Arc<SemanticExpression>,
    expected: &TypeConstraint,
    definitions: &Definitions,
    abi: Option<&dyn AbiLayoutClassifier>,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: Option<&TypeKey>,
) -> bool {
    let TypeConstraint::ManagedValue {
        ty: struct_type, ..
    } = expected
    else {
        return false;
    };
    let peeled = deref_peel(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, access_width, ..
    } = &peeled.kind
    else {
        return false;
    };
    if *access_width <= 0 || !is_rodata_load(name, true) {
        return false;
    }
    let width = *access_width;
    let size = match fields {
        Some(fields) if fields.is_value_type(struct_type, context) == Some(true) => fields
            .unboxed_instance_size(struct_type, context)
            .unwrap_or(0),
        _ => {
            let count = HfaValuePacking::homogeneous_count(expected, abi);
            if count > 1 {
                count
                    * if matches!(
                        HfaValuePacking::element_type(expected, abi, &EvidenceSet::empty()),
                        TypeConstraint::Float { width: 64, .. }
                    ) {
                        8
                    } else {
                        4
                    }
            } else {
                0
            }
        }
    };
    width < size
}

struct ScalarPayload {
    ty: TypeConstraint,
    width: i32,
    floating: bool,
    boolean: bool,
}

fn field_payload(
    ty: &TypeConstraint,
    fields: &dyn IInstanceFieldLookup,
    context: Option<&TypeKey>,
) -> Option<ScalarPayload> {
    match ty {
        TypeConstraint::Integer { width: 1, .. } => Some(ScalarPayload {
            ty: ty.clone(),
            width: 1,
            floating: false,
            boolean: true,
        }),
        TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
            Some(ScalarPayload {
                ty: ty.clone(),
                width: width / 8,
                floating: false,
                boolean: false,
            })
        }
        TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(ScalarPayload {
            ty: ty.clone(),
            width: width / 8,
            floating: true,
            boolean: false,
        }),
        TypeConstraint::Enum { underlying, .. } => {
            let enum_width = match **underlying {
                TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                    width / 8
                }
                _ => 4,
            };
            Some(ScalarPayload {
                ty: ty.clone(),
                width: enum_width,
                floating: false,
                boolean: false,
            })
        }
        TypeConstraint::ManagedValue { ty: key, .. } => {
            let size = fields.unboxed_instance_size(key, context)?;
            if !matches!(size, 1 | 2 | 4 | 8) {
                return None;
            }
            // NOTE(port): C# 的 `fields is IValueTypePartLookup` 转型：
            // `FindInstanceFieldByLayoutIndex(key, 0)` 有、`(_, 1)` 无 ⟺ 布局恰一个字段。
            let layout = fields.value_type_instance_fields(key, context)?;
            if layout.len() != 1 {
                return None;
            }
            let inner = &layout[0];
            if key.name.as_ref() == "Boolean" || size == 1 {
                return Some(ScalarPayload {
                    ty: ty.clone(),
                    width: 1,
                    floating: false,
                    boolean: true,
                });
            }
            if matches!(inner.ty, TypeConstraint::Float { .. }) {
                return Some(ScalarPayload {
                    ty: inner.ty.clone(),
                    width: size,
                    floating: true,
                    boolean: false,
                });
            }
            if inner.key.name.as_ref() == "value__"
                || matches!(
                    inner.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                )
            {
                return Some(ScalarPayload {
                    ty: ty.clone(),
                    width: size,
                    floating: false,
                    boolean: false,
                });
            }
            None
        }
        _ => None,
    }
}

fn decode_scalar(
    bytes: &[u8],
    payload: &ScalarPayload,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    if payload.boolean {
        if bytes.is_empty() || bytes[0] > 1 {
            return None;
        }
        return Some(const_expr(
            ConstValue::Bool(bytes[0] != 0),
            int_ty(1, Signedness::Unsigned, evidence),
            evidence.clone(),
        ));
    }
    if payload.floating && payload.width == 4 {
        let bits = u32::from_le_bytes(bytes[..4].try_into().ok()?);
        if bits == 0 {
            return Some(const_expr(
                ConstValue::F32(0.0),
                float_ty(32, evidence),
                evidence.clone(),
            ));
        }
        let literal = try_nice_float(bits)?;
        return Some(const_expr(
            ConstValue::F32(literal),
            float_ty(32, evidence),
            evidence.clone(),
        ));
    }
    if payload.floating && payload.width == 8 {
        let bits = u64::from_le_bytes(bytes[..8].try_into().ok()?);
        if bits == 0 {
            return Some(const_expr(
                ConstValue::F64(0.0),
                float_ty(64, evidence),
                evidence.clone(),
            ));
        }
        let literal = try_nice_double(bits)?;
        return Some(const_expr(
            ConstValue::F64(literal),
            float_ty(64, evidence),
            evidence.clone(),
        ));
    }
    if !matches!(payload.width, 1 | 2 | 4) {
        return None;
    }
    let signed: i64 = match payload.width {
        1 => bytes[0] as i8 as i64,
        2 => i16::from_le_bytes(bytes[..2].try_into().ok()?) as i64,
        _ => i32::from_le_bytes(bytes[..4].try_into().ok()?) as i64,
    };
    if !(-1_000_000..=1_000_000).contains(&signed) {
        return None;
    }
    Some(const_expr(
        ConstValue::I64(signed),
        payload.ty.clone(),
        evidence.clone(),
    ))
}

fn try_fold_rodata_hfa(
    expression: &Arc<SemanticExpression>,
    expected: &TypeConstraint,
    memory: Option<&dyn IConstantMemoryReader>,
    abi: Option<&dyn AbiLayoutClassifier>,
    definitions: &Definitions,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: Option<&TypeKey>,
    target: Option<&Arc<SemanticExpression>>,
    folded: &mut i32,
    typed: bool,
) -> Option<Arc<SemanticExpression>> {
    let count = HfaValuePacking::homogeneous_count(expected, abi);
    let memory = memory?;
    if count <= 1 {
        return None;
    }
    let current = deref_peel(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &current.kind
    else {
        return None;
    };
    if arguments.is_empty() || !is_rodata_load(name, true) {
        return None;
    }
    let address = try_address(arguments)?;
    let element = HfaValuePacking::element_type(expected, abi, &current.evidence);
    let wide = matches!(element, TypeConstraint::Float { width: 64, .. });
    let stride = if wide { 8 } else { 4 };
    // 只读访存指令搬了几路（12 字节 Vector3 的 x/y 是一个 ldr d）；之后的几路这次没写，是目标原来的分量。
    let loaded = if *access_width > 0 {
        count.min(*access_width / stride)
    } else {
        count
    };
    if loaded == 0 {
        return None;
    }
    let bytes = read_mem(memory, address, loaded * stride)?;

    let mut lanes: Vec<Option<Arc<SemanticExpression>>> = vec![None; count as usize];
    if loaded < count {
        let TypeConstraint::ManagedValue {
            ty: struct_type, ..
        } = expected
        else {
            return None;
        };
        let fields = fields?;
        for index in loaded..count {
            let binding =
                fields.find_instance_field(struct_type, (index * stride) as i64, context)?;
            let kept = untouched(target, &binding, &current.evidence)?;
            lanes[index as usize] = Some(kept);
        }
    }

    for index in 0..loaded {
        let slice = &bytes[(index * stride) as usize..((index + 1) * stride) as usize];
        if wide {
            let value = if typed {
                let raw = f64::from_le_bytes(slice[..8].try_into().ok()?);
                raw.is_finite().then_some(raw)?
            } else {
                try_hfa_double(slice)?
            };
            lanes[index as usize] = Some(const_expr(
                ConstValue::F64(value),
                element.clone(),
                current.evidence.clone(),
            ));
        } else {
            let value = if typed {
                try_typed_float_bytes(slice)?
            } else {
                try_hfa_float32(slice)?
            };
            lanes[index as usize] = Some(const_expr(
                ConstValue::F32(value),
                element.clone(),
                current.evidence.clone(),
            ));
        }
    }

    let lane_values: Vec<SemanticExpression> = lanes
        .into_iter()
        .map(|lane| lane.map(|lane| (*lane).clone()))
        .collect::<Option<Vec<_>>>()?;
    let created = HfaValuePacking::create(expected, &lane_values, &current.evidence)?;
    *folded += 1;
    Some(created)
}

fn try_hfa_float32(bytes: &[u8]) -> Option<f32> {
    if bytes.len() < 4 {
        return None;
    }
    let bits = u32::from_le_bytes(bytes[..4].try_into().ok()?);
    if bits == 0 {
        Some(0.0)
    } else {
        try_nice_float(bits)
    }
}

fn try_hfa_double(bytes: &[u8]) -> Option<f64> {
    if bytes.len() < 8 {
        return None;
    }
    let bits = u64::from_le_bytes(bytes[..8].try_into().ok()?);
    if bits == 0 {
        Some(0.0)
    } else {
        try_nice_double(bits)
    }
}

fn peel_conversions(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut expression = expression.clone();
    for _ in 0..4 {
        let SemanticExpressionKind::Unary { operator, operand } = &expression.kind else {
            return expression;
        };
        if matches!(operator.as_ref(), "!" | "~" | "as") {
            return expression;
        }
        expression = operand.clone();
    }
    expression
}

fn rewrite_arguments(
    expressions: &[Arc<SemanticExpression>],
    memory: Option<&dyn IConstantMemoryReader>,
    fold_context: Option<&FoldContext>,
    folded: &mut i32,
) -> Vec<Arc<SemanticExpression>> {
    expressions
        .iter()
        .map(|expression| rewrite_expression(expression, memory, fold_context, folded))
        .collect()
}

fn rewrite_store(
    statement: &SemanticStatement,
    arguments: &[SemanticExpression],
    name: &str,
    memory: Option<&dyn IConstantMemoryReader>,
    fold_context: Option<&FoldContext>,
    folded: &mut i32,
) -> Arc<[SemanticExpression]> {
    let original = wrap_all(arguments);
    let rewritten = rewrite_arguments(&original, memory, fold_context, folded);
    if rewritten.is_empty() {
        return wrap_all(arguments)
            .into_iter()
            .map(|a| (*a).clone())
            .collect::<Vec<_>>()
            .into();
    }

    // 16 字节 q 写的值不能先收成首 lane，否则后面相邻字段的字面量就没了。
    if name == "store.compound"
        && arguments.len() == 3
        && !matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. })
    {
        let _ = statement;
        return Arc::from(
            rewritten
                .iter()
                .map(|item| (**item).clone())
                .collect::<Vec<_>>(),
        );
    }

    let first_ty = rewritten[0].ty.clone();
    let value = float_if_needed(rewritten[0].clone(), Some(&first_ty), folded, true);
    if Arc::ptr_eq(&value, &rewritten[0]) {
        return Arc::from(
            rewritten
                .iter()
                .map(|item| (**item).clone())
                .collect::<Vec<_>>(),
        );
    }
    let mut out: Vec<SemanticExpression> = rewritten.iter().map(|item| (**item).clone()).collect();
    out[0] = (*value).clone();
    Arc::from(out)
}

fn rewrite_expression(
    expression: &Arc<SemanticExpression>,
    memory: Option<&dyn IConstantMemoryReader>,
    fold_context: Option<&FoldContext>,
    folded: &mut i32,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Constant {
        value: ConstValue::F64(raw),
        ..
    } = &expression.kind
        && let Some(literal) = try_recover_float32_f64(*raw)
    {
        *folded += 1;
        return const_expr(
            ConstValue::F32(literal),
            float_ty(32, &expression.evidence),
            expression.evidence.clone(),
        );
    }

    if let Some(splat) = try_splat_lane(expression) {
        *folded += 1;
        return splat;
    }

    if let Some(memory_reader) = memory
        && let Some(lane_constant) = try_read_only_lane(expression, memory_reader, fold_context)
    {
        *folded += 1;
        return lane_constant;
    }

    if let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &expression.kind
        && is_rodata_load(name, false)
        && let Some(memory_reader) = memory
    {
        let arguments_snapshot: Vec<SemanticExpression> = arguments.to_vec();
        if let Some(selected) = try_conditional_rodata(
            expression,
            memory_reader,
            fold_context.map(|ctx| &ctx.definitions),
        ) {
            *folded += 1;
            return selected;
        }

        // `ldr d` 标成 float64：8 字节里是两个字段字面量，或一颗 double。先按 double，再按两格。
        if matches!(expression.ty, TypeConstraint::Float { width: 64, .. })
            && *access_width != 4
            && let Some(pair_address) = try_address(&arguments_snapshot)
            && memory_reader.is_read_only(pair_address, 8)
            && let Some(pair_bytes) = read_mem(memory_reader, pair_address, 8)
        {
            // 若 8 字节同时匹配“两个极短 float32 字面量”与“很小的 double 分数”，优先看哪种十进制有效数字显著更短。
            let pair = try_literal_pair(&pair_bytes, &expression.evidence, None);
            if let Some(paired_double) = try_nice_double_bytes(&pair_bytes)
                && (pair.is_none()
                    || significant_digits(&format_float64_round_trip(paired_double))
                        <= pair_digits(pair.as_ref().expect("pair checked")))
            {
                *folded += 1;
                return const_expr(
                    ConstValue::F64(paired_double),
                    float_ty(64, &expression.evidence),
                    expression.evidence.clone(),
                );
            }

            // 量级窗口外的 double 与两格读法比最短十进制写法的位数：
            if let Some((short_double, double_digits)) = short_double_digits(&pair_bytes)
                && (pair.is_none()
                    || double_digits < pair_digits(pair.as_ref().expect("pair checked")))
            {
                *folded += 1;
                return const_expr(
                    ConstValue::F64(short_double),
                    float_ty(64, &expression.evidence),
                    expression.evidence.clone(),
                );
            }

            if let Some(pair) = pair {
                *folded += 1;
                return pair;
            }
        } else if (is_float_typed(expression) || matches!(*access_width, 0 | 4))
            && !matches!(
                expression.ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. }
            )
            && let Some(address) = try_address(&arguments_snapshot)
            && memory_reader.is_read_only(address, 4)
            && let Some(float_bytes) = read_mem(memory_reader, address, 4)
            && let Some(float_value) = if is_float_typed(expression)
                || is_read_only_single(expression, address, memory_reader)
            {
                try_typed_float_bytes(&float_bytes)
            } else {
                try_nice_float_bytes(&float_bytes)
            }
        {
            *folded += 1;
            return const_expr(
                ConstValue::F32(float_value),
                float_ty(32, &expression.evidence),
                expression.evidence.clone(),
            );
        }

        // 先试 4 字节：`0.15f` 这类不能按 8 字节误收成非规约 double。
        if matches!(*access_width, 0 | 8)
            && !matches!(
                expression.ty,
                TypeConstraint::Float { width: 32, .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. }
            )
            && let Some(wide_address) = try_address(&arguments_snapshot)
            && memory_reader.is_read_only(wide_address, 8)
            && let Some(double_bytes) = read_mem(memory_reader, wide_address, 8)
            && let Some(double_value) = try_nice_double_bytes(&double_bytes)
        {
            *folded += 1;
            return const_expr(
                ConstValue::F64(double_value),
                float_ty(64, &expression.evidence),
                expression.evidence.clone(),
            );
        }

        // 不可写段上 8 字节的浮点读：一颗 double 还是两个 float，看哪种读法的最短十进制写法位数少。
        if ((*access_width == 8 && matches!(expression.ty, TypeConstraint::Float { .. }))
            || (*access_width != 8
                && matches!(expression.ty, TypeConstraint::Float { width: 64, .. })))
            && let Some(literal_address) = try_address(&arguments_snapshot)
            && memory_reader.is_read_only(literal_address, 8)
            && let Some(literal_bytes) = read_mem(memory_reader, literal_address, 8)
            && let Some(short_literal) = try_short_literal(&literal_bytes, &expression.evidence)
        {
            *folded += 1;
            return short_literal;
        }
    }

    // fcmp 只有标量形式：d 寄存器读进来比较的只读 8 字节就是一颗 double。
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && operator.as_ref() == "compare.f"
        && (compared_double(left, memory).is_some() || compared_double(right, memory).is_some())
    {
        *folded += 1;
        let new_left = compared_double(left, memory).unwrap_or_else(|| left.clone());
        let new_right = compared_double(right, memory).unwrap_or_else(|| right.clone());
        let rebuilt = binary_expr(
            "compare.f",
            new_left,
            new_right,
            expression.ty.clone(),
            expression.evidence.clone(),
        );
        return rewrite_expression(&rebuilt, memory, fold_context, folded);
    }

    match &expression.kind {
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            parameter_types,
            ..
        } => {
            let mut next = (**expression).clone();
            if let SemanticExpressionKind::Call {
                receiver: new_receiver,
                arguments: new_arguments,
                ..
            } = &mut next.kind
            {
                *new_receiver = receiver
                    .as_ref()
                    .map(|nested| rewrite_expression(nested, memory, fold_context, folded));
                let wrapped = wrap_all(arguments);
                let rewritten_args =
                    rewrite_call_arguments(&wrapped, parameter_types, memory, fold_context, folded);
                *new_arguments = args_of(&rewritten_args);
            }
            Arc::new(next)
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            let mut next = (**expression).clone();
            if let SemanticExpressionKind::Field {
                receiver: new_receiver,
                ..
            } = &mut next.kind
            {
                *new_receiver = receiver
                    .as_ref()
                    .map(|nested| rewrite_expression(nested, memory, fold_context, folded));
            }
            Arc::new(next)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            let new_left = match proven_rodata_float(left, &expression.ty, memory) {
                Some(left_float) => count_folded(left_float, folded),
                None => rewrite_expression(left, memory, fold_context, folded),
            };
            let new_right = match proven_rodata_float(right, &expression.ty, memory) {
                Some(right_float) => count_folded(right_float, folded),
                None => rewrite_expression(right, memory, fold_context, folded),
            };
            let rebuilt = binary_expr(
                operator,
                new_left,
                new_right,
                expression.ty.clone(),
                expression.evidence.clone(),
            );
            float_binary(rebuilt, folded)
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            let mut next = (**expression).clone();
            if let SemanticExpressionKind::Unary {
                operand: new_operand,
                ..
            } = &mut next.kind
            {
                *new_operand = rewrite_expression(operand, memory, fold_context, folded);
            }
            Arc::new(next)
        }
        SemanticExpressionKind::NewObject {
            arguments,
            parameter_types,
            ..
        } => {
            let wrapped = wrap_all(arguments);
            let rewritten_args = rewrite_constructor_arguments(
                &wrapped,
                parameter_types,
                memory,
                fold_context,
                folded,
            );
            let mut next = (**expression).clone();
            if let SemanticExpressionKind::NewObject {
                arguments: new_arguments,
                ..
            } = &mut next.kind
            {
                *new_arguments = args_of(&rewritten_args);
            }
            Arc::new(next)
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            let wrapped = wrap_all(arguments);
            let rewritten_args = rewrite_arguments(&wrapped, memory, fold_context, folded);
            with_arguments(expression, &rewritten_args)
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            let mut next = (**expression).clone();
            if let SemanticExpressionKind::ArrayElement {
                array: new_array,
                index: new_index,
                second: new_second,
                ..
            } = &mut next.kind
            {
                *new_array = rewrite_expression(array, memory, fold_context, folded);
                *new_index = rewrite_expression(index, memory, fold_context, folded);
                *new_second = second
                    .as_ref()
                    .map(|trailing| rewrite_expression(trailing, memory, fold_context, folded));
            }
            Arc::new(next)
        }
        SemanticExpressionKind::Lambda { .. } => {
            let mut next = (**expression).clone();
            if let SemanticExpressionKind::Lambda { body, .. } = &mut next.kind {
                let rewritten_body = rewrite_lambda(body, memory, fold_context, folded);
                *body = Arc::from(rewritten_body);
            }
            Arc::new(next)
        }
        _ => expression.clone(),
    }
}

/// <summary>
/// 构造的形参是 float 时，只读段上读进 W 寄存器再 `fmov` 的 4 字节就是 float 字面量。
/// </summary>
fn rewrite_constructor_arguments(
    arguments: &[Arc<SemanticExpression>],
    parameter_types: &[TypeConstraint],
    memory: Option<&dyn IConstantMemoryReader>,
    fold_context: Option<&FoldContext>,
    folded: &mut i32,
) -> Vec<Arc<SemanticExpression>> {
    let mut builder = rewrite_arguments(arguments, memory, fold_context, folded);
    if memory.is_none() || builder.len() < 2 {
        return builder;
    }
    let memory_reader = memory.expect("checked above");
    for index in 0..builder.len() {
        let float_slot = if !parameter_types.is_empty() && parameter_types.len() == builder.len() {
            matches!(
                parameter_types[index],
                TypeConstraint::Float { width: 32, .. }
            )
        } else {
            (0..builder.len()).all(|other| {
                other == index
                    || matches!(builder[other].ty, TypeConstraint::Float { width: 32, .. })
            })
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: load_arguments,
            access_width,
            ..
        } = &builder[index].kind
        else {
            continue;
        };
        if !float_slot
            || load_arguments.is_empty()
            || !matches!(*access_width, 0 | 4)
            || !is_rodata_load(name, false)
        {
            continue;
        }
        let Some(address) = try_address(load_arguments) else {
            continue;
        };
        if !memory_reader.is_read_only(address, 4) {
            continue;
        }
        let Some(bytes) = read_mem(memory_reader, address, 4) else {
            continue;
        };
        let Some(value) = try_typed_float_bytes(&bytes) else {
            continue;
        };
        builder[index] = const_expr(
            ConstValue::F32(value),
            float_ty(32, &builder[index].evidence),
            builder[index].evidence.clone(),
        );
        *folded += 1;
    }
    builder
}

fn count_folded(expression: Arc<SemanticExpression>, folded: &mut i32) -> Arc<SemanticExpression> {
    *folded += 1;
    expression
}

/// <summary>
/// 用处已证明是 `float` / `double` 时，只读段上宽度相符的读直接按 IEEE-754 位型解码为浮点字面量。
/// </summary>
fn proven_rodata_float(
    operand: &Arc<SemanticExpression>,
    expected: &TypeConstraint,
    memory: Option<&dyn IConstantMemoryReader>,
) -> Option<Arc<SemanticExpression>> {
    let memory = memory?;
    let TypeConstraint::Float { width: bits, .. } = expected else {
        return None;
    };
    if !matches!(bits, 32 | 64) {
        return None;
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &operand.kind
    else {
        return None;
    };
    if arguments.is_empty() || !is_rodata_load(name, false) {
        return None;
    }
    let address = try_address(arguments)?;
    let byte_width = bits / 8;
    if *access_width > 0 && *access_width != byte_width {
        return None;
    }
    if !memory.is_read_only(address, byte_width) {
        return None;
    }
    let bytes = read_mem(memory, address, byte_width)?;
    if *bits == 64 {
        let value = f64::from_le_bytes(bytes[..8].try_into().ok()?);
        value.is_finite().then(|| {
            const_expr(
                ConstValue::F64(value),
                float_ty(64, &operand.evidence),
                operand.evidence.clone(),
            )
        })
    } else {
        let single = f32::from_le_bytes(bytes[..4].try_into().ok()?);
        single.is_finite().then(|| {
            const_expr(
                ConstValue::F32(single),
                float_ty(32, &operand.evidence),
                operand.evidence.clone(),
            )
        })
    }
}

fn rewrite_call_arguments(
    arguments: &[Arc<SemanticExpression>],
    parameter_types: &[TypeConstraint],
    memory: Option<&dyn IConstantMemoryReader>,
    fold_context: Option<&FoldContext>,
    folded: &mut i32,
) -> Vec<Arc<SemanticExpression>> {
    let mut rewritten = rewrite_arguments(arguments, memory, fold_context, folded);
    if memory.is_none() || parameter_types.is_empty() {
        return rewritten;
    }
    let count = rewritten.len().min(parameter_types.len());
    for index in 0..count {
        if let Some(literal) =
            proven_rodata_float(&rewritten[index], &parameter_types[index], memory)
        {
            rewritten[index] = literal;
            *folded += 1;
        }
    }
    rewritten
}

fn compared_double(
    operand: &Arc<SemanticExpression>,
    memory: Option<&dyn IConstantMemoryReader>,
) -> Option<Arc<SemanticExpression>> {
    let memory = memory?;
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &operand.kind
    else {
        return None;
    };
    if name.as_ref() != "load.unknown"
        || !matches!(operand.ty, TypeConstraint::Float { width: 64, .. })
        || *access_width != 8
    {
        return None;
    }
    let address = try_address(arguments)?;
    if !memory.is_read_only(address, 8) {
        return None;
    }
    let bytes = read_mem(memory, address, 8)?;
    let value = f64::from_le_bytes(bytes[..8].try_into().ok()?);
    value.is_finite().then(|| {
        const_expr(
            ConstValue::F64(value),
            operand.ty.clone(),
            operand.evidence.clone(),
        )
    })
}

fn rewrite_lambda(
    body: &[SemanticStatement],
    memory: Option<&dyn IConstantMemoryReader>,
    fold_context: Option<&FoldContext>,
    folded: &mut i32,
) -> Vec<SemanticStatement> {
    if body.is_empty() {
        return Vec::new();
    }
    let definitions: Definitions = IndexMap::new();
    let return_type = TypeConstraint::unknown(EvidenceSet::empty());
    let context = TypeKey::default();
    body.iter()
        .map(|statement| {
            rewrite_statement(
                statement,
                memory,
                None,
                &definitions,
                None,
                &return_type,
                &context,
                None,
                fold_context,
                folded,
            )
        })
        .collect()
}

fn float_binary(binary: Arc<SemanticExpression>, folded: &mut i32) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &binary.kind
    else {
        return binary;
    };
    let float_op = matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f" | "compare.f");
    let relational = matches!(operator.as_ref(), "<" | "<=" | ">" | ">=");
    if !float_op && !relational {
        return binary;
    }
    // compare.f 的结果类型是标志位，不是 float。条件码折成 `<` 之后也一样：另一侧已经是 float 才收。
    let prefer = float_op || is_floatish(left) || is_floatish(right);
    if !prefer {
        return binary;
    }
    let left_snapshot = left.clone();
    let right_snapshot = right.clone();
    let new_left = float_if_needed(
        left_snapshot.clone(),
        operand_float_type(&right_snapshot).as_ref(),
        folded,
        true,
    );
    let new_right = float_if_needed(
        right_snapshot.clone(),
        operand_float_type(&left_snapshot).as_ref(),
        folded,
        true,
    );
    binary_expr(
        operator,
        new_left,
        new_right,
        binary.ty.clone(),
        binary.evidence.clone(),
    )
}

fn is_floatish(expression: &SemanticExpression) -> bool {
    matches!(expression.ty, TypeConstraint::Float { .. })
        || matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(_) | ConstValue::F64(_),
                ..
            }
        )
        || matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f"))
}

fn operand_float_type(sibling: &SemanticExpression) -> Option<TypeConstraint> {
    match &sibling.ty {
        TypeConstraint::Float { .. } => Some(sibling.ty.clone()),
        _ => None,
    }
}

fn float_if_needed(
    expression: Arc<SemanticExpression>,
    ty: Option<&TypeConstraint>,
    folded: &mut i32,
    prefer_float: bool,
) -> Arc<SemanticExpression> {
    if !matches!(ty, Some(TypeConstraint::Float { .. })) && !prefer_float {
        return expression;
    }
    let candidate = peel_simd_dup(expression.clone());
    let SemanticExpressionKind::Constant { value, .. } = &candidate.kind else {
        return expression;
    };
    let value = value.clone();
    if let Some(bits32) = try_integer_bits(&value)
        && let Some(decoded32) = try_nice_float(bits32)
    {
        *folded += 1;
        let result_ty = match ty {
            Some(TypeConstraint::Float { width: 32, .. }) => ty.expect("float32").clone(),
            _ => float_ty(32, &expression.evidence),
        };
        return const_expr(
            ConstValue::F32(decoded32),
            result_ty,
            expression.evidence.clone(),
        );
    }
    if let Some(bits64) = try_integer_bits64(&value)
        && bits64 > u32::MAX as u64
        && let Some(decoded64) = try_nice_double(bits64)
    {
        *folded += 1;
        let result_ty = match ty {
            Some(TypeConstraint::Float { width: 64, .. }) => ty.expect("float64").clone(),
            _ => float_ty(64, &expression.evidence),
        };
        return const_expr(
            ConstValue::F64(decoded64),
            result_ty,
            expression.evidence.clone(),
        );
    }
    expression
}

/// <summary>
/// SIMD `dup` 之后取 lane：`load.compound_part(1f, i)` 源码就是那个标量。
/// </summary>
fn try_splat_lane(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != "load.compound_part" || arguments.is_empty() {
        return None;
    }
    let source = &arguments[0];
    let SemanticExpressionKind::Constant { value, .. } = &source.kind else {
        return None;
    };
    match value {
        ConstValue::F32(f32) => {
            let nice32 = try_nice_float(f32.to_bits())?;
            Some(const_expr(
                ConstValue::F32(nice32),
                float_ty(32, &expression.evidence),
                expression.evidence.union(&source.evidence),
            ))
        }
        ConstValue::F64(f64) => {
            if (*f64 as f32) as f64 != *f64 {
                return None;
            }
            let nice64 = try_nice_float((*f64 as f32).to_bits())?;
            Some(const_expr(
                ConstValue::F32(nice64),
                float_ty(32, &expression.evidence),
                expression.evidence.union(&source.evidence),
            ))
        }
        _ => None,
    }
}

/// <summary>
/// SIMD `dup` 把同一个立即数填进向量。赋给 float 字段时，源码写的是那个立即数。
/// </summary>
fn peel_simd_dup(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut expression = expression;
    loop {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return expression;
        };
        if name.as_ref() != "arm64.dup" || arguments.len() != 1 {
            return expression;
        }
        expression = wrap(&arguments[0]);
    }
}

fn try_integer_bits64(value: &ConstValue) -> Option<u64> {
    match value {
        ConstValue::U64(number) => Some(*number),
        ConstValue::I64(number) => Some(*number as u64),
        ConstValue::U32(number) => Some(*number as u64),
        ConstValue::I32(number) => Some(*number as u32 as u64),
        _ => None,
    }
}

fn try_recover_float32(value: &ConstValue) -> Option<f32> {
    let ConstValue::F64(number) = value else {
        return None;
    };
    let bits = number.to_bits();
    (bits >> 32 == 0)
        .then(|| try_nice_float(bits as u32))
        .flatten()
}

fn try_recover_float32_f64(number: f64) -> Option<f32> {
    try_recover_float32(&ConstValue::F64(number))
}

fn try_integer_bits(value: &ConstValue) -> Option<u32> {
    match value {
        ConstValue::I32(number) => Some(*number as u32),
        ConstValue::U32(number) => Some(*number),
        ConstValue::I64(number) if *number >= i32::MIN as i64 && *number <= u32::MAX as i64 => {
            Some(*number as u32)
        }
        ConstValue::U64(number) if *number <= u32::MAX as u64 => Some(*number as u32),
        _ => None,
    }
}

/// <summary>
/// 只读段上一次 16 字节读之后按 lane 取：那条 lane 的字节就在读的地址加 lane 位移上。
/// </summary>
fn try_read_only_lane(
    expression: &Arc<SemanticExpression>,
    memory: &dyn IConstantMemoryReader,
    fold_context: Option<&FoldContext>,
) -> Option<Arc<SemanticExpression>> {
    let mut current = expression.clone();
    // 只读段上的读与位置无关：只写一次的局部就是那次 q / d 读。
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
        && name.as_ref() == "load.compound_part"
        && matches!(arguments.as_ref(), [source, lane_of_source] if matches!(source.kind, SemanticExpressionKind::Local { .. }))
        && let Some(definitions) = fold_context.map(|context| &context.definitions)
        && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
        && let Some(defined) = definitions.get(id)
        && matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name: defined_name, .. } if is_rodata_load(defined_name, true))
    {
        let lane_snapshot = wrap(&arguments[1]);
        let defined_snapshot = defined.clone();
        current = with_arguments(&current, &[defined_snapshot, lane_snapshot]);
    }

    let SemanticExpressionKind::RuntimeIntrinsic {
        name: part_name,
        arguments: part_arguments,
        access_width: part_access_width,
        ..
    } = &current.kind
    else {
        return None;
    };
    if part_name.as_ref() != "load.compound_part" || part_arguments.len() != 2 {
        return None;
    }
    let load = wrap(&part_arguments[0]);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name: load_name,
        arguments: load_arguments,
        access_width: load_access_width,
        ..
    } = &load.kind
    else {
        return None;
    };
    if !is_rodata_load(load_name, true) {
        return None;
    }
    let position = SemanticConstants::try_int64(&part_arguments[1])?;
    if position < 0 {
        return None;
    }
    let width = if *part_access_width > 0 {
        *part_access_width
    } else {
        ProposalVerifier::width_of(&current.ty)
    };
    if !matches!(width, 4 | 8) {
        return None;
    }
    let loaded = if *load_access_width > 0 {
        *load_access_width
    } else if load_name.as_ref() == "load.compound" {
        16
    } else {
        ProposalVerifier::width_of(&load.ty)
    };
    if !matches!(loaded, 8 | 16) || (position + 1) * width as i64 > loaded as i64 {
        return None;
    }
    let address = try_address(load_arguments)?;
    if !memory.is_read_only(address, loaded) {
        return None;
    }
    let bytes = read_mem(memory, address + (position * width as i64) as u64, width)?;
    let value: Option<ConstValue> = match (&current.ty, width) {
        (TypeConstraint::Float { width: 64, .. }, 8) => Some(ConstValue::F64(f64::from_le_bytes(
            bytes[..8].try_into().ok()?,
        ))),
        (TypeConstraint::Float { width: 32, .. }, 4) => Some(ConstValue::F32(f32::from_le_bytes(
            bytes[..4].try_into().ok()?,
        ))),
        (TypeConstraint::Integer { width: 64, .. }, 8) => Some(ConstValue::I64(
            i64::from_le_bytes(bytes[..8].try_into().ok()?),
        )),
        (TypeConstraint::Integer { width: 32, .. }, 4) => Some(ConstValue::I64(
            i32::from_le_bytes(bytes[..4].try_into().ok()?) as i64,
        )),
        _ => None,
    };
    value.map(|value| const_expr(value, current.ty.clone(), current.evidence.clone()))
}

fn is_rodata_load(name: &str, allow_compound: bool) -> bool {
    name == "load.unknown" || (allow_compound && name == "load.compound")
}

/// <summary>
/// 赋给整数 / 布尔字段的 rodata 读就是源码字面量。
/// </summary>
fn try_rodata_integer(
    expression: &Arc<SemanticExpression>,
    expected: &TypeConstraint,
    memory: Option<&dyn IConstantMemoryReader>,
) -> Option<Arc<SemanticExpression>> {
    let memory = memory?;
    let mut integer_ty: Option<TypeConstraint> = match expected {
        TypeConstraint::Integer { .. } => Some(expected.clone()),
        _ => match &expression.ty {
            TypeConstraint::Integer { .. } => Some(expression.ty.clone()),
            _ => None,
        },
    };
    if matches!(expected, TypeConstraint::Enum { .. }) {
        integer_ty = Some(int_ty(32, Signedness::Signed, &expression.evidence));
    }
    let TypeConstraint::Integer {
        width: bits,
        signedness,
        ..
    } = integer_ty?
    else {
        return None;
    };
    if !matches!(bits, 1 | 8 | 16 | 32) {
        return None;
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if !is_rodata_load(name, false) {
        return None;
    }
    let address = try_address(arguments)?;
    let size = if bits == 1 { 1 } else { bits / 8 };
    let bytes = read_mem(memory, address, size)?;
    let value: ConstValue = match bits {
        1 => ConstValue::Bool(bytes[0] != 0),
        8 => {
            if signedness == Signedness::Signed {
                ConstValue::I8(bytes[0] as i8)
            } else {
                ConstValue::U8(bytes[0])
            }
        }
        16 => {
            if signedness == Signedness::Signed {
                ConstValue::I16(i16::from_le_bytes(bytes[..2].try_into().ok()?))
            } else {
                ConstValue::U16(u16::from_le_bytes(bytes[..2].try_into().ok()?))
            }
        }
        _ => {
            if signedness == Signedness::Signed {
                ConstValue::I32(i32::from_le_bytes(bytes[..4].try_into().ok()?))
            } else {
                ConstValue::U32(u32::from_le_bytes(bytes[..4].try_into().ok()?))
            }
        }
    };
    Some(const_expr(
        value,
        int_ty(bits, signedness, &expression.evidence),
        expression.evidence.clone(),
    ))
}

fn try_address(arguments: &[SemanticExpression]) -> Option<u64> {
    if arguments.is_empty() {
        return None;
    }
    let page = try_constant(&arguments[0])?;
    if arguments.len() == 1 {
        return Some(page);
    }
    let offset = try_constant(&arguments[1])?;
    Some(page.wrapping_add(offset))
}

/// <summary>
/// `load.unknown(页, (cond ? 1 : 0) << 2)` 或 `load.unknown((cond ? offT : offF) + 页)`
/// 是相邻两颗只读段浮点的二选一，源码就是 `cond ? b : a`。
/// </summary>
fn try_conditional_rodata(
    load: &Arc<SemanticExpression>,
    memory: &dyn IConstantMemoryReader,
    definitions: Option<&Definitions>,
) -> Option<Arc<SemanticExpression>> {
    if let Some(from_select) = try_select_offset_rodata(load, memory, definitions) {
        return Some(from_select);
    }
    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
        return None;
    };

    let (page, condition, stride): (u64, Arc<SemanticExpression>, i32) = if arguments.len() >= 2
        && let Some(page2) = try_address_constant(&arguments[0], definitions, 0)
        && let Some((condition, stride)) = try_scaled_condition(&arguments[1], definitions)
    {
        (page2, condition, stride)
    } else if arguments.len() == 1
        && let peeled = peel_conversions(&deref_if_local(&wrap(&arguments[0]), definitions))
        && let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        && operator.as_ref() == "+"
    {
        let left_snapshot = left.clone();
        let right_snapshot = right.clone();
        if let Some(base_l) = try_address_constant(&left_snapshot, definitions, 0)
            && base_l != 0
            && let Some((condition, stride)) = try_scaled_condition(&right_snapshot, definitions)
        {
            (base_l, condition, stride)
        } else if let Some(base_r) = try_address_constant(&right_snapshot, definitions, 0)
            && base_r != 0
            && let Some((condition, stride)) = try_scaled_condition(&left_snapshot, definitions)
        {
            (base_r, condition, stride)
        } else {
            return None;
        }
    } else {
        return None;
    };

    let bytes = read_mem(memory, page, stride * 2)?;
    let typed = is_float_typed(load);
    let (low, high): (Arc<SemanticExpression>, Arc<SemanticExpression>) = if stride == 4 {
        let low_value = if typed {
            try_typed_float_bytes(&bytes[..4])
        } else {
            try_nice_float_bytes(&bytes[..4])
        }?;
        let high_value = if typed {
            try_typed_float_bytes(&bytes[4..8])
        } else {
            try_nice_float_bytes(&bytes[4..8])
        }?;
        let ty = float_ty(32, &load.evidence);
        (
            const_expr(
                ConstValue::F32(low_value),
                ty.clone(),
                load.evidence.clone(),
            ),
            const_expr(ConstValue::F32(high_value), ty, load.evidence.clone()),
        )
    } else {
        let low_value = try_nice_double_bytes(&bytes[..8])?;
        let high_value = try_nice_double_bytes(&bytes[8..16])?;
        let ty = float_ty(64, &load.evidence);
        (
            const_expr(
                ConstValue::F64(low_value),
                ty.clone(),
                load.evidence.clone(),
            ),
            const_expr(ConstValue::F64(high_value), ty, load.evidence.clone()),
        )
    };
    let result_ty = low.ty.clone();
    Some(intrinsic_expr(
        "ssa.select",
        &[condition, high, low],
        result_ty,
        load.evidence.clone(),
    ))
}

fn try_select_offset_rodata(
    load: &Arc<SemanticExpression>,
    memory: &dyn IConstantMemoryReader,
    definitions: Option<&Definitions>,
) -> Option<Arc<SemanticExpression>> {
    fn select_parts(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    )> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
            return None;
        }
        Some((
            wrap(&arguments[0]),
            wrap(&arguments[1]),
            wrap(&arguments[2]),
        ))
    }

    let SemanticExpressionKind::RuntimeIntrinsic {
        arguments,
        access_width,
        ..
    } = &load.kind
    else {
        return None;
    };

    let (condition, addr_true, addr_false): (Arc<SemanticExpression>, u64, u64) = if arguments.len()
        == 1
    {
        let arg = peel_conversions(&deref_if_local(&wrap(&arguments[0]), definitions));
        if let Some((c0, t0, f0)) = select_parts(&arg)
            && let Some(at0) = try_address_constant(&t0, definitions, 0)
            && let Some(af0) = try_address_constant(&f0, definitions, 0)
        {
            (c0, at0, af0)
        } else if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &arg.kind
            && operator.as_ref() == "+"
        {
            let left_snapshot = left.clone();
            let right_snapshot = right.clone();
            if let Some(base_r) = try_address_constant(&right_snapshot, definitions, 0)
                && let left_select = peel_conversions(&deref_if_local(&left_snapshot, definitions))
                && let Some((cl, tl, fl)) = select_parts(&left_select)
                && let Some(otl) = try_address_constant(&tl, definitions, 0)
                && let Some(ofl) = try_address_constant(&fl, definitions, 0)
            {
                (cl, base_r.wrapping_add(otl), base_r.wrapping_add(ofl))
            } else if let Some(base_l) = try_address_constant(&left_snapshot, definitions, 0)
                && let right_select =
                    peel_conversions(&deref_if_local(&right_snapshot, definitions))
                && let Some((cr, tr, fr)) = select_parts(&right_select)
                && let Some(otr) = try_address_constant(&tr, definitions, 0)
                && let Some(ofr) = try_address_constant(&fr, definitions, 0)
            {
                (cr, base_l.wrapping_add(otr), base_l.wrapping_add(ofr))
            } else {
                return None;
            }
        } else {
            return None;
        }
    } else if arguments.len() == 2
        && let Some(page) = try_address_constant(&arguments[0], definitions, 0)
        && let second_select = peel_conversions(&deref_if_local(&wrap(&arguments[1]), definitions))
        && let Some((c2, t2, f2)) = select_parts(&second_select)
        && let Some(ot2) = try_address_constant(&t2, definitions, 0)
        && let Some(of2) = try_address_constant(&f2, definitions, 0)
    {
        (c2, page.wrapping_add(ot2), page.wrapping_add(of2))
    } else {
        return None;
    };

    let stride = if *access_width == 8 || matches!(load.ty, TypeConstraint::Float { width: 64, .. })
    {
        8
    } else {
        4
    };
    if !memory.is_read_only(addr_true, stride) || !memory.is_read_only(addr_false, stride) {
        return None;
    }
    let true_bytes = read_mem(memory, addr_true, stride)?;
    let false_bytes = read_mem(memory, addr_false, stride)?;

    let typed = is_float_typed(load);
    if stride == 4 {
        let tv = if typed {
            try_typed_float_bytes(&true_bytes[..4])
        } else {
            try_nice_float_bytes(&true_bytes[..4])
        }?;
        let fv = if typed {
            try_typed_float_bytes(&false_bytes[..4])
        } else {
            try_nice_float_bytes(&false_bytes[..4])
        }?;
        let ty = float_ty(32, &load.evidence);
        return Some(intrinsic_expr(
            "ssa.select",
            &[
                condition,
                const_expr(ConstValue::F32(tv), ty.clone(), load.evidence.clone()),
                const_expr(ConstValue::F32(fv), ty.clone(), load.evidence.clone()),
            ],
            ty,
            load.evidence.clone(),
        ));
    }

    fn read_double(span: &[u8], typed: bool) -> Option<f64> {
        if let Some(nice) = try_nice_double_bytes(span) {
            return Some(nice);
        }
        if !typed {
            return None;
        }
        let raw = f64::from_le_bytes(span[..8].try_into().ok()?);
        raw.is_finite().then_some(raw)
    }
    let td = read_double(&true_bytes[..8], typed)?;
    let fd = read_double(&false_bytes[..8], typed)?;
    let double_type = float_ty(64, &load.evidence);
    Some(intrinsic_expr(
        "ssa.select",
        &[
            condition,
            const_expr(
                ConstValue::F64(td),
                double_type.clone(),
                load.evidence.clone(),
            ),
            const_expr(
                ConstValue::F64(fd),
                double_type.clone(),
                load.evidence.clone(),
            ),
        ],
        double_type,
        load.evidence.clone(),
    ))
}

fn try_address_constant(
    expression: &SemanticExpression,
    definitions: Option<&Definitions>,
    depth: i32,
) -> Option<u64> {
    if depth > 8 {
        return None;
    }
    let wrapped = wrap(expression);
    let derefed = deref_if_local(&wrapped, definitions);
    let current = peel_conversions(&derefed);
    if let Some(value) = try_constant(&current) {
        return Some(value);
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
        && matches!(operator.as_ref(), "+" | "-")
        && let Some(a) = try_address_constant(left, definitions, depth + 1)
        && let Some(b) = try_address_constant(right, definitions, depth + 1)
    {
        return Some(if operator.as_ref() == "+" {
            a.wrapping_add(b)
        } else {
            a.wrapping_sub(b)
        });
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
        && name.as_ref() == "ptr.add"
        && arguments.len() == 2
        && let Some(pb) = try_address_constant(&arguments[0], definitions, depth + 1)
        && let Some(po) = try_address_constant(&arguments[1], definitions, depth + 1)
    {
        return Some(pb.wrapping_add(po));
    }
    None
}

fn try_scaled_condition(
    expression: &SemanticExpression,
    definitions: Option<&Definitions>,
) -> Option<(Arc<SemanticExpression>, i32)> {
    let wrapped = wrap(expression);
    let derefed = deref_if_local(&wrapped, definitions);
    let expression = peel_conversions(&derefed);
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && operator.as_ref() == "<<"
        && let Some(amount) = SemanticConstants::try_int64(right)
        && matches!(amount, 2 | 3)
        && let Some(condition) = try_extract_select_condition(left, definitions)
    {
        return Some((condition, if amount == 2 { 4 } else { 8 }));
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && matches!(operator.as_ref(), "*" | "*i")
    {
        if let Some(right_value) = SemanticConstants::try_int64(right)
            && matches!(right_value, 4 | 8)
            && let Some(condition) = try_extract_select_condition(left, definitions)
        {
            return Some((condition, right_value as i32));
        }
        if let Some(left_value) = SemanticConstants::try_int64(left)
            && matches!(left_value, 4 | 8)
            && let Some(condition) = try_extract_select_condition(right, definitions)
        {
            return Some((condition, left_value as i32));
        }
    }
    None
}

fn try_extract_select_condition(
    expression: &SemanticExpression,
    definitions: Option<&Definitions>,
) -> Option<Arc<SemanticExpression>> {
    let wrapped = wrap(expression);
    let derefed = deref_if_local(&wrapped, definitions);
    let current = peel_conversions(&derefed);
    if is_select_condition(&current) {
        return Some(current);
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
        && matches!(name.as_ref(), "ssa.select" | "cselect")
        && arguments.len() == 3
        && let Some(t_val) = try_address_constant(&arguments[1], definitions, 0)
        && let Some(f_val) = try_address_constant(&arguments[2], definitions, 0)
    {
        if t_val == 1 && f_val == 0 {
            return Some(wrap(&arguments[0]));
        }
        if t_val == 0 && f_val == 1 {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("!"),
                    operand: wrap(&arguments[0]),
                },
                ty: int_ty(1, Signedness::Unsigned, &current.evidence),
                evidence: current.evidence.clone(),
            }));
        }
    }
    None
}

fn is_select_condition(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. }
        if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=" | "==" | "!=" | "compare.f"))
        || matches!(expression.ty, TypeConstraint::Integer { width: 1, .. })
        || matches!(&expression.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!")
}

fn try_constant(expression: &SemanticExpression) -> Option<u64> {
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return None;
    };
    match value {
        ConstValue::U64(unsigned) => Some(*unsigned),
        ConstValue::I64(signed) if *signed >= 0 => Some(*signed as u64),
        ConstValue::U32(unsigned) => Some(*unsigned as u64),
        ConstValue::I32(signed) if *signed >= 0 => Some(*signed as u64),
        ConstValue::I8(signed) if *signed >= 0 => Some(*signed as u64),
        ConstValue::I16(signed) if *signed >= 0 => Some(*signed as u64),
        ConstValue::U8(unsigned) => Some(*unsigned as u64),
        ConstValue::U16(unsigned) => Some(*unsigned as u64),
        ConstValue::Char(ch) => Some(*ch as u64),
        ConstValue::Bool(flag) => Some(*flag as u64),
        ConstValue::F32(number) => float_to_u64(*number as f64),
        ConstValue::F64(number) => float_to_u64(*number),
        _ => None,
    }
}

fn float_to_u64(number: f64) -> Option<u64> {
    if !number.is_finite() {
        return None;
    }
    // C# Convert.ToUInt64(double)：四舍五入到最近偶数（roundTiesEven）。
    let rounded = number.round_ties_even();
    if rounded < 0.0 || rounded > u64::MAX as f64 {
        return None;
    }
    Some(rounded as u64)
}

/// <summary>
/// 只收「源码里会写成小数或短整数」的浮点：`0.15`、`10`、`-10.6`。
/// 另外认一组编译器/BCL 会写进 rodata 的角常量（π、Deg2Rad）。
/// 非规约数和 NaN 更像整数或哨兵，不碰；±Inf 是源码里的 `float.PositiveInfinity` / `float.NegativeInfinity`。
/// </summary>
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
    // MaxValue 超出下面的幅度门，但位型是编译器写出来的哨兵，不是指针。
    if is_well_known_float(value) {
        return Some(value);
    }
    let magnitude = value.abs();
    if magnitude < 1e-8 || magnitude > 1e7 {
        return None;
    }
    // 用最短往返有效数字上限（<= 6 位）兜底。
    if significant_digits(&format!("{value}")) <= LITERAL_DIGITS {
        return Some(value);
    }
    (is_well_known_float(value) || is_simple_ratio_f32(value)).then_some(value)
}

fn try_nice_float_bytes(bytes: &[u8]) -> Option<f32> {
    if bytes.len() < 4 {
        return None;
    }
    try_nice_float(u32::from_le_bytes(bytes[..4].try_into().ok()?))
}

/// <summary>
/// 提升已经按 `ldr s` 定成 float 时，rodata 上任意有限值都是源码字面量。
/// </summary>
fn try_typed_float(bits: u32) -> Option<f32> {
    let value = f32::from_bits(bits);
    value.is_finite().then_some(value)
}

fn try_typed_float_bytes(bytes: &[u8]) -> Option<f32> {
    if bytes.len() < 4 {
        return None;
    }
    try_typed_float(u32::from_le_bytes(bytes[..4].try_into().ok()?))
}

/// <summary>
/// `ldr s` 从不可写段读 4 字节进浮点寄存器：那就是一个 float 字面量。
/// </summary>
fn is_read_only_single(
    load: &Arc<SemanticExpression>,
    address: u64,
    memory: &dyn IConstantMemoryReader,
) -> bool {
    matches!(
        &load.kind,
        SemanticExpressionKind::RuntimeIntrinsic {
            access_width: 4,
            ..
        }
    ) && matches!(load.ty, TypeConstraint::Float { .. })
        && memory.is_read_only(address, 4)
}

fn is_float_typed(expression: &SemanticExpression) -> bool {
    matches!(expression.ty, TypeConstraint::Float { width: 32, .. })
        || matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Single")
}

fn try_short_literal(bytes: &[u8], evidence: &EvidenceSet) -> Option<Arc<SemanticExpression>> {
    let bits = u64::from_le_bytes(bytes[..8].try_into().ok()?);
    let value = f64::from_bits(bits);
    if !matches!((bits >> 52) & 0x7FF, 0 | 0x7FF)
        && significant_digits(&format_float64_round_trip(value)) <= LITERAL_DIGITS
    {
        return Some(const_expr(
            ConstValue::F64(value),
            float_ty(64, evidence),
            evidence.clone(),
        ));
    }
    try_literal_pair(bytes, evidence, Some(short_float_lane))
}

fn short_float_lane(bits: u32, evidence: &EvidenceSet) -> Option<Arc<SemanticExpression>> {
    if bits == 0 {
        return decode_lane(bits, evidence);
    }
    // 拒绝非规约数（exponent == 0）与 NaN/Inf。
    let exponent = (bits >> 23) & 0xFF;
    if exponent == 0 || exponent == 0xFF {
        return None;
    }
    let value = f32::from_bits(bits);
    (value.is_finite() && significant_digits(&format!("{value}")) <= LITERAL_DIGITS).then(|| {
        const_expr(
            ConstValue::F32(value),
            float_ty(32, evidence),
            evidence.clone(),
        )
    })
}

/// <summary>8 字节按 double 读：规约的有限值、最短往返写法不超过 LITERAL_DIGITS 位时给出它和位数。</summary>
fn short_double_digits(bytes: &[u8]) -> Option<(f64, usize)> {
    let bits = u64::from_le_bytes(bytes[..8].try_into().ok()?);
    if matches!((bits >> 52) & 0x7FF, 0 | 0x7FF) {
        return None;
    }
    let value = f64::from_bits(bits);
    let digits = significant_digits(&format_float64_round_trip(value));
    (digits <= LITERAL_DIGITS).then_some((value, digits))
}

/// <summary>`TryLiteralPair` 拆出的两格的最短十进制写法位数之和（0 算 1 位）。</summary>
fn pair_digits(pair: &SemanticExpression) -> usize {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &pair.kind
    else {
        return usize::MAX;
    };
    if name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
        return usize::MAX;
    }
    let inner = &arguments[0];
    let low = &arguments[2];
    let SemanticExpressionKind::RuntimeIntrinsic {
        name: inner_name,
        arguments: inner_arguments,
        ..
    } = &inner.kind
    else {
        return usize::MAX;
    };
    if inner_name.as_ref() != "insert.compound_part" || inner_arguments.len() != 3 {
        return usize::MAX;
    }
    let low_lane = &inner_arguments[2];
    let high_lane = &arguments[2];
    // low 参数仅为对齐 C# 解构顺序；位数取内层低格与外层高格。
    let _ = low;
    lane_digits(low_lane) + lane_digits(high_lane)
}

fn lane_digits(lane: &SemanticExpression) -> usize {
    if let SemanticExpressionKind::Constant {
        value: ConstValue::F32(single),
        ..
    } = &lane.kind
    {
        return significant_digits(&format!("{single}")).max(1);
    }
    if let Some(integer) = SemanticConstants::try_int64(lane) {
        return significant_digits(&integer.to_string()).max(1);
    }
    usize::MAX / 4
}

/// <summary>最短往返写法（`"4E-12"`、`"0.0001"`、`"1000"`）里去掉首尾 0 之后的数字个数。</summary>
fn significant_digits(text: &str) -> usize {
    let mantissa = text
        .split(['E', 'e'])
        .next()
        .unwrap_or(text)
        .trim_start_matches(['-', '+'])
        .replace('.', "");
    mantissa.trim_matches('0').len()
}

fn format_float64_round_trip(value: f64) -> String {
    // C# "R" 格式与 Rust Display 同为最短往返十进制；Rust 不用指数记法，
    // 但 SignificantDigits 只数有效数字，展开形式与指数形式计数一致。
    format!("{value}")
}

/// <summary>
/// `ldr d` 的两格都是源码字面量：float，或不大的整数（枚举、计数）。
/// 全 0 留给后面的清零，不拆成两个 `0`。
/// </summary>
fn try_literal_pair(
    bytes: &[u8],
    evidence: &EvidenceSet,
    decode: Option<fn(u32, &EvidenceSet) -> Option<Arc<SemanticExpression>>>,
) -> Option<Arc<SemanticExpression>> {
    if bytes.len() < 8 {
        return None;
    }
    let decode_lane_fn = decode.unwrap_or(decode_lane);
    let mut low = decode_lane_fn(u32::from_le_bytes(bytes[..4].try_into().ok()?), evidence)?;
    let mut high = decode_lane_fn(u32::from_le_bytes(bytes[4..8].try_into().ok()?), evidence)?;
    if is_zero_constant(&low) && is_zero_constant(&high) {
        return None;
    }
    if is_zero_constant(&low) && matches!(high.ty, TypeConstraint::Float { .. }) {
        low = const_expr(ConstValue::F32(0.0), high.ty.clone(), evidence.clone());
    } else if is_zero_constant(&high) && matches!(low.ty, TypeConstraint::Float { .. }) {
        high = const_expr(ConstValue::F32(0.0), low.ty.clone(), evidence.clone());
    } else if is_zero_constant(&low) {
        low = const_expr(
            ConstValue::I32(0),
            int_ty(32, Signedness::Signed, evidence),
            evidence.clone(),
        );
    } else if is_zero_constant(&high) {
        high = const_expr(
            ConstValue::I32(0),
            int_ty(32, Signedness::Signed, evidence),
            evidence.clone(),
        );
    }

    let lane_type = int_ty(32, Signedness::Signed, evidence);
    let inner = intrinsic_expr(
        "insert.compound_part",
        &[
            const_expr(ConstValue::I64(0), lane_type.clone(), evidence.clone()),
            const_expr(ConstValue::I64(0), lane_type.clone(), evidence.clone()),
            low,
        ],
        float_ty(64, evidence),
        evidence.clone(),
    );
    Some(intrinsic_expr(
        "insert.compound_part",
        &[
            inner,
            const_expr(ConstValue::I64(1), lane_type, evidence.clone()),
            high,
        ],
        float_ty(64, evidence),
        evidence.clone(),
    ))
}

fn decode_lane(bits: u32, evidence: &EvidenceSet) -> Option<Arc<SemanticExpression>> {
    if bits == 0 {
        return Some(const_expr(
            ConstValue::I64(0),
            int_ty(64, Signedness::Signed, evidence),
            evidence.clone(),
        ));
    }
    if let Some(literal) = try_nice_float(bits) {
        return Some(const_expr(
            ConstValue::F32(literal),
            float_ty(32, evidence),
            evidence.clone(),
        ));
    }
    let signed = bits as i32;
    (-1_000_000..=1_000_000)
        .contains(&(signed as i64))
        .then(|| {
            const_expr(
                ConstValue::I32(signed),
                int_ty(32, Signedness::Signed, evidence),
                evidence.clone(),
            )
        })
}

fn is_zero_constant(expression: &SemanticExpression) -> bool {
    matches!(expression.kind, SemanticExpressionKind::Constant { .. })
        && SemanticConstants::try_int64(expression) == Some(0)
}

/// <summary>
/// 与 `TryNiceFloat` 同一套「源码里会写成小数或短整数」的启发式，用于 rodata 上的 `double`。
/// </summary>
fn try_nice_double(bits: u64) -> Option<f64> {
    let exponent = ((bits >> 52) & 0x7FF) as i32;
    if exponent == 0 || exponent == 0x7FF {
        return None;
    }
    let value = f64::from_bits(bits);
    if !value.is_finite() {
        return None;
    }
    let magnitude = value.abs();
    if magnitude < 1e-9 || magnitude > 1e12 {
        return None;
    }
    if significant_digits(&format_float64_round_trip(value)) <= LITERAL_DIGITS {
        return Some(value);
    }
    (is_well_known_double(value) || is_simple_ratio_f64(value)).then_some(value)
}

fn try_nice_double_bytes(bytes: &[u8]) -> Option<f64> {
    if bytes.len() < 8 {
        return None;
    }
    try_nice_double(u64::from_le_bytes(bytes[..8].try_into().ok()?))
}

/// <summary>
/// C# / Unity 会写进常量表的角常量：π、π/2、2π，以及度↔弧度。只认几个 ULP 以内。
/// </summary>
fn well_known_floats() -> Vec<f32> {
    let pi = std::f64::consts::PI;
    let sqrt2 = 2.0f64.sqrt();
    vec![
        (pi as f32),
        (-pi as f32),
        ((pi / 2.0) as f32),
        ((-pi / 2.0) as f32),
        ((pi * 1.5) as f32),
        ((-pi * 1.5) as f32),
        ((pi * 2.0) as f32),
        ((-pi * 2.0) as f32),
        ((pi / 180.0) as f32),
        ((180.0 / pi) as f32),
        // Roslyn 会把 Mathf.Sqrt(2f) 折进 rodata。
        ((sqrt2 - 1.0) as f32),
        (sqrt2 as f32),
        ((sqrt2 / 2.0) as f32),
        ((4.0 * (sqrt2 - 1.0) / 3.0) as f32),
        f32::MAX,
        1e-5,
        1e-6,
        1e-7,
    ]
}

fn well_known_doubles() -> Vec<f64> {
    let pi = std::f64::consts::PI;
    vec![
        pi,
        -pi,
        pi / 2.0,
        -pi / 2.0,
        pi * 1.5,
        -pi * 1.5,
        pi * 2.0,
        -pi * 2.0,
        pi / 180.0,
        180.0 / pi,
    ]
}

#[allow(dead_code)]
fn is_short_decimal(value: f32, scale: f32) -> bool {
    let scaled = value * scale;
    (scaled - scaled.round()).abs() < 0.05
}

/// <summary>
/// C# / il2cpp 常把 `1/30f`、`1/60f`、`1/255f` 这类单位分数放进 rodata。
/// </summary>
fn is_simple_ratio_f32(value: f32) -> bool {
    let bits = value.to_bits() as i32;
    simple_ratios().iter().any(|(numerator, denominator)| {
        same_float_bits(bits, *numerator as f32 / *denominator as f32)
            || same_float_bits(bits, -(*numerator as f32) / *denominator as f32)
    })
}

fn is_simple_ratio_f64(value: f64) -> bool {
    let bits = value.to_bits() as i64;
    simple_ratios().iter().any(|(numerator, denominator)| {
        same_double_bits(bits, *numerator as f64 / *denominator as f64)
            || same_double_bits(bits, -(*numerator as f64) / *denominator as f64)
    })
}

fn simple_ratios() -> Vec<(i32, i32)> {
    let mut out = Vec::new();
    for denominator in 2..=360 {
        for numerator in 1..=16 {
            out.push((numerator, denominator));
        }
    }
    for denominator in [512, 1000, 1024] {
        for numerator in 1..=16 {
            out.push((numerator, denominator));
        }
    }
    out
}

/// <summary>
/// 比较 IEEE 位型时不能用 `Math.Abs(long)`：差正好是 `long.MinValue` 时会溢出。
/// </summary>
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

fn same_float_bits(bits: i32, candidate: f32) -> bool {
    bits_near(bits as i64, candidate.to_bits() as i32 as i64, 1)
}

fn same_double_bits(bits: i64, candidate: f64) -> bool {
    bits_near(bits, candidate.to_bits() as i64, 1)
}

fn is_well_known_float(value: f32) -> bool {
    let bits = value.to_bits() as i32 as i64;
    well_known_floats().iter().any(|known| {
        bits_near(bits, known.to_bits() as i32 as i64, 2)
            || bits_near(bits, (-known).to_bits() as i32 as i64, 2)
    })
}

/// <summary>
/// Unity `Mathf.Deg2Rad` / 编译器的 `π/180`。
/// </summary>
fn is_degree_radian_f32(value: f32) -> bool {
    let bits = value.to_bits() as i32 as i64;
    let known = ((std::f64::consts::PI / 180.0) as f32).to_bits() as i32 as i64;
    bits_near(bits, known, 2)
}

fn is_degree_radian_f64(value: f64) -> bool {
    let bits = value.to_bits() as i64;
    let known = (std::f64::consts::PI / 180.0).to_bits() as i64;
    bits_near(bits, known, 2)
}

fn is_degree_radian_value(value: &ConstValue) -> bool {
    match value {
        ConstValue::F32(number) => is_degree_radian_f32(*number),
        ConstValue::F64(number) => is_degree_radian_f64(*number),
        _ => try_integer_bits(value).is_some_and(|bits| is_degree_radian_f32(f32::from_bits(bits))),
    }
}

/// <summary>
/// Unity `Mathf.Rad2Deg` / 编译器的 `180/π`。
/// </summary>
fn is_radian_degree_f32(value: f32) -> bool {
    let bits = value.to_bits() as i32 as i64;
    let known = ((180.0 / std::f64::consts::PI) as f32).to_bits() as i32 as i64;
    bits_near(bits, known, 2)
}

fn is_radian_degree_f64(value: f64) -> bool {
    let bits = value.to_bits() as i64;
    let known = (180.0 / std::f64::consts::PI).to_bits() as i64;
    bits_near(bits, known, 2)
}

fn is_radian_degree_value(value: &ConstValue) -> bool {
    match value {
        ConstValue::F32(number) => is_radian_degree_f32(*number),
        ConstValue::F64(number) => is_radian_degree_f64(*number),
        _ => try_integer_bits(value).is_some_and(|bits| is_radian_degree_f32(f32::from_bits(bits))),
    }
}

fn is_well_known_double(value: f64) -> bool {
    let bits = value.to_bits() as i64;
    well_known_doubles().iter().any(|known| {
        bits_near(bits, known.to_bits() as i64, 2) || bits_near(bits, (-known).to_bits() as i64, 2)
    })
}
