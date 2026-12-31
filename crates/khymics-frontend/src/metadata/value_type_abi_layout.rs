//! Port of `Khymics.Decompiler/Metadata/ValueTypeAbiLayout.cs`.
//!
//! 从 `FactDb` 的类型/字段事实算出值类型在 AAPCS64 下的传递形状。
//!
//! 关键是「同构浮点聚合（HFA）」：一个只由同一种浮点（全 `float` 或全 `double`）、
//! 递归展开后总数 ≤4 的值类型，按 ABI 走 `v0..v3` 而不是通用寄存器或指针——Unity 的
//! `Vector2/3/4`、`Color`、`Quaternion` 全是这一类。少了这一步，签名里的它们会被
//! 当成 `Pointer`，参数/返回的寄存器族整个错位。
//!
//! 判定完全基于字段事实，不靠猜：字段的类型 kind（`Il2CppTypeEnum`）直接给出是不是浮点、
//! 是不是需要继续展开的值类型；`static`/`const` 字段没有实例存储，按 ABI 不计入布局。
//! 任一字段事实缺失（偏移、类型模型查不到）就返回 `None`——宁可保持既有行为，也不产出一个
//! 依据不全的分类。

use crate::disasm::aapcs64_models::{Aapcs64Type, Aapcs64TypeKind};

use super::fact_db::FactDb;
use super::fact_models::{TypeDefinition, TypeModel};

// Il2CppTypeEnum：与 FactDbSemanticAdapters 的类型解析用的是同一套编码。
const BOOLEAN_KIND: i32 = 0x02;
const CHAR_KIND: i32 = 0x03;
const INT8_KIND: i32 = 0x04;
const UINT8_KIND: i32 = 0x05;
const INT16_KIND: i32 = 0x06;
const UINT16_KIND: i32 = 0x07;
const INT32_KIND: i32 = 0x08;
const UINT32_KIND: i32 = 0x09;
const INT64_KIND: i32 = 0x0A;
const UINT64_KIND: i32 = 0x0B;
const FLOAT32_KIND: i32 = 0x0C;
const FLOAT64_KIND: i32 = 0x0D;
const STRING_KIND: i32 = 0x0E;
const POINTER_KIND: i32 = 0x0F;
const BY_REF_KIND: i32 = 0x10;
const VALUE_TYPE_KIND: i32 = 0x11;
const CLASS_KIND: i32 = 0x12;
const ARRAY_KIND: i32 = 0x14;
const INTPTR_KIND: i32 = 0x18;
const UINTPTR_KIND: i32 = 0x19;
const OBJECT_KIND: i32 = 0x1C;
const SZ_ARRAY_KIND: i32 = 0x1D;
const GENERIC_PARAMETER_VAR_KIND: i32 = 0x13;
const GENERIC_PARAMETER_MVAR_KIND: i32 = 0x1E;
const GENERIC_INSTANCE_KIND: i32 = 0x15;
const TYPED_REFERENCE_KIND: i32 = 0x16;
const C_MOD_REQD_KIND: i32 = 0x1F;
const C_MOD_OPT_KIND: i32 = 0x20;

/// `Il2CppObject` 是 klass+monitor 两个指针。metadata 的 `instance_size` 对值类型
/// 是装箱体积，未装箱要减掉头：AAPCS64 是 16，AAPCS32 是 8。
const ARM64_OBJECT_HEADER: i32 = 16;

fn pointer_size() -> i32 {
    if crate::disasm::call_abi::is_arm32() {
        4
    } else {
        8
    }
}

fn object_header_size() -> i32 {
    2 * pointer_size()
}

// FieldAttributes：static 与 literal 的字段不占实例布局，运行时也是按字段类型的 attrs 判的。
const FIELD_ATTRIBUTE_STATIC: i32 = 0x10;
const FIELD_ATTRIBUTE_LITERAL: i32 = 0x40;

const MAXIMUM_DEPTH: i32 = 8;
const MAXIMUM_HFA_ELEMENTS: i32 = 4;

/// `ValueTypeAbiLayout`。C# 是静态类；Rust 侧以关联函数镜像，并提供同名自由函数
/// 供 `khymics-passes` 按 NOTE 直接引用（`classify_homogeneous_float_aggregate(facts, ..)`）。
pub struct ValueTypeAbiLayout;

impl ValueTypeAbiLayout {
    /// 若该值类型是 HFA，返回对应的 `Aapcs64Type`（`float32×n` 或
    /// `float64×n`，1≤n≤4）；否则返回 `None`（含事实不全、混合类型、超过 4 个成员、
    /// 重叠 union / 显式空洞 / 尾部填充 / 空嵌套结构体）。
    pub fn classify_homogeneous_float_aggregate(
        facts: &FactDb,
        type_definition_index: i32,
        generic_arguments: &[i32],
    ) -> Option<Aapcs64Type> {
        classify_homogeneous_float_aggregate(facts, type_definition_index, generic_arguments)
    }

    /// 非 HFA 值类型若能由字段种类算出顺序布局且总宽 ≤8，按 AAPCS64 走 `x0`。
    /// 枚举（单个整数实例字段）、单引用包装结构、两个 int 的结构都落在这里。
    /// 算不出宽度（泛型实例、缺字段事实、超过 8 字节要 x0+x1）就返回 `None`，
    /// 调用方必须保持 Unknown，不得把 Pointer 兜底当成验收。
    pub fn try_classify_general_register_return(
        facts: &FactDb,
        type_definition_index: i32,
    ) -> Option<Aapcs64Type> {
        try_classify_general_register_return(facts, type_definition_index)
    }

    /// 值类型返回的完整已验收布局：HFA、≤8 字节走通用寄存器，9–16 字节按 AAPCS64
    /// 结果规则 C.14 走 `x0`+`x1`（两个 8 字节 lane），>16 字节走 sret（x8）。
    /// 后两种都记成 Aggregate，靠 Size 区分；libil2cpp 2020–6000 生成的 C++ 值类型
    /// 一律按这套 ABI 传递。
    pub fn try_classify_managed_value_return(
        facts: &FactDb,
        type_definition_index: i32,
    ) -> Option<Aapcs64Type> {
        try_classify_managed_value_return(facts, type_definition_index)
    }

    /// 已按实参重算的未装箱体积直接套 AAPCS64 返回规则。
    pub fn from_unboxed_size(size: i32, alignment: Option<i32>) -> Option<Aapcs64Type> {
        from_unboxed_size(size, alignment)
    }

    /// 引用共享泛型代码里的值类型形参布局：所有开放类型形参 `VAR`/`MVAR` 均为 8 字节
    /// 引用指针（`Il2CppObject*`），具体泛型实参按其实参类型计量。
    pub fn try_classify_reference_shared_value(
        facts: &FactDb,
        type_definition_index: i32,
        generic_arguments: &[i32],
    ) -> Option<Aapcs64Type> {
        try_classify_reference_shared_value(facts, type_definition_index, generic_arguments)
    }

    /// 非 HFA/HVA、9–16 字节：返回值摊在 `x0` 与 `x1` 两个 lane 上。
    pub fn is_two_register_aggregate(ty: Option<&Aapcs64Type>) -> bool {
        is_two_register_aggregate(ty)
    }

    /// 非 HFA/HVA、大于 16 字节：AAPCS64 间接结果，调用方在入口 `x8` 传入结果槽。
    /// 4 个 `double` 的 HFA（32B）与 2–4 个 Vector128 的 HVA（32–64B）均走 `v0–v3`，不是 sret。
    /// 2020–6000 的 libil2cpp 值类型返回都按这套分。
    pub fn is_indirect_structure_return(ty: Option<&Aapcs64Type>) -> bool {
        is_indirect_structure_return(ty)
    }

    /// 非 HFA、1–8 字节：整颗值在 `w0`/`x0`。Color32、TimeSpan、小 struct
    /// 都是这个形状；clang 用 `bfi`/`bfxil` 按字节拼进那一个寄存器。
    pub fn is_single_register_integer(ty: Option<&Aapcs64Type>) -> bool {
        is_single_register_integer(ty)
    }

    /// C# `internal static`：按字段种类做 sequential / explicit / InlineArray 布局，
    /// 返回精确 `(Size, Alignment)`。供同 crate 的 `instance_field_layout_binder`
    /// （并行移植中）以及 passes 接线使用。
    pub fn try_measure_sequential_layout(
        facts: &FactDb,
        type_definition_index: i32,
        depth: i32,
        generic_parameters_as_references: bool,
        generic_arguments: &[i32],
    ) -> Option<(i32, i32)> {
        try_measure_sequential_layout(
            facts,
            type_definition_index,
            depth,
            generic_parameters_as_references,
            generic_arguments,
        )
    }
}

/// 若该值类型是 HFA，返回对应的 `Aapcs64Type`（`float32×n` 或
/// `float64×n`，1≤n≤4）；否则返回 `None`（含事实不全、混合类型、超过 4 个成员、
/// 重叠 union / 显式空洞 / 尾部填充 / 空嵌套结构体）。
pub fn classify_homogeneous_float_aggregate(
    facts: &FactDb,
    type_definition_index: i32,
    generic_arguments: &[i32],
) -> Option<Aapcs64Type> {
    let mut components: Vec<i32> = Vec::new();
    let mut cursor: i32 = 0;
    if !collect_float_components(
        facts,
        type_definition_index,
        &mut components,
        &mut cursor,
        0,
        generic_arguments,
    ) || !(1..=MAXIMUM_HFA_ELEMENTS).contains(&(components.len() as i32))
    {
        return None;
    }

    let element_kind = components[0];
    if components.iter().any(|kind| *kind != element_kind) {
        return None;
    }

    let element_bytes: i32 = if element_kind == FLOAT64_KIND { 8 } else { 4 };
    let expected_bytes: i32 = components.len() as i32 * element_bytes;
    if cursor != expected_bytes {
        return None;
    }

    // 若非泛型值类型已知 metadata 装箱体积（含 [StructLayout(Size=...)] 尾部填充或 [StructLayout(Explicit)] union），
    // 必须与连续浮点元素总宽精确一致，否则按 AAPCS64 §4.3.5 不是 HFA。
    if generic_arguments.is_empty()
        && let Some(type_fact) = facts.types().get(&type_definition_index)
        && let Some(unboxed_size) = unboxed_size_from_boxed_instance(&type_fact.value)
        && unboxed_size != expected_bytes
    {
        return None;
    }

    Some(Aapcs64Type::hfa(
        if element_kind == FLOAT64_KIND {
            Aapcs64TypeKind::Float64
        } else {
            Aapcs64TypeKind::Float32
        },
        components.len() as i32,
    ))
}

/// 非 HFA 值类型若能由字段种类算出顺序布局且总宽 ≤8，按 AAPCS64 走 `x0`。
/// 枚举（单个整数实例字段）、单引用包装结构、两个 int 的结构都落在这里。
/// 算不出宽度（泛型实例、缺字段事实、超过 8 字节要 x0+x1）就返回 `None`，
/// 调用方必须保持 Unknown，不得把 Pointer 兜底当成验收。
pub fn try_classify_general_register_return(
    facts: &FactDb,
    type_definition_index: i32,
) -> Option<Aapcs64Type> {
    let size = try_measure_sequential_size(facts, type_definition_index, 0, false, &[])?;
    if !(1..=8).contains(&size) {
        return None;
    }

    Some(if size <= 4 {
        Aapcs64Type::int32()
    } else {
        Aapcs64Type::int64()
    })
}

/// 值类型返回的完整已验收布局：HFA、≤8 字节走通用寄存器，9–16 字节按 AAPCS64
/// 结果规则 C.14 走 `x0`+`x1`（两个 8 字节 lane），>16 字节走 sret（x8）。
/// 后两种都记成 Aggregate，靠 Size 区分；libil2cpp 2020–6000 生成的 C++ 值类型
/// 一律按这套 ABI 传递。
pub fn try_classify_managed_value_return(
    facts: &FactDb,
    type_definition_index: i32,
) -> Option<Aapcs64Type> {
    if let Some(hfa) = classify_homogeneous_float_aggregate(facts, type_definition_index, &[]) {
        return Some(hfa);
    }

    // metadata 的装箱 instance_size 含嵌套 GENERICINST 的真实体积；
    // 对齐必须优先取字段最大对齐而非按总字节数臆测（如 Vector3 为 12B/align 4，Color32 为 4B/align 1）。
    let measured_layout =
        try_measure_sequential_layout(facts, type_definition_index, 0, false, &[]);
    let (size, alignment) = if let Some(type_fact) = facts.types().get(&type_definition_index)
        && let Some(from_metadata) = unboxed_size_from_boxed_instance(&type_fact.value)
        && from_metadata >= 1
    {
        let alignment = measured_layout
            .map(|layout| layout.1)
            .unwrap_or_else(|| alignment_for(from_metadata));
        (from_metadata, alignment)
    } else if let Some(measured) = measured_layout.filter(|layout| layout.0 >= 1) {
        (measured.0, measured.1)
    } else {
        return None;
    };

    if size <= 4 {
        return Some(Aapcs64Type::int32());
    }

    if size <= 8 && !crate::disasm::call_abi::is_arm32() {
        return Some(Aapcs64Type::int64());
    }

    Some(Aapcs64Type::aggregate(size, alignment))
}

/// 已按实参重算的未装箱体积（`KeyValuePair<TKey,TValue>` 这类
/// GENERICINST）直接套 AAPCS64 返回规则。定义表字段还是 VAR 时
/// `try_classify_managed_value_return` 量不出来。
pub fn from_unboxed_size(size: i32, alignment: Option<i32>) -> Option<Aapcs64Type> {
    if size < 1 {
        return None;
    }

    if size <= 4 {
        return Some(Aapcs64Type::int32());
    }

    if size <= 8 && !crate::disasm::call_abi::is_arm32() {
        return Some(Aapcs64Type::int64());
    }

    let alignment = match alignment {
        Some(value) if value > 0 => value,
        _ => alignment_for(size),
    };
    Some(Aapcs64Type::aggregate(size, alignment))
}

/// 引用共享泛型代码（非完全共享 `__Il2CppFullySharedGenericType`）里的值类型形参布局：
/// 所有开放类型形参 `VAR`/`MVAR` 在编译出来的机器码里均为 8 字节引用指针（`Il2CppObject*`），
/// 具体泛型实参（如 `KeyValuePair<string, TInstance>` 的 `string`）按其实参类型计量。
/// 按此算出未装箱体积后，9–16 字节（如 `KeyValuePair<TKey, TValue>` = 16B）按 AAPCS64 占两个通用寄存器，
/// 避免被误当成 1 格指针导致后续形参与隐藏 `MethodInfo*` 整排错位。
pub fn try_classify_reference_shared_value(
    facts: &FactDb,
    type_definition_index: i32,
    generic_arguments: &[i32],
) -> Option<Aapcs64Type> {
    let size =
        try_measure_sequential_size(facts, type_definition_index, 0, true, generic_arguments)?;
    if size < 1 {
        return None;
    }

    from_unboxed_size(size, None)
}

/// 非 HFA/HVA、9–16 字节：返回值摊在 `x0` 与 `x1` 两个 lane 上（AAPCS32 是 5–8 字节）。
pub fn is_two_register_aggregate(ty: Option<&Aapcs64Type>) -> bool {
    match ty {
        Some(ty) => {
            if crate::disasm::call_abi::is_arm32() {
                ty.kind == Aapcs64TypeKind::Aggregate && (5..=8).contains(&ty.size)
            } else {
                ty.kind == Aapcs64TypeKind::Aggregate
                    && (9..=16).contains(&ty.size)
                    && !ty.is_homogeneous_aggregate()
            }
        }
        None => false,
    }
}

/// 非 HFA/HVA、大于 16 字节：AAPCS64 间接结果，调用方在入口 `x8` 传入结果槽。
/// 4 个 `double` 的 HFA（32B）与 2–4 个 Vector128 的 HVA（32–64B）均走 `v0–v3`，不是 sret。
/// 2020–6000 的 libil2cpp 值类型返回都按这套分。
pub fn is_indirect_structure_return(ty: Option<&Aapcs64Type>) -> bool {
    match ty {
        Some(ty) => {
            if crate::disasm::call_abi::is_arm32() {
                ty.kind == Aapcs64TypeKind::Aggregate && ty.size > 4
            } else {
                ty.kind == Aapcs64TypeKind::Aggregate
                    && ty.size > 16
                    && !ty.is_homogeneous_aggregate()
            }
        }
        None => false,
    }
}

/// 非 HFA、1–8 字节：整颗值在 `w0`/`x0`。Color32、TimeSpan、小 struct
/// 都是这个形状；clang 用 `bfi`/`bfxil` 按字节拼进那一个寄存器。
pub fn is_single_register_integer(ty: Option<&Aapcs64Type>) -> bool {
    match ty {
        Some(ty) => {
            let max = if crate::disasm::call_abi::is_arm32() { 4 } else { 8 };
            ty.kind == Aapcs64TypeKind::Integer && (1..=max).contains(&ty.size)
        }
        None => false,
    }
}

/// 递归收集实例字段里的浮点成员种类并严格校验 AAPCS64 HFA 连续无重叠/无空洞约束：
/// 遇到 `ByRef`（如 `ref float`）、空嵌套结构体、显式重叠或空洞、混合类型或超过 4 成员立即判否；
/// 支持嵌套泛型值类型（如 `ValueTuple<float, float>`）与 C# 12 `[InlineArray(N)]`。
fn collect_float_components(
    facts: &FactDb,
    type_definition_index: i32,
    components: &mut Vec<i32>,
    expected_byte_offset: &mut i32,
    depth: i32,
    generic_arguments: &[i32],
) -> bool {
    if depth > MAXIMUM_DEPTH {
        return false;
    }
    let Some(type_fact) = facts.types().get(&type_definition_index) else {
        return false;
    };
    if !type_fact.can_rewrite() {
        return false;
    }

    // Clone 出定义，后续递归借用 facts 不与定义引用冲突。
    let definition = type_fact.value.clone();
    let start_components = components.len();
    let start_offset = *expected_byte_offset;
    let mut instance_fields: i32 = 0;
    let fields_start = definition.fields.start;
    let Some(fields_end) = definition.fields.end().ok() else {
        return false;
    };
    let mut index: i32 = fields_start;
    while index < fields_end {
        let Some(field_fact) = facts.fields().get(&index) else {
            return false;
        };
        if !field_fact.can_rewrite() {
            return false;
        }
        let Some(field_type_index) = field_fact.value.type_index else {
            return false;
        };
        let Some(model_fact) = facts.type_models().get(&field_type_index) else {
            return false;
        };
        if !model_fact.can_rewrite() {
            return false;
        }
        let field_type = &model_fact.value;

        if (field_type.attributes & (FIELD_ATTRIBUTE_STATIC | FIELD_ATTRIBUTE_LITERAL)) != 0 {
            index += 1;
            continue;
        }

        // ref 字段（Span<float> 的 ref float 等）本质为 8B 托管指针，绝非浮点值成员。
        if field_type.by_ref {
            return false;
        }

        if (field_type.kind as i32) == VALUE_TYPE_KIND
            && field_type.type_definition_index == Some(type_definition_index)
        {
            index += 1;
            continue;
        }

        // 若非泛型字段已由 registration 给出实际偏移，核验其相对起点正好等于当前连续游标（拦截 Explicit union / 空洞）。
        if generic_arguments.is_empty()
            && let Some(raw_offset) = field_fact.value.offset
            && raw_offset >= object_header_size()
        {
            let relative_offset = raw_offset - object_header_size();
            if relative_offset != *expected_byte_offset - start_offset {
                return false;
            }
        }

        instance_fields += 1;
        if !collect_float_type(
            facts,
            field_type,
            components,
            expected_byte_offset,
            depth,
            generic_arguments,
        ) {
            return false;
        }

        if components.len() as i32 > MAXIMUM_HFA_ELEMENTS {
            return false;
        }
        index += 1;
    }

    // 空结构体在 C++/IL2CPP 中占 1 字节占位，不是合法 HFA 成员（不能静默跳过）。
    if instance_fields == 0 || components.len() == start_components {
        return false;
    }

    // C# 12 [InlineArray(N)]：将单元素结构体按 N 份连续复制展开（例如 [InlineArray(4)] float -> 4-float HFA；N=5 则超限非 HFA）。
    if let Some(inline_len) = definition.inline_array_length.filter(|value| *value > 1) {
        if instance_fields != 1 {
            return false;
        }

        let single_count = components.len() - start_components;
        let single_bytes = *expected_byte_offset - start_offset;
        if (single_count as i64) * (inline_len as i64) > MAXIMUM_HFA_ELEMENTS as i64 {
            return false;
        }

        let mut copy: i32 = 1;
        while copy < inline_len {
            let mut c: usize = 0;
            while c < single_count {
                let kind = components[start_components + c];
                components.push(kind);
                c += 1;
            }

            *expected_byte_offset = expected_byte_offset.wrapping_add(single_bytes);
            copy += 1;
        }
    }

    (components.len() as i32) <= MAXIMUM_HFA_ELEMENTS
}

fn collect_float_type(
    facts: &FactDb,
    field_type: &TypeModel,
    components: &mut Vec<i32>,
    expected_byte_offset: &mut i32,
    depth: i32,
    generic_arguments: &[i32],
) -> bool {
    if depth > MAXIMUM_DEPTH || field_type.by_ref {
        return false;
    }

    let kind = field_type.kind as i32;
    if kind == GENERIC_PARAMETER_VAR_KIND
        && !generic_arguments.is_empty()
        && let Some(pos) = generic_parameter_position(facts, field_type)
        && pos >= 0
        && (pos as usize) < generic_arguments.len()
        && let Some(substituted) = facts.type_models().get(&generic_arguments[pos as usize])
        && substituted.can_rewrite()
        && (substituted.value.kind as i32) != GENERIC_PARAMETER_VAR_KIND
        && (substituted.value.kind as i32) != GENERIC_PARAMETER_MVAR_KIND
    {
        let substituted_value = substituted.value.clone();
        return collect_float_type(
            facts,
            &substituted_value,
            components,
            expected_byte_offset,
            depth + 1,
            &[],
        );
    }

    if kind == FLOAT32_KIND {
        *expected_byte_offset = align_up(*expected_byte_offset, 4).wrapping_add(4);
        components.push(FLOAT32_KIND);
        true
    } else if kind == FLOAT64_KIND {
        *expected_byte_offset = align_up(*expected_byte_offset, 8).wrapping_add(8);
        components.push(FLOAT64_KIND);
        true
    } else if kind == VALUE_TYPE_KIND {
        let Some(nested) = field_type.type_definition_index else {
            return false;
        };

        collect_float_components(
            facts,
            nested,
            components,
            expected_byte_offset,
            depth + 1,
            &[],
        )
    } else if kind == GENERIC_INSTANCE_KIND {
        let Some(generic_def) = field_type.generic_definition_index else {
            return false;
        };
        let Some(generic_fact) = facts.types().get(&generic_def) else {
            return false;
        };
        if !is_value_type_definition(facts, &generic_fact.value)
            || field_type.generic_argument_type_indices.is_empty()
        {
            return false;
        }

        let nested_args = substitute_generic_argument_indices(
            facts,
            &field_type.generic_argument_type_indices,
            generic_arguments,
        );
        collect_float_components(
            facts,
            generic_def,
            components,
            expected_byte_offset,
            depth + 1,
            &nested_args,
        )
    } else {
        false
    }
}

/// 按字段种类做 C# sequential / IL2CPP 默认装箱布局。对齐规则与 AAPCS64 自然对齐一致。
/// 任一字段种类没有已验收宽度就整段放弃——缺事实时宁可不分类。
fn try_measure_sequential_size(
    facts: &FactDb,
    type_definition_index: i32,
    depth: i32,
    generic_parameters_as_references: bool,
    generic_arguments: &[i32],
) -> Option<i32> {
    try_measure_sequential_layout(
        facts,
        type_definition_index,
        depth,
        generic_parameters_as_references,
        generic_arguments,
    )
    .map(|layout| layout.0)
}

/// 按字段种类做 C# sequential / explicit / InlineArray 布局并返回精确 `(Size, Alignment)`：
/// 对齐取所有实例字段的最大自然对齐（而非由总字节数反推），空值类型按 IL2CPP 规则返回 `(1, 1)`。
pub fn try_measure_sequential_layout(
    facts: &FactDb,
    type_definition_index: i32,
    depth: i32,
    generic_parameters_as_references: bool,
    generic_arguments: &[i32],
) -> Option<(i32, i32)> {
    if depth > MAXIMUM_DEPTH {
        return None;
    }
    let type_fact = facts.types().get(&type_definition_index)?;
    if !type_fact.can_rewrite() {
        return None;
    }

    // Clone 出定义，后续递归借用 facts 不与定义引用冲突。
    let definition = type_fact.value.clone();
    let packing_size = definition.packing_size;
    let mut size: i32 = 0;
    let mut alignment: i32 = 1;
    let mut instance_fields: i32 = 0;
    let mut all_explicit_offsets: bool = generic_arguments.is_empty();
    let mut explicit_end: i32 = 0;
    let mut has_unaligned_explicit_offset: bool = false;
    let fields_start = definition.fields.start;
    let fields_end = definition.fields.end().ok()?;
    let mut index: i32 = fields_start;
    while index < fields_end {
        let field_fact = facts.fields().get(&index)?;
        if !field_fact.can_rewrite() {
            return None;
        }
        let field_type_index = field_fact.value.type_index?;
        let model_fact = facts.type_models().get(&field_type_index)?;
        if !model_fact.can_rewrite() {
            return None;
        }
        let field_type = &model_fact.value;
        let field_offset = field_fact.value.offset;

        if (field_type.attributes & (FIELD_ATTRIBUTE_STATIC | FIELD_ATTRIBUTE_LITERAL)) != 0 {
            index += 1;
            continue;
        }

        if !field_type.by_ref
            && (field_type.kind as i32) == VALUE_TYPE_KIND
            && field_type.type_definition_index == Some(type_definition_index)
        {
            index += 1;
            continue;
        }

        let layout = try_field_layout(
            facts,
            field_type,
            depth,
            generic_parameters_as_references,
            generic_arguments,
        )?;

        let pack = packing_size;
        let effective_field_align = if pack > 0 {
            layout.1.min(pack)
        } else {
            layout.1
        };
        instance_fields += 1;
        size = align_up(size, effective_field_align).wrapping_add(layout.0);
        alignment = alignment.max(effective_field_align);

        if all_explicit_offsets
            && let Some(raw_offset) = field_offset
            && raw_offset >= object_header_size()
        {
            let rel = raw_offset - object_header_size();
            if effective_field_align > 1 && rel % effective_field_align != 0 {
                has_unaligned_explicit_offset = true;
            }

            explicit_end = explicit_end.max(rel.wrapping_add(layout.0));
        } else {
            all_explicit_offsets = false;
        }
        index += 1;
    }

    if instance_fields == 0 {
        return if is_value_type_definition(facts, &definition) {
            Some((1, 1))
        } else {
            None
        };
    }

    // C# 12 [InlineArray(N)]：单元素结构体总宽 = AlignUp(elemSize, elemAlign) * N。
    if let Some(inline_len) = definition.inline_array_length.filter(|value| *value > 1)
        && instance_fields == 1
    {
        let stride = align_up(size, alignment);
        let total: i64 = (stride as i64) * (inline_len as i64);
        return if total <= i32::MAX as i64 {
            Some((total as i32, alignment))
        } else {
            None
        };
    }

    // 若结构体全部字段已由 registration 给出实际偏移（覆盖 Explicit union 重叠、Explicit 空洞与 Pack=1/2/4 紧缩），
    // 按实际范围结合 PackingSize 计量（例如 Pack=2 时 `{ byte; long; byte }` 偏移 0/2/10、end=11 应为 (12, 2)，绝非 (11, 1)）。
    if all_explicit_offsets && explicit_end > 0 {
        let explicit_align = if definition.packing_size > 0 {
            alignment.min(definition.packing_size)
        } else if has_unaligned_explicit_offset {
            infer_packed_alignment(facts, &definition, alignment)
        } else {
            alignment
        };
        let final_explicit_size = align_up(explicit_end, explicit_align);
        return Some((final_explicit_size, explicit_align));
    }

    Some((align_up(size, alignment), alignment))
}

fn infer_packed_alignment(
    facts: &FactDb,
    definition: &TypeDefinition,
    natural_alignment: i32,
) -> i32 {
    let mut gcd: i32 = natural_alignment.max(1);
    let fields_start = definition.fields.start;
    let Ok(fields_end) = definition.fields.end() else {
        return gcd.max(1);
    };
    let mut i: i32 = fields_start;
    while i < fields_end {
        if let Some(field_fact) = facts.fields().get(&i)
            && let Some(raw_offset) = field_fact.value.offset
            && raw_offset > object_header_size()
        {
            let rel = raw_offset - object_header_size();
            while gcd > 1 && rel % gcd != 0 {
                gcd /= 2;
            }
        }
        i += 1;
    }

    gcd.max(1)
}

fn try_field_layout(
    facts: &FactDb,
    field_type: &TypeModel,
    depth: i32,
    generic_parameters_as_references: bool,
    generic_arguments: &[i32],
) -> Option<(i32, i32)> {
    if depth > MAXIMUM_DEPTH {
        return None;
    }

    // ref 字段（Span<T>._reference 等）：无论内部 T 是什么值类型，存储永远是 8 字节托管指针。
    if field_type.by_ref {
        return Some((8, 8));
    }

    let kind = field_type.kind as i32;

    // CMOD_REQD (0x1F) / CMOD_OPT (0x20)，如 volatile 字段：透传底层元素类型布局。
    if (kind == C_MOD_REQD_KIND || kind == C_MOD_OPT_KIND)
        && let Some(mod_elem) = field_type.element_type_index
        && let Some(underlying) = facts.type_models().get(&mod_elem)
    {
        let underlying_value = underlying.value.clone();
        return try_field_layout(
            facts,
            &underlying_value,
            depth + 1,
            generic_parameters_as_references,
            generic_arguments,
        );
    }

    if kind == GENERIC_PARAMETER_VAR_KIND
        && !generic_arguments.is_empty()
        && let Some(pos) = generic_parameter_position(facts, field_type)
        && pos >= 0
        && (pos as usize) < generic_arguments.len()
        && let Some(substituted) = facts.type_models().get(&generic_arguments[pos as usize])
        && substituted.can_rewrite()
        && (substituted.value.kind as i32) != GENERIC_PARAMETER_VAR_KIND
        && (substituted.value.kind as i32) != GENERIC_PARAMETER_MVAR_KIND
    {
        let substituted_value = substituted.value.clone();
        return try_field_layout(
            facts,
            &substituted_value,
            depth + 1,
            generic_parameters_as_references,
            &[],
        );
    }

    if generic_parameters_as_references
        && (kind == GENERIC_PARAMETER_VAR_KIND || kind == GENERIC_PARAMETER_MVAR_KIND)
    {
        return Some((8, 8));
    }

    // TypedReference (0x16)：Mono 下 3 指针 = 24B，Unity 6000.5+ CoreCLR 下 2 指针 = 16B；
    // 优先从元数据 TypedReference 类型定义实测布局，缺失时回退 24B。
    if kind == TYPED_REFERENCE_KIND {
        if let Some(tr_def) = field_type.type_definition_index
            && let Some(tr_layout) = try_measure_sequential_layout(
                facts,
                tr_def,
                depth + 1,
                generic_parameters_as_references,
                &[],
            )
        {
            return Some(tr_layout);
        }

        for (key, pair) in facts.types().iter() {
            if pair.value.namespace == "System"
                && pair.value.name == "TypedReference"
                && let Some(measured_tr) = try_measure_sequential_layout(
                    facts,
                    *key,
                    depth + 1,
                    generic_parameters_as_references,
                    &[],
                )
            {
                return Some(measured_tr);
            }
        }

        return Some((24, 8));
    }

    if let Some(primitive) = primitive_layout(kind) {
        return Some(primitive);
    }

    if kind == VALUE_TYPE_KIND
        && let Some(nested) = field_type.type_definition_index
    {
        if let Some(nested_layout) = try_measure_sequential_layout(
            facts,
            nested,
            depth + 1,
            generic_parameters_as_references,
            &[],
        ) {
            if let Some(nested_type) = facts.types().get(&nested)
                && let Some(boxed_nested) = unboxed_size_from_boxed_instance(&nested_type.value)
                && boxed_nested > nested_layout.0
            {
                return Some((boxed_nested, nested_layout.1));
            }

            return Some(nested_layout);
        }

        if let Some(fallback_type) = facts.types().get(&nested)
            && let Some(boxed_fallback) = unboxed_size_from_boxed_instance(&fallback_type.value)
        {
            return Some((boxed_fallback, alignment_for(boxed_fallback)));
        }

        return None;
    }

    if kind == GENERIC_INSTANCE_KIND
        && let Some(generic_definition) = field_type.generic_definition_index
        && let Some(generic) = facts.types().get(&generic_definition)
    {
        let generic_value = generic.value.clone();
        if is_value_type_definition(facts, &generic_value) {
            // 优先将内嵌泛型实例实参中的外层 VAR 替换为外层实参（如 Outer<T> 里的 Inner<T>），再递归测量布局。
            // 若定义本身不含开放 VAR/MVAR 字段（如 NativeArray<T>、Span<T> 等固定布局泛型值类型），即使实参表为空也能精确测量，
            // 此时若元数据记录了更大的装箱未装箱尺寸（显式 Size / 尾部填充），按实际未装箱尺寸取大值。
            let nested_args = substitute_generic_argument_indices(
                facts,
                &field_type.generic_argument_type_indices,
                generic_arguments,
            );
            if let Some(instantiated_layout) = try_measure_sequential_layout(
                facts,
                generic_definition,
                depth + 1,
                generic_parameters_as_references,
                &nested_args,
            ) {
                if nested_args.is_empty()
                    && let Some(fixed_boxed) = unboxed_size_from_boxed_instance(&generic_value)
                    && fixed_boxed > instantiated_layout.0
                {
                    return Some((fixed_boxed, instantiated_layout.1));
                }

                return Some(instantiated_layout);
            }

            // 切勿对无法实例化的嵌套泛型值类型回退到开放泛型定义的 InstanceSize（含开放 VAR 字段时对值类型实参必然给出错误尺寸）。
            return None;
        }

        // 泛型类 / 接口实例按引用走，一枚指针。
        return Some((8, 8));
    }

    None
}

fn substitute_generic_argument_indices(
    facts: &FactDb,
    nested_args: &[i32],
    enclosing_args: &[i32],
) -> Vec<i32> {
    if nested_args.is_empty() || enclosing_args.is_empty() {
        return nested_args.to_vec();
    }

    let mut changed: bool = false;
    let mut builder: Vec<i32> = Vec::with_capacity(nested_args.len());
    for arg_idx in nested_args {
        let substituted: Option<i32> = if let Some(arg_model) = facts.type_models().get(arg_idx)
            && arg_model.can_rewrite()
            && (arg_model.value.kind as i32) == GENERIC_PARAMETER_VAR_KIND
            && let Some(pos) = generic_parameter_position(facts, &arg_model.value)
            && pos >= 0
            && (pos as usize) < enclosing_args.len()
        {
            Some(enclosing_args[pos as usize])
        } else {
            None
        };
        match substituted {
            Some(value) => {
                builder.push(value);
                changed = true;
            }
            None => builder.push(*arg_idx),
        }
    }

    if changed {
        builder
    } else {
        nested_args.to_vec()
    }
}

fn generic_parameter_position(facts: &FactDb, model: &TypeModel) -> Option<i32> {
    let Some(global) = model.generic_parameter_index else {
        return Some(0);
    };

    if let Some(position) = facts.generic_parameter_positions().get(&global) {
        return Some(*position);
    }

    if global < 16 { Some(global) } else { None }
}

fn is_value_type_definition(facts: &FactDb, ty: &TypeDefinition) -> bool {
    if ty.is_value_type_flag == Some(true) {
        return true;
    }

    match ty.parent_type_index {
        Some(parent) => match facts.types().get(&parent) {
            Some(fact) => {
                fact.value.namespace == "System"
                    && (fact.value.name == "ValueType" || fact.value.name == "Enum")
            }
            None => false,
        },
        None => false,
    }
}

fn unboxed_size_from_boxed_instance(ty: &TypeDefinition) -> Option<i32> {
    let boxed = ty.instance_size?;
    if boxed <= 0 {
        return None;
    }

    if boxed > object_header_size() {
        Some(boxed - object_header_size())
    } else if boxed == object_header_size() {
        Some(1)
    } else {
        Some(boxed)
    }
}

fn primitive_layout(kind: i32) -> Option<(i32, i32)> {
    if kind == BOOLEAN_KIND || kind == INT8_KIND || kind == UINT8_KIND {
        Some((1, 1))
    } else if kind == CHAR_KIND || kind == INT16_KIND || kind == UINT16_KIND {
        Some((2, 2))
    } else if kind == INT32_KIND || kind == UINT32_KIND || kind == FLOAT32_KIND {
        Some((4, 4))
    } else if kind == TYPED_REFERENCE_KIND {
        // TypedReference = { Il2CppType*, void*, Il2CppClass* } (3 × pointer)
        let pointer = pointer_size();
        Some((3 * pointer, pointer))
    } else if kind == INT64_KIND || kind == UINT64_KIND || kind == FLOAT64_KIND {
        Some((8, 8))
    } else if kind == STRING_KIND
        || kind == POINTER_KIND
        || kind == BY_REF_KIND
        || kind == CLASS_KIND
        || kind == ARRAY_KIND
        || kind == INTPTR_KIND
        || kind == UINTPTR_KIND
        || kind == 0x1B
        || kind == OBJECT_KIND
        || kind == SZ_ARRAY_KIND
    {
        let pointer = pointer_size();
        Some((pointer, pointer))
    } else {
        None
    }
}

fn alignment_for(size: i32) -> i32 {
    if size <= 1 {
        1
    } else if size <= 2 {
        2
    } else if size <= 4 {
        4
    } else if crate::disasm::call_abi::is_arm32() {
        4
    } else {
        8
    }
}

fn align_up(value: i32, alignment: i32) -> i32 {
    if alignment <= 1 {
        return value;
    }
    let value = value as i64;
    let alignment = alignment as i64;
    (((value + alignment - 1) / alignment) * alignment) as i32
}
