//! Port of `Khymics.Decompiler/Profiles/PortableRegistrationLayout.cs`.
//!
//! AArch64 LP64 下根据画像里的 C++ 字段列表推结构布局。没有 Clang 探针时用它补
//! `compiled_layouts`；有探针实测值的类型不会被覆盖。结果本身不是事实，
//! 调用方仍必须用目标 binary 的 registration 指针图验收。
//!
//! NOTE(port): C# 的 `checked(...)` 溢出抛 `OverflowException` 中止整个 `Attach`；
//! 这里改为「该类型布局失败、跳过」，其余类型照常。手写扫描代替
//! `ALIGN_TYPE(n)` / `ALIGN_FIELD(n)` 正则与 `TypeName` 正则（无 regex 依赖）。

use std::collections::BTreeSet;

use indexmap::IndexMap;

use super::compiled_layout_lookup::CompiledLayoutLookup;
use super::source_profile_json::SourceProfileJson;
use super::source_profile_models::{
    ClangTypeLayout, CppFieldProfile, CppStructProfile, SourceProfileBundle,
};

const REQUIRED: [&str; 3] = [
    "Il2CppCodeRegistration",
    "Il2CppMetadataRegistration",
    "Il2CppCodeGenModule",
];

/// Mirrors `PortableRegistrationLayout`（C# 静态类）。
pub struct PortableRegistrationLayout;

impl PortableRegistrationLayout {
    /// C# `Attach(SourceProfileBundle profile)`。
    pub fn attach(profile: &SourceProfileBundle) -> SourceProfileBundle {
        Self::attach_with_pointer_size(profile, 8)
    }

    /// 按目标指针宽度推结构布局：8 字节（AArch64 LP64）沿用探针实测值，
    /// 4 字节（AArch32 ILP32）由字段声明重算（探针值是 LP64 的，不能复用）。
    pub fn attach_with_pointer_size(
        profile: &SourceProfileBundle,
        pointer_size: u64,
    ) -> SourceProfileBundle {
        // Registration.Structs.Concat(Layout.Structs)，同名取字段最多者（稳定序，首个最大胜）。
        let mut structs: IndexMap<String, CppStructProfile> = IndexMap::new();
        for structure in profile
            .registration
            .structs
            .iter()
            .chain(profile.layout.structs.iter())
        {
            if structure.name.is_empty() {
                continue;
            }
            match structs.get_mut(&structure.name) {
                Some(existing) => {
                    if structure.fields.len() > existing.fields.len() {
                        *existing = structure.clone();
                    }
                }
                None => {
                    structs.insert(structure.name.clone(), structure.clone());
                }
            }
        }

        let mut builder = LayoutBuilder {
            structs,
            layouts: if pointer_size == 8 {
                profile.compiled_layouts.clone()
            } else {
                IndexMap::new()
            },
            alignments: IndexMap::new(),
            visiting: BTreeSet::new(),
            pointer_size,
        };

        // C# 顺序：Required 优先，其次名字序。
        let mut ordered_names: Vec<String> = builder.structs.keys().cloned().collect();
        ordered_names.sort_by(|left, right| {
            let left_key = if REQUIRED.contains(&left.as_str()) {
                0
            } else {
                1
            };
            let right_key = if REQUIRED.contains(&right.as_str()) {
                0
            } else {
                1
            };
            left_key.cmp(&right_key).then_with(|| left.cmp(right))
        });
        for name in &ordered_names {
            let _ = builder.try_ensure(name);
        }

        let layouts = builder.layouts.clone();
        SourceProfileJson::with_content_hash(&SourceProfileBundle {
            compiled_layouts: layouts,
            ..profile.clone()
        })
    }
}

struct LayoutBuilder {
    structs: IndexMap<String, CppStructProfile>,
    layouts: IndexMap<String, ClangTypeLayout>,
    alignments: IndexMap<String, u64>,
    visiting: BTreeSet<String>,
    pointer_size: u64,
}

impl LayoutBuilder {
    /// C# 局部函数 `TryEnsure`：探针已有布局时优先由字段定义算真实对齐，否则按 size 臆测。
    fn try_ensure(&mut self, name: &str) -> Option<(ClangTypeLayout, u64)> {
        if let Some(existing) = CompiledLayoutLookup::find(Some(&self.layouts), name).cloned() {
            if let Some(alignment) = self.alignments.get(name) {
                return Some((existing, *alignment));
            }

            // 探针已有布局但尚未记录最大成员对齐：优先由字段定义计算真实对齐，而非按 size 臆测。
            if let Some(existing_struct) = self.structs.get(name).cloned() {
                if self.visiting.insert(name.to_owned()) {
                    let computed = self.try_layout(&existing_struct);
                    self.visiting.remove(name);
                    if let Some((_, alignment)) = computed {
                        self.alignments.insert(name.to_owned(), alignment);
                        return Some((existing, alignment));
                    }
                }
            }

            let alignment = if existing.size >= 8 {
                8
            } else if existing.size >= 4 {
                4
            } else if existing.size >= 2 {
                2
            } else {
                1
            };
            return Some((existing, alignment));
        }

        let structure = self.structs.get(name).cloned()?;
        if !self.visiting.insert(name.to_owned()) {
            return None;
        }
        let computed = self.try_layout(&structure);
        self.visiting.remove(name);
        let (layout, alignment) = computed?;
        self.layouts.insert(name.to_owned(), layout.clone());
        self.alignments.insert(name.to_owned(), alignment);
        Some((layout, alignment))
    }

    fn try_layout(&mut self, structure: &CppStructProfile) -> Option<(ClangTypeLayout, u64)> {
        let mut fields: IndexMap<String, u64> = IndexMap::new();
        let mut offset: u64 = 0;
        let mut maximum_alignment: u64 = 1;

        if let Some(base_type) = structure
            .base_type
            .as_ref()
            .filter(|base| !base.trim().is_empty())
        {
            let base_type = base_type.clone();
            let (base_layout, base_alignment) = self.try_ensure(&base_type)?;
            for (base_field, base_offset) in &base_layout.fields {
                fields.insert(base_field.clone(), *base_offset);
            }
            offset = base_layout.size;
            maximum_alignment = maximum_alignment.max(base_alignment);
        }

        let mut ordered: Vec<CppFieldProfile> = structure.fields.clone();
        ordered.sort_by_key(|field| field.ordinal);

        let mut index = 0;
        while index < ordered.len() {
            let field = ordered[index].clone();

            if let Some(group) = field.union_group {
                let mut members: Vec<CppFieldProfile> = Vec::new();
                while index < ordered.len() && ordered[index].union_group == Some(group) {
                    members.push(ordered[index].clone());
                    index += 1;
                }
                let (next, align) = self.try_layout_union(&members, offset, &mut fields)?;
                offset = next;
                maximum_alignment = maximum_alignment.max(align);
                continue;
            }

            if matches!(field.bit_width, Some(width) if width >= 0) {
                let mut packed: Vec<CppFieldProfile> = Vec::new();
                while index < ordered.len()
                    && ordered[index].union_group.is_none()
                    && matches!(ordered[index].bit_width, Some(width) if width >= 0)
                {
                    packed.push(ordered[index].clone());
                    index += 1;
                }
                let (next, align) =
                    try_layout_bitfields(&packed, offset, &mut fields, self.pointer_size)?;
                offset = next;
                maximum_alignment = maximum_alignment.max(align);
                continue;
            }

            let (size, alignment) = self.try_storage(&field)?;
            offset = align_up(offset, alignment)?;
            fields.insert(field.name.clone(), offset);
            offset = offset.checked_add(size)?;
            maximum_alignment = maximum_alignment.max(alignment);
            index += 1;
        }

        let size = align_up(offset, maximum_alignment)?;
        Some((ClangTypeLayout { size, fields }, maximum_alignment))
    }

    fn try_layout_union(
        &mut self,
        members: &[CppFieldProfile],
        offset: u64,
        fields: &mut IndexMap<String, u64>,
    ) -> Option<(u64, u64)> {
        let mut alignment: u64 = 1;
        let mut size: u64 = 0;
        for member in members {
            if matches!(member.bit_width, Some(width) if width > 0) {
                let (unit, unit_align) = try_primitive(&member.r#type, self.pointer_size)?;
                alignment = alignment.max(unit_align);
                size = size.max(unit);
                fields.insert(member.name.clone(), align_up(offset, alignment)?);
                continue;
            }
            let (member_size, member_align) = self.try_storage(member)?;
            alignment = alignment.max(member_align);
            size = size.max(member_size);
            fields.insert(member.name.clone(), align_up(offset, alignment)?);
        }

        let start = align_up(offset, alignment)?;
        for member in members {
            fields.insert(member.name.clone(), start);
        }
        let next = start.checked_add(align_up(size, alignment)?)?;
        Some((next, alignment))
    }

    fn try_storage(&mut self, field: &CppFieldProfile) -> Option<(u64, u64)> {
        let (mut size, alignment) = match field
            .nested_fields
            .as_ref()
            .filter(|nested| !nested.is_empty())
        {
            Some(nested) => {
                let nested = nested.clone();
                let synthetic_fields: Vec<CppFieldProfile> = nested
                    .iter()
                    .enumerate()
                    .map(|(index, item)| CppFieldProfile {
                        ordinal: index as i32,
                        ..item.clone()
                    })
                    .collect();
                let synthetic = CppStructProfile {
                    name: field.name.clone(),
                    source_path: String::new(),
                    fields: synthetic_fields,
                    base_type: None,
                };
                let (nested_layout, nested_alignment) = self.try_layout(&synthetic)?;

                // union 具名成员：重叠后的大小已经是 Align(max, align)。
                if field.r#type == "union" {
                    let mut union_size: u64 = 0;
                    let mut union_align: u64 = 1;
                    for member in &nested {
                        if matches!(member.bit_width, Some(width) if width > 0) {
                            let (unit, unit_align) =
                                try_primitive(&member.r#type, self.pointer_size)?;
                            union_align = union_align.max(unit_align);
                            union_size = union_size.max(unit);
                            continue;
                        }
                        let (member_size, member_align) = self.try_storage(member)?;
                        union_align = union_align.max(member_align);
                        union_size = union_size.max(member_size);
                    }
                    (align_up(union_size, union_align)?, union_align)
                } else {
                    (nested_layout.size, nested_alignment)
                }
            }
            None => {
                if let Some(primitive) = try_primitive(&field.r#type, self.pointer_size) {
                    primitive
                } else {
                    self.try_named_struct(&field.r#type)?
                }
            }
        };

        if let Some(extent_text) = &field.array_extent {
            let inner = extent_text
                .trim()
                .trim_matches(|c| c == '[' || c == ']')
                .trim();
            if !inner.is_empty()
                && inner.bytes().all(|b| b.is_ascii_digit())
                && let Ok(extent) = inner.parse::<u64>()
                && extent > 0
            {
                size = size.checked_mul(extent)?;
            } else {
                // IL2CPP_ZERO_LEN_ARRAY / 空柔性数组：字段仍占一个偏移，不占大小。
                size = 0;
            }
        }

        Some((size, alignment))
    }

    fn try_named_struct(&mut self, r#type: &str) -> Option<(u64, u64)> {
        let name = strip_qualifiers(r#type);
        if !is_type_name(&name) {
            return None;
        }
        let (layout, struct_alignment) = self.try_ensure(&name)?;
        let size = layout.size;
        if size > 0 || !layout.fields.is_empty() {
            Some((size, struct_alignment))
        } else {
            None
        }
    }
}

fn try_layout_bitfields(
    packed: &[CppFieldProfile],
    offset: u64,
    fields: &mut IndexMap<String, u64>,
    pointer_size: u64,
) -> Option<(u64, u64)> {
    let mut alignment: u64 = 1;
    let mut bit_cursor: u64 = offset.checked_mul(8)?;
    for field in packed {
        let width = field.bit_width?;
        if width < 0 {
            return None;
        }
        let (unit, unit_align) = try_primitive(&field.r#type, pointer_size)?;
        alignment = alignment.max(unit_align);
        let unit_bits = unit.checked_mul(8)?;
        if width == 0 {
            // 零宽位域：强制后续位域对齐到声明类型对齐边界（Itanium C++ / AAPCS64）。
            bit_cursor = align_up(bit_cursor, unit_align.checked_mul(8)?)?;
            continue;
        }

        let width_bits = width as u64;
        // Itanium C++ / AAPCS64 位域打包：若当前位游标放不下而不跨过声明类型自然对齐的存储单元边界，则推进到下一个存储单元边界。
        if width_bits <= unit_bits
            && bit_cursor / unit_bits != (bit_cursor + width_bits - 1) / unit_bits
        {
            bit_cursor = align_up(bit_cursor, unit_bits)?;
        } else if width_bits > unit_bits {
            bit_cursor = align_up(bit_cursor, unit_bits)?;
        }

        let unit_start = (bit_cursor / unit_bits) * unit;
        fields.insert(field.name.clone(), offset.max(unit_start));
        bit_cursor = bit_cursor.checked_add(width_bits)?;
    }

    Some(((bit_cursor + 7) / 8, alignment))
}

fn try_primitive(r#type: &str, pointer_size: u64) -> Option<(u64, u64)> {
    let (stripped, explicit_align) = strip_align_macros(r#type);
    // IL2CPP 的 ALIGN_TYPE/ALIGN_FIELD 只在 64 位头文件里展开；ILP32 无额外对齐。
    let explicit_align = if pointer_size == 8 { explicit_align } else { 0 };
    let cleaned = strip_qualifiers(&stripped);

    if cleaned.contains('*')
        || matches!(
            cleaned.as_str(),
            "size_t"
                | "ssize_t"
                | "ptrdiff_t"
                | "intptr_t"
                | "uintptr_t"
                | "il2cpp_array_size_t"
                | "Il2CppMethodPointer"
                | "InvokerMethod"
                | "Il2CppGCHandle"
        )
        || cleaned.ends_with("Handle")
    {
        return Some((pointer_size, pointer_size.max(explicit_align)));
    }

    if matches!(
        cleaned.as_str(),
        "long"
            | "unsigned long"
            | "signed long"
            | "long int"
            | "unsigned long int"
    ) {
        let size = pointer_size;
        return Some((size, size.max(explicit_align)));
    }

    if matches!(
        cleaned.as_str(),
        "int64_t"
            | "uint64_t"
            | "int64"
            | "uint64"
            | "double"
            | "long long"
            | "unsigned long long"
            | "signed long long"
            | "long long int"
            | "unsigned long long int"
    ) {
        return Some((8, 8u64.max(explicit_align)));
    }

    if matches!(
        cleaned.as_str(),
        "GenericParameterConstraintIndex"
            | "int16_t"
            | "uint16_t"
            | "int16"
            | "uint16"
            | "short"
            | "unsigned short"
            | "signed short"
            | "short int"
            | "unsigned short int"
            | "Il2CppChar"
            | "char16_t"
    ) {
        return Some((2, 2u64.max(explicit_align)));
    }

    if matches!(
        cleaned.as_str(),
        "int8_t"
            | "uint8_t"
            | "int8"
            | "uint8"
            | "char"
            | "unsigned char"
            | "signed char"
            | "bool"
            | "byte"
    ) {
        return Some((1, 1u64.max(explicit_align)));
    }

    if matches!(
        cleaned.as_str(),
        "int32_t"
            | "uint32_t"
            | "int32"
            | "uint32"
            | "int"
            | "unsigned int"
            | "signed int"
            | "unsigned"
            | "signed"
            | "float"
            | "il2cpp_hresult_t"
            | "il2cpp_array_lower_bound_t"
            | "Il2CppTypeEnum"
    ) || cleaned.starts_with("enum ")
        || cleaned.ends_with("Index")
        || cleaned.ends_with("Enum")
        || cleaned.ends_with("Kind")
        || cleaned.ends_with("DataType")
        || cleaned.ends_with("DefinitionData")
    {
        return Some((4, 4u64.max(explicit_align)));
    }

    None
}

/// C# 正则 `\bALIGN_(?:TYPE|FIELD)\s*\(\s*(?<align>\d+)\s*\)`：命中处替换为空串，
/// 并取所有命中里最大的 align 值。
fn strip_align_macros(r#type: &str) -> (String, u64) {
    let mut explicit_align: u64 = 0;
    let mut out = String::with_capacity(r#type.len());
    let bytes = r#type.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        let rest = &r#type[index..];
        let macro_len = if (index == 0
            || !(bytes[index - 1].is_ascii_alphanumeric() || bytes[index - 1] == b'_'))
            && (rest.starts_with("ALIGN_TYPE") || rest.starts_with("ALIGN_FIELD"))
        {
            let name_len = if rest.starts_with("ALIGN_TYPE") {
                10
            } else {
                11
            };
            let after_name = &rest[name_len..];
            let after_name_trimmed = after_name.trim_start();
            let after_name_skipped = name_len + (after_name.len() - after_name_trimmed.len());
            if let Some(inner) = after_name_trimmed.strip_prefix('(') {
                let inner_trimmed = inner.trim_start();
                let digits_len = inner_trimmed
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .map(|c| c.len_utf8())
                    .sum::<usize>();
                if digits_len > 0 {
                    let after_digits = &inner_trimmed[digits_len..];
                    let after_digits_trimmed = after_digits.trim_start();
                    if after_digits_trimmed.starts_with(')') {
                        let digits = &inner_trimmed[..digits_len];
                        if let Ok(parsed) = digits.parse::<u64>() {
                            if parsed > explicit_align {
                                explicit_align = parsed;
                            }
                        }
                        let consumed = after_name_skipped
                            + 1
                            + (inner.len() - inner_trimmed.len())
                            + digits_len
                            + (after_digits.len() - after_digits_trimmed.len())
                            + 1;
                        Some(consumed)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        match macro_len {
            Some(consumed) => {
                index += consumed;
            }
            None => {
                let ch_len = rest.chars().next().unwrap().len_utf8();
                out.push_str(&rest[..ch_len]);
                index += ch_len;
            }
        }
    }
    (out, explicit_align)
}

fn strip_qualifiers(r#type: &str) -> String {
    r#type
        .split([' ', '\t', '\r', '\n'])
        .filter(|token| !token.is_empty())
        .filter(|token| !matches!(*token, "const" | "volatile" | "struct" | "class"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// C# 正则 `^[A-Za-z_]\w*$`（`\w` 为 Unicode 单词字符）。
fn is_type_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    chars.all(|c| c == '_' || c.is_alphanumeric())
}

fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment <= 1 {
        Some(value)
    } else {
        Some(value.checked_add(alignment - 1)? & !(alignment - 1))
    }
}
