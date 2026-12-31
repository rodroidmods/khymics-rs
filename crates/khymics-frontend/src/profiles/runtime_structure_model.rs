//! Port of `Khymics.Decompiler/Profiles/RuntimeStructureModel.cs`.
//!
//! libil2cpp 的声明式运行时结构模型：画像里每个结构体成员的位移来自实测布局，
//! 类型与位宽来自头文件声明。「某个结构的某个位移上是什么」由这张表回答。

use indexmap::{IndexMap, IndexSet};

use super::compiled_layout_lookup::CompiledLayoutLookup;
use super::source_profile_models::{
    ClangTypeLayout, CppFieldProfile, CppStructProfile, SourceProfileBundle,
};

/// libil2cpp 的一个 C 结构体成员：名字、C 类型、字节位移与存储单元的字节数；位域另带单元内的起始位与位宽。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeStructureMember {
    pub structure: String,
    pub name: String,
    pub ctype: String,
    pub offset: i64,
    pub size: i32,
    pub bit_offset: i32,
    pub bit_width: i32,
}

impl RuntimeStructureMember {
    pub fn new(
        structure: impl Into<String>,
        name: impl Into<String>,
        ctype: impl Into<String>,
        offset: i64,
        size: i32,
    ) -> Self {
        Self {
            structure: structure.into(),
            name: name.into(),
            ctype: ctype.into(),
            offset,
            size,
            bit_offset: 0,
            bit_width: 0,
        }
    }

    pub fn with_bit_field(
        structure: impl Into<String>,
        name: impl Into<String>,
        ctype: impl Into<String>,
        offset: i64,
        size: i32,
        bit_offset: i32,
        bit_width: i32,
    ) -> Self {
        Self {
            structure: structure.into(),
            name: name.into(),
            ctype: ctype.into(),
            offset,
            size,
            bit_offset,
            bit_width,
        }
    }

    pub fn is_bit_field(&self) -> bool {
        self.bit_width > 0
    }

    pub fn is_pointer(&self) -> bool {
        self.ctype.contains('*')
    }

    /// 这个成员在它的存储单元里占的位（非位域就是整个单元）。
    pub fn unit_mask(&self) -> u64 {
        if self.is_bit_field() {
            if self.bit_width >= 64 {
                u64::MAX
            } else {
                ((1u64 << self.bit_width) - 1) << self.bit_offset
            }
        } else if self.size >= 8 {
            u64::MAX
        } else {
            (1u64 << (self.size * 8)) - 1
        }
    }
}

/// 一个运行时结构体的全部成员（按位移排好）。
#[derive(Clone, Debug)]
pub struct RuntimeStructure {
    name: String,
    size: i64,
    members: Vec<RuntimeStructureMember>,
    by_name: IndexMap<String, usize>,
}

impl RuntimeStructure {
    pub(crate) fn new(name: String, size: i64, members: Vec<RuntimeStructureMember>) -> Self {
        let mut by_name: IndexMap<String, usize> = IndexMap::new();
        for (index, member) in members.iter().enumerate() {
            by_name
                .entry(RuntimeStructureModel::normalize(&member.name))
                .or_insert(index);
        }
        Self {
            name,
            size,
            members,
            by_name,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn size(&self) -> i64 {
        self.size
    }

    pub fn members(&self) -> &[RuntimeStructureMember] {
        &self.members
    }

    /// 按名字找成员（`castClass` / `cast_class` 两种拼写都认）。
    pub fn member(&self, name: &str) -> Option<&RuntimeStructureMember> {
        self.by_name
            .get(&RuntimeStructureModel::normalize(name))
            .map(|index| &self.members[*index])
    }

    /// 与 `[offset, offset + size)` 有重叠的成员。
    pub fn covering(&self, offset: i64, size: i32) -> Vec<&RuntimeStructureMember> {
        self.members
            .iter()
            .filter(|member| {
                member.offset < offset + size as i64 && offset < member.offset + member.size as i64
            })
            .collect()
    }

    /// 正好占 `[offset, offset + size)` 的非位域成员。
    pub fn at(&self, offset: i64, size: i32) -> Option<&RuntimeStructureMember> {
        self.members
            .iter()
            .find(|member| !member.is_bit_field() && member.offset == offset && member.size == size)
    }
}

/// 运行时结构的声明式模型。
#[derive(Clone, Debug)]
pub struct RuntimeStructureModel {
    pointer_size: i64,
    structures: IndexMap<String, RuntimeStructure>,
}

impl RuntimeStructureModel {
    fn new(pointer_size: i64) -> Self {
        Self {
            pointer_size,
            structures: IndexMap::new(),
        }
    }

    pub fn pointer_size(&self) -> i64 {
        self.pointer_size
    }

    pub fn structures(&self) -> impl Iterator<Item = &RuntimeStructure> {
        self.structures.values()
    }

    pub fn find(&self, name: &str) -> Option<&RuntimeStructure> {
        self.structures.get(&Self::normalize(name))
    }

    pub fn from_profile(profile: Option<&SourceProfileBundle>, pointer_size: i64) -> Option<Self> {
        let profile = profile?;
        if profile.compiled_layouts.is_empty() {
            return None;
        }

        let mut model = RuntimeStructureModel::new(pointer_size);
        let declarations: Vec<&CppStructProfile> = profile
            .layout
            .structs
            .iter()
            .chain(profile.registration.structs.iter())
            .collect();
        let mut declarations_by_name: IndexMap<String, &CppStructProfile> = IndexMap::new();
        {
            let mut grouped: IndexMap<String, Vec<&CppStructProfile>> = IndexMap::new();
            for declaration in &declarations {
                grouped
                    .entry(Self::normalize(&declaration.name))
                    .or_default()
                    .push(declaration);
            }
            for (key, mut group) in grouped {
                group.sort_by_key(|declaration| std::cmp::Reverse(declaration.fields.len()));
                if let Some(first) = group.into_iter().next() {
                    declarations_by_name.insert(key, first);
                }
            }
        }
        for declaration in declarations {
            let normalized = Self::normalize(&declaration.name);
            if model.structures.contains_key(&normalized) {
                continue;
            }
            let Some(compiled) =
                CompiledLayoutLookup::find(Some(&profile.compiled_layouts), &declaration.name)
                    .filter(|compiled| compiled.size > 0 && compiled.size <= i32::MAX as u64)
            else {
                continue;
            };

            let built = Self::build(
                declaration,
                &declarations_by_name,
                compiled,
                profile,
                pointer_size,
            );
            model.structures.insert(normalized, built);
        }

        if model.structures.is_empty() {
            None
        } else {
            Some(model)
        }
    }

    fn build(
        declaration: &CppStructProfile,
        declarations_by_name: &IndexMap<String, &CppStructProfile>,
        compiled: &ClangTypeLayout,
        profile: &SourceProfileBundle,
        pointer_size: i64,
    ) -> RuntimeStructure {
        let mut all_fields: Vec<&CppFieldProfile> = Vec::new();
        let mut visited_bases: IndexSet<String> = IndexSet::new();
        fn collect_fields<'a>(
            current: &'a CppStructProfile,
            declarations_by_name: &IndexMap<String, &'a CppStructProfile>,
            visited_bases: &mut IndexSet<String>,
            all_fields: &mut Vec<&'a CppFieldProfile>,
        ) {
            if let Some(base_type) = current
                .base_type
                .as_ref()
                .filter(|base| !base.trim().is_empty())
                && visited_bases.insert(RuntimeStructureModel::normalize(base_type))
                && let Some(base_decl) =
                    declarations_by_name.get(&RuntimeStructureModel::normalize(base_type))
            {
                collect_fields(base_decl, declarations_by_name, visited_bases, all_fields);
            }

            let mut own: Vec<&CppFieldProfile> = current.fields.iter().collect();
            own.sort_by_key(|field| field.ordinal);
            all_fields.extend(own);
        }

        visited_bases.insert(Self::normalize(&declaration.name));
        collect_fields(
            declaration,
            declarations_by_name,
            &mut visited_bases,
            &mut all_fields,
        );

        let mut located: Vec<(&CppFieldProfile, i64)> = Vec::new();
        for field in all_fields {
            if let Some(offset) = CompiledLayoutLookup::try_offset(Some(compiled), &field.name)
                .filter(|offset| *offset <= i32::MAX as u64)
            {
                located.push((field, offset as i64));
            }
        }

        let size = compiled.size as i64;
        let distinct: Vec<i64> = {
            let mut offsets: Vec<i64> = located.iter().map(|(_, offset)| *offset).collect();
            offsets.sort();
            offsets.dedup();
            offsets
        };
        let gap = |offset: i64| -> i64 {
            let next = distinct
                .binary_search(&offset)
                .unwrap_or_else(|index| index)
                + 1;
            let end = if next < distinct.len() {
                distinct[next]
            } else {
                size
            };
            end - offset
        };

        let mut members: Vec<RuntimeStructureMember> = Vec::new();
        let mut index = 0usize;
        while index < located.len() {
            let (field, offset) = located[index];
            let Some(bits) = field.bit_width else {
                let declared = Self::size_of(field, profile, pointer_size);
                let gap_bytes = gap(offset);
                // 联合体成员共用一个位移：各按自己声明的大小；认不出大小的按到下一个成员的距离。
                let bytes = declared.filter(|known| *known > 0).unwrap_or(gap_bytes);
                members.push(RuntimeStructureMember::new(
                    declaration.name.clone(),
                    field.name.clone(),
                    field.r#type.clone(),
                    offset,
                    std::cmp::max(1, bytes) as i32,
                ));
                index += 1;
                continue;
            };
            let _ = bits;

            // 同一位移上连着的一串位域共用一个存储单元：单元内的起始位按声明次序累加（小端，低位在前）。
            let mut run: Vec<&CppFieldProfile> = vec![field];
            while index + 1 < located.len()
                && located[index + 1].1 == offset
                && located[index + 1].0.bit_width.is_some()
            {
                index += 1;
                run.push(located[index].0);
            }

            let total_bits: i32 = run.iter().map(|item| item.bit_width.unwrap()).sum();
            let mut unit = run
                .iter()
                .map(|item| Self::size_of(item, profile, pointer_size).unwrap_or(0))
                .max()
                .unwrap_or(0);
            unit = std::cmp::max(unit, ((total_bits + 7) / 8) as i64);
            unit = std::cmp::min(std::cmp::max(1, unit), std::cmp::max(1, gap(offset)));
            let mut bit: i32 = 0;
            for item in run {
                members.push(RuntimeStructureMember::with_bit_field(
                    declaration.name.clone(),
                    item.name.clone(),
                    item.r#type.clone(),
                    offset,
                    unit as i32,
                    bit,
                    item.bit_width.unwrap(),
                ));
                bit += item.bit_width.unwrap();
            }
            index += 1;
        }

        members.sort_by(|left, right| {
            left.offset
                .cmp(&right.offset)
                .then(left.bit_offset.cmp(&right.bit_offset))
        });
        RuntimeStructure::new(declaration.name.clone(), size, members)
    }

    /// C 类型的字节数（LP64）：指针、定宽整数、画像里量过的结构体；认不出为空（调用方按成员间距推）。
    fn size_of(
        field: &CppFieldProfile,
        profile: &SourceProfileBundle,
        pointer_size: i64,
    ) -> Option<i64> {
        let type_text = field.r#type.trim();
        let element = Self::element_size(type_text, profile, pointer_size)?;

        if let Some(extent) = field
            .array_extent
            .as_ref()
            .filter(|extent| !extent.is_empty())
        {
            let trimmed = extent
                .trim()
                .trim_matches(|ch| ch == '[' || ch == ']')
                .trim();
            if !trimmed.is_empty()
                && trimmed.bytes().all(|byte| byte.is_ascii_digit())
                && let Ok(count) = trimmed.parse::<i64>()
                && count > 0
            {
                return Some(element * count);
            }
            return None;
        }

        Some(element)
    }

    fn element_size(
        type_text: &str,
        profile: &SourceProfileBundle,
        pointer_size: i64,
    ) -> Option<i64> {
        if type_text.contains('*') {
            return Some(pointer_size);
        }

        let mut bare = type_text
            .replace("const ", "")
            .replace("volatile ", "")
            .replace("struct ", "");
        bare = bare.trim().to_string();
        if bare.starts_with("ALIGN_TYPE")
            && let Some(close) = bare.find(')')
            && close > 0
        {
            bare = bare[close + 1..].trim().to_string();
        }

        match bare.as_str() {
            "uint64_t"
            | "int64_t"
            | "size_t"
            | "intptr_t"
            | "uintptr_t"
            | "long long"
            | "unsigned long long"
            | "double"
            | "il2cpp_array_size_t"
            | "Il2CppMethodPointer"
            | "InvokerMethod"
            | "il2cpp_hresult_t*"
            | "Il2CppGCHandle"
            | "Il2CppMetadataTypeHandle"
            | "Il2CppMetadataGenericContainerHandle"
            | "Il2CppMetadataGenericParameterHandle"
            | "Il2CppMetadataMethodDefinitionHandle"
            | "Il2CppMetadataCustomAttributeHandle" => return Some(8),
            "uint32_t"
            | "int32_t"
            | "unsigned int"
            | "int"
            | "float"
            | "il2cpp_array_lower_bound_t"
            | "il2cpp_hresult_t"
            | "Il2CppTypeEnum"
            | "TypeIndex"
            | "TypeDefinitionIndex"
            | "MethodIndex"
            | "GenericContainerIndex"
            | "StringIndex"
            | "FieldIndex" => return Some(4),
            "uint16_t"
            | "int16_t"
            | "unsigned short"
            | "short"
            | "Il2CppChar"
            | "GenericParameterConstraintIndex" => return Some(2),
            "uint8_t" | "int8_t" | "char" | "unsigned char" | "signed char" | "bool" => {
                return Some(1);
            }
            _ => {}
        }

        CompiledLayoutLookup::size_of(Some(&profile.compiled_layouts), &bare)
            .map(|size| size as i64)
    }

    pub(crate) fn normalize(name: &str) -> String {
        name.replace('_', "").to_lowercase()
    }
}
