//! Port of `Khymics.Decompiler/Analysis/Specialization/RuntimeClassImage.cs`.
//!
//! `Il2CppClass` 的「像」：按「结构成员表 + 形状」回答某个位移上哪些位已知。
//! NOTE(port): `RuntimeStructureModel.Normalize` 在 frontend 里是 `pub(crate)`，
//! 这里镜像同一实现（去下划线、转小写）。

use indexmap::IndexMap;
use khymics_frontend::profiles::il2cpp_runtime_layout::Il2CppRuntimeLayout;
use khymics_frontend::profiles::runtime_structure_model::{
    RuntimeStructure, RuntimeStructureMember,
};

fn normalize(name: &str) -> String {
    name.replace('_', "").to_lowercase()
}

/// 一段存储里已知的位：`mask` 为 1 的位上的值是 `value` 的对应位，其余位不知道。
/// `non_zero`：整颗 64 位值不是 0；只对 64 位宽的值有意义，截断之后不再成立。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct KnownBits {
    pub value: u64,
    pub mask: u64,
    pub non_zero: bool,
}

impl KnownBits {
    pub fn new(value: u64, mask: u64) -> Self {
        Self {
            value,
            mask,
            non_zero: false,
        }
    }

    pub fn covers(&self, demanded: u64) -> bool {
        (demanded & !self.mask) == 0
    }
}

/// 一个类型在当前实例化里的形状。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClassShape {
    pub is_value_type: bool,
    pub value_size: Option<i32>,
    pub is_array: bool,
    pub element_size: Option<i32>,
    pub array_rank: Option<i32>,
    pub is_enum: Option<bool>,
    pub is_nullable: Option<bool>,
    pub is_by_ref_like: Option<bool>,
    pub is_generic_definition: Option<bool>,
    pub has_inline_array: Option<bool>,
}

impl ClassShape {
    pub fn new(is_value_type: bool, value_size: Option<i32>) -> Self {
        Self {
            is_value_type,
            value_size,
            is_array: false,
            element_size: None,
            array_rank: None,
            is_enum: None,
            is_nullable: None,
            is_by_ref_like: None,
            is_generic_definition: None,
            has_inline_array: None,
        }
    }
}

/// 一个标量成员（非位域，宽 1..=8）：位移、宽、位掩码。
#[derive(Clone, Copy, Debug)]
struct ScalarUnit {
    offset: i64,
    size: i32,
    mask: u64,
}

impl ScalarUnit {
    fn of(member: &RuntimeStructureMember) -> Self {
        Self {
            offset: member.offset,
            size: member.size,
            mask: member.unit_mask(),
        }
    }
}

/// `Il2CppClass` 里的一组位域：按形状填已知位。
#[derive(Clone, Debug, Default)]
struct KlassBitGroup {
    offset: i64,
    size: i32,
    enum_type: u64,
    nullable_type: u64,
    is_by_ref_like: u64,
    is_generic: u64,
    has_inline_array: u64,
}

/// `Il2CppType` 里的一组位域：`valuetype` 按 `shape.is_value_type` 填，
/// 其余（`byref` / `pinned` / `nummods` / `attrs`）恒为 0。
#[derive(Clone, Copy, Debug, Default)]
struct ByValBitGroup {
    offset: i64,
    size: i32,
    value_type: u64,
    other: u64,
}

pub struct RuntimeClassImage {
    class_fields: Option<i64>,
    field_info: Option<(i64, RuntimeStructureMember)>,
    element_size: Option<ScalarUnit>,
    stack_slot_size: Option<ScalarUnit>,
    instance_size: Option<ScalarUnit>,
    rank: Option<ScalarUnit>,
    klass_groups: Vec<KlassBitGroup>,
    byval_offset: Option<i64>,
    byval_groups: Vec<ByValBitGroup>,
    pointer_size: i64,
    object_header: i64,
}

impl RuntimeClassImage {
    fn new(
        klass: RuntimeStructure,
        ty: Option<RuntimeStructure>,
        field: Option<RuntimeStructure>,
        pointer_size: i64,
        object_header: i64,
    ) -> Self {
        let class_fields = match klass.member("fields") {
            Some(fields) if !fields.is_bit_field() => Some(fields.offset),
            _ => None,
        };
        let field_info = field.as_ref().and_then(|info| {
            if info.size() <= 0 {
                return None;
            }
            let offset = info.member("offset")?;
            if offset.is_bit_field() || !(offset.size > 0 && offset.size <= 8) {
                return None;
            }
            Some((info.size(), offset.clone()))
        });
        let scalar = |name: &str| -> Option<ScalarUnit> {
            match klass.member(name) {
                Some(member)
                    if !member.is_bit_field() && member.size > 0 && member.size <= 8 =>
                {
                    Some(ScalarUnit::of(member))
                }
                _ => None,
            }
        };
        let mut klass_groups: Vec<KlassBitGroup> = Vec::new();
        for ((offset, size), members) in bit_field_groups(&klass) {
            let mut group = KlassBitGroup {
                offset,
                size,
                ..KlassBitGroup::default()
            };
            let mut known = false;
            for member in &members {
                let slot = match normalize(&member.name).as_str() {
                    "enumtype" => &mut group.enum_type,
                    "nullabletype" => &mut group.nullable_type,
                    "isbyreflike" => &mut group.is_by_ref_like,
                    "isgeneric" => &mut group.is_generic,
                    "hasinlinearray" => &mut group.has_inline_array,
                    _ => continue,
                };
                *slot |= member.unit_mask();
                known = true;
            }
            if known {
                klass_groups.push(group);
            }
        }
        let byval_offset = klass.member("byval_arg").map(|byval| byval.offset);
        let mut byval_groups: Vec<ByValBitGroup> = Vec::new();
        if let Some(ty) = &ty {
            for ((offset, size), members) in bit_field_groups(ty) {
                let mut group = ByValBitGroup {
                    offset,
                    size,
                    ..ByValBitGroup::default()
                };
                let mut known = false;
                for member in &members {
                    match normalize(&member.name).as_str() {
                        "valuetype" => {
                            group.value_type |= member.unit_mask();
                            known = true;
                        }
                        "byref" | "pinned" | "nummods" | "attrs" => {
                            group.other |= member.unit_mask();
                            known = true;
                        }
                        _ => {}
                    }
                }
                if known {
                    byval_groups.push(group);
                }
            }
        }
        Self {
            class_fields,
            field_info,
            element_size: scalar("element_size"),
            stack_slot_size: scalar("stack_slot_size"),
            instance_size: scalar("instance_size"),
            rank: scalar("rank"),
            klass_groups,
            byval_offset,
            byval_groups,
            pointer_size,
            object_header,
        }
    }

    pub fn create(layout: Option<&Il2CppRuntimeLayout>) -> Option<Self> {
        let layout = layout?;
        let model = layout.structures.as_ref()?;
        let klass = model.find("Il2CppClass")?.clone();
        let header = layout.object_header_size?;
        Some(Self::new(
            klass,
            model.find("Il2CppType").cloned(),
            model.find("FieldInfo").cloned(),
            layout.pointer_size,
            header,
        ))
    }

    /// `Il2CppClass.fields` 的位移。
    pub fn class_fields(&self) -> Option<i64> {
        self.class_fields
    }

    /// `FieldInfo` 的大小与它的 `offset` 成员。
    pub fn field_info(&self) -> Option<(i64, RuntimeStructureMember)> {
        self.field_info.clone()
    }

    /// 形状为 `shape` 的类，它的 `Il2CppClass` 在 `[offset, offset + size)` 上的已知位。
    pub fn member(
        &self,
        shape: &ClassShape,
        exact: bool,
        offset: i64,
        size: i32,
    ) -> Option<KnownBits> {
        if size <= 0 || size > 8 {
            return None;
        }
        let mut value: u64 = 0;
        let mut mask: u64 = 0;
        let mut absorb = |unit_offset: i64, unit_size: i32, unit_value: u64, unit_mask: u64| {
            for index in 0..size {
                let at = offset + index as i64 - unit_offset;
                if at < 0 || at >= unit_size as i64 {
                    continue;
                }
                let shift = at as i32 * 8;
                value |= ((unit_value >> shift) & 0xFF) << (index * 8);
                mask |= ((unit_mask >> shift) & 0xFF) << (index * 8);
            }
        };

        if shape.is_array
            && let Some(element) = shape.element_size
            && let Some(unit) = &self.element_size
        {
            absorb(unit.offset, unit.size, element as u64, unit.mask);
        }

        if exact {
            let value_size = if shape.is_value_type {
                shape.value_size.map(|size| size as i64)
            } else {
                Some(self.pointer_size)
            };
            if let Some(slot) = value_size
                && let Some(unit) = &self.stack_slot_size
            {
                absorb(unit.offset, unit.size, slot as u64, unit.mask);
            }

            if shape.is_value_type
                && let Some(unboxed) = shape.value_size
                && let Some(unit) = &self.instance_size
            {
                absorb(
                    unit.offset,
                    unit.size,
                    (unboxed as i64 + self.object_header) as u64,
                    unit.mask,
                );
            }

            // Il2CppClass.rank：数组类是维数（一维为 1），非数组类恒为 0。
            if let Some(unit) = &self.rank {
                if shape.is_array
                    && let Some(array_rank) = shape.array_rank
                    && array_rank > 0
                {
                    absorb(unit.offset, unit.size, array_rank as u64, unit.mask);
                } else if !shape.is_array {
                    absorb(unit.offset, unit.size, 0, unit.mask);
                }
            }

            let is_enum = if shape.is_value_type {
                shape.is_enum.unwrap_or(false)
            } else {
                false
            };
            let is_nullable = if shape.is_value_type {
                shape.is_nullable.unwrap_or(false)
            } else {
                false
            };
            let is_by_ref_like = if shape.is_value_type {
                shape.is_by_ref_like.unwrap_or(false)
            } else {
                false
            };
            let is_generic = shape.is_generic_definition.unwrap_or(false);
            let has_inline_array = if shape.is_value_type {
                shape.has_inline_array.unwrap_or(false)
            } else {
                false
            };
            let known_bits = [
                (is_enum, shape.is_value_type && shape.is_enum.is_some() || !shape.is_value_type),
                (
                    is_nullable,
                    shape.is_value_type && shape.is_nullable.is_some() || !shape.is_value_type,
                ),
                (
                    is_by_ref_like,
                    shape.is_value_type && shape.is_by_ref_like.is_some() || !shape.is_value_type,
                ),
                (is_generic, shape.is_generic_definition.is_some()),
                (
                    has_inline_array,
                    shape.is_value_type && shape.has_inline_array.is_some() || !shape.is_value_type,
                ),
            ];
            for group in &self.klass_groups {
                let masks = [
                    group.enum_type,
                    group.nullable_type,
                    group.is_by_ref_like,
                    group.is_generic,
                    group.has_inline_array,
                ];
                let mut group_value: u64 = 0;
                let mut group_mask: u64 = 0;
                for (index, group_mask_bits) in masks.iter().enumerate() {
                    if *group_mask_bits == 0 || !known_bits[index].1 {
                        continue;
                    }
                    group_mask |= *group_mask_bits;
                    if known_bits[index].0 {
                        group_value |= *group_mask_bits;
                    }
                }
                if group_mask != 0 {
                    absorb(group.offset, group.size, group_value, group_mask);
                }
            }

            // byval_arg 是这个类自己的 Il2CppType。
            if let Some(byval_offset) = self.byval_offset {
                for group in &self.byval_groups {
                    let mut group_value: u64 = 0;
                    let mut group_mask: u64 = group.other;
                    if shape.is_value_type {
                        group_value |= group.value_type;
                    }
                    group_mask |= group.value_type;
                    if group_mask != 0 {
                        absorb(
                            byval_offset + group.offset,
                            group.size,
                            group_value,
                            group_mask,
                        );
                    }
                }
            }
        }

        if mask == 0 {
            None
        } else {
            Some(KnownBits::new(value & mask, mask))
        }
    }
}

fn bit_field_groups(
    structure: &RuntimeStructure,
) -> Vec<((i64, i32), Vec<RuntimeStructureMember>)> {
    let mut groups: IndexMap<(i64, i32), Vec<RuntimeStructureMember>> = IndexMap::new();
    for member in structure
        .members()
        .iter()
        .filter(|member| member.is_bit_field())
    {
        groups
            .entry((member.offset, member.size))
            .or_default()
            .push(member.clone());
    }
    groups.into_iter().collect()
}
