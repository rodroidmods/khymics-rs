//! Port of `Khymics.Decompiler/Emit/EnumMemberNamer.cs` (480 lines).
//!
//! `IEnumMemberNamer` itself is **not** redefined here: the established Rust
//! face lives in `khymics_passes::structuring::structuring_options`
//! (`is_enum` / `try_name -> Option<Arc<str>>` / `try_combination ->
//! Option<Arc<[Arc<str>]>>` / `underlying -> Option<(i32, bool)>`), and this
//! file implements that trait on [`EnumMemberNamer`].
//!
//! Deviations:
//! - C# `Bits(object?)` is ported as [`EnumMemberNamer::bits`] over
//!   `BlobValue` (metadata constants) plus [`EnumMemberNamer::bits_const_value`]
//!   over the IR `ConstValue`. The C# fallback arm (`Convert.ToUInt64`
//!   conversion of float/string boxed values) is not reproduced — the closed
//!   Rust constant types model exactly the integer/bool/char arms the switch
//!   names first, matching the existing local mirror in
//!   `csharp_type_shell_emitter.rs` (`blob_bits`).
//! - C# `TryMemberOf(..., object? value, out string)` becomes
//!   [`EnumMemberNamer::try_member_of`] over `&BlobValue` (+ a
//!   `ConstValue` twin [`EnumMemberNamer::try_member_of_const_value`]),
//!   returning `Option<String>` instead of `bool`+`out`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::ConstValue;
use khymics_core::model::TypeKey;
use khymics_frontend::metadata::metadata_blob_reader::{BlobValue, MetadataBlobReader};
use khymics_frontend::metadata::metadata_members::{
    MetadataFieldMember, MetadataMemberModel, MetadataTypeMembers,
};
use khymics_frontend::metadata::metadata_type_naming::MetadataTypeNaming;
use khymics_passes::structuring::structuring_options::IEnumMemberNamer;

/// C# `public sealed class EnumMemberNamer : IEnumMemberNamer`.
#[derive(Debug, Default)]
pub struct EnumMemberNamer {
    types: HashSet<TypeKey>,
    full_names: HashSet<String>,
    by_key: HashMap<(TypeKey, u64), Arc<str>>,
    by_name: HashMap<(String, u64), Arc<str>>,
    members: HashMap<String, Vec<(u64, Arc<str>)>>,
    flags: HashSet<String>,
    underlying_by_key: HashMap<TypeKey, (i32, bool)>,
    underlying: HashMap<String, (i32, bool)>,
    ambiguous_full_names: HashSet<String>,
}

impl EnumMemberNamer {
    /// C# ctor `(IEnumerable<(TypeKey, ulong, string)> members, IEnumerable<TypeKey>? flags)`.
    pub fn new(
        members: impl IntoIterator<Item = (TypeKey, u64, Arc<str>)>,
        flags: Option<impl IntoIterator<Item = TypeKey>>,
    ) -> Self {
        let mut namer = EnumMemberNamer {
            flags: flags
                .map(|flags| {
                    flags
                        .into_iter()
                        .map(|ty| normalize_nested_name(&ty.full_name()))
                        .collect()
                })
                .unwrap_or_default(),
            ..Default::default()
        };
        let mut assembly_by_full_name: HashMap<String, Arc<str>> = HashMap::new();
        for (ty, value, name) in members {
            if name.is_empty() || name.as_ref() == "value__" {
                continue;
            }
            let full = normalize_nested_name(&ty.full_name());
            namer.types.insert(ty.clone());
            namer.full_names.insert(full.clone());
            if !ty.assembly.is_empty() {
                match assembly_by_full_name.get(&full) {
                    Some(existing)
                        if !Arc::ptr_eq(existing, &ty.assembly) && **existing != *ty.assembly =>
                    {
                        namer.ambiguous_full_names.insert(full.clone());
                    }
                    _ => {
                        assembly_by_full_name.insert(full.clone(), ty.assembly.clone());
                    }
                }
            }
            namer
                .by_key
                .entry((ty, value))
                .or_insert_with(|| name.clone());
            if !namer.by_name.contains_key(&(full.clone(), value)) {
                namer.by_name.insert((full.clone(), value), name.clone());
                namer.members.entry(full).or_default().push((value, name));
            }
        }
        namer
    }

    /// C# `FromMetadata(MetadataMemberModel, MetadataTypeNaming, IReadOnlySet<int>? flags)`.
    pub fn from_metadata<'m, 'g>(
        model: &'m MetadataMemberModel,
        naming: &MetadataTypeNaming<'m, 'g>,
        flags: Option<&HashSet<i32>>,
    ) -> Self {
        let by_index: HashMap<i32, &MetadataTypeMembers> =
            model.types.iter().map(|ty| (ty.index, ty)).collect();
        let declaring_types = model.declaring_types();
        let mut members: Vec<(TypeKey, u64, Arc<str>)> = Vec::new();
        let mut flagged: Vec<TypeKey> = Vec::new();
        let mut underlying: Vec<(TypeKey, (i32, bool))> = Vec::new();
        for ty in &model.types {
            if !ty.is_enum() {
                continue;
            }
            let simple = MetadataTypeNaming::simple(&ty.name);
            let storage = fields_of(model, ty)
                .iter()
                .find(|field| field.name == "value__")
                .and_then(|field| underlying_of(&naming.render(field.type_index)));
            for key in enum_keys(model, ty, &by_index, &declaring_types, &simple) {
                if flags.is_some_and(|set| set.contains(&ty.index)) {
                    flagged.push(key.clone());
                }
                if let Some(known) = storage {
                    underlying.push((key.clone(), known));
                }
                for field in fields_of(model, ty) {
                    if field.name == "value__" || field.name.is_empty() {
                        continue;
                    }
                    let Some(value) = naming
                        .field_constant(field.index)
                        .as_ref()
                        .and_then(Self::bits)
                        .or_else(|| try_compressed_enum_bits(model, field.index))
                    else {
                        continue;
                    };
                    members.push((key.clone(), value, Arc::from(field.name.as_str())));
                }
            }
        }
        let mut namer = EnumMemberNamer::new(members, Some(flagged));
        for (key, known) in underlying {
            namer.underlying_by_key.entry(key.clone()).or_insert(known);
            namer
                .underlying
                .entry(normalize_nested_name(&key.full_name()))
                .or_insert(known);
        }
        namer
    }

    /// C# `TryMemberOf(model, naming, type, object? value, out string)` over a
    /// metadata blob constant.
    pub fn try_member_of(
        model: &MetadataMemberModel,
        naming: &MetadataTypeNaming,
        ty: &MetadataTypeMembers,
        value: &BlobValue,
    ) -> Option<String> {
        let wanted = Self::bits(value)?;
        Self::try_member_of_bits(model, naming, ty, wanted)
    }

    /// `TryMemberOf` over an IR constant (same bits rule as C# `Bits`).
    pub fn try_member_of_const_value(
        model: &MetadataMemberModel,
        naming: &MetadataTypeNaming,
        ty: &MetadataTypeMembers,
        value: &ConstValue,
    ) -> Option<String> {
        let wanted = Self::bits_const_value(value)?;
        Self::try_member_of_bits(model, naming, ty, wanted)
    }

    fn try_member_of_bits(
        model: &MetadataMemberModel,
        naming: &MetadataTypeNaming,
        ty: &MetadataTypeMembers,
        wanted: u64,
    ) -> Option<String> {
        if !ty.is_enum() {
            return None;
        }
        for field in fields_of(model, ty) {
            if field.name == "value__" || field.name.is_empty() {
                continue;
            }
            let bits = naming
                .field_constant(field.index)
                .as_ref()
                .and_then(Self::bits)
                .or_else(|| try_compressed_enum_bits(model, field.index));
            if bits == Some(wanted) {
                return Some(field.name.clone());
            }
        }
        None
    }

    /// C# `internal static ulong? Bits(object?)` over a metadata blob value:
    /// bool/char/integer arms, each truncated to its boxed width
    /// (sbyte→byte, short→ushort, int→uint, long→ulong bits).
    pub fn bits(value: &BlobValue) -> Option<u64> {
        Some(match value {
            BlobValue::Bool(truth) => {
                if *truth {
                    1
                } else {
                    0
                }
            }
            BlobValue::Char(character) => *character as u64,
            BlobValue::SByte(number) => (*number as u8) as u64,
            BlobValue::Byte(number) => *number as u64,
            BlobValue::Int16(number) => (*number as u16) as u64,
            BlobValue::UInt16(number) => *number as u64,
            BlobValue::Int32(number) => (*number as u32) as u64,
            BlobValue::UInt32(number) => *number as u64,
            BlobValue::Int64(number) => *number as u64,
            BlobValue::UInt64(number) => *number,
            BlobValue::Single(_) | BlobValue::Double(_) | BlobValue::String(_) => return None,
        })
    }

    /// `Bits` over the IR constant shape (same truncations).
    pub fn bits_const_value(value: &ConstValue) -> Option<u64> {
        Some(match value {
            ConstValue::Bool(truth) => {
                if *truth {
                    1
                } else {
                    0
                }
            }
            ConstValue::Char(character) => *character as u64,
            ConstValue::I8(number) => (*number as u8) as u64,
            ConstValue::U8(number) => *number as u64,
            ConstValue::I16(number) => (*number as u16) as u64,
            ConstValue::U16(number) => *number as u64,
            ConstValue::I32(number) => (*number as u32) as u64,
            ConstValue::U32(number) => *number as u64,
            ConstValue::I64(number) => *number as u64,
            ConstValue::U64(number) => *number,
            _ => return None,
        })
    }
}

impl IEnumMemberNamer for EnumMemberNamer {
    fn is_enum(&self, ty: &TypeKey) -> bool {
        self.types.contains(ty)
            || self
                .full_names
                .contains(&normalize_nested_name(&ty.full_name()))
    }

    fn try_name(&self, ty: &TypeKey, value: u64) -> Option<Arc<str>> {
        let full = normalize_nested_name(&ty.full_name());
        let allow_by_name = ty.assembly.is_empty() || !self.ambiguous_full_names.contains(&full);
        let lookup = |candidate: u64| -> Option<Arc<str>> {
            match self.by_key.get(&(ty.clone(), candidate)) {
                Some(name) => Some(name.clone()),
                None if allow_by_name => self.by_name.get(&(full.clone(), candidate)).cloned(),
                None => None,
            }
        };
        if let Some(name) = lookup(value) {
            return Some(name);
        }
        // Strict truncation to the underlying width (64-bit never truncates).
        match self.underlying(ty) {
            Some((64, _)) => return None,
            Some((8, _))
                if (value >> 8) == 0x00FF_FFFF_FFFF_FFFF || (value >> 8) == 0x00FF_FFFF =>
            {
                return lookup(value & 0xFF);
            }
            Some((16, _))
                if (value >> 16) == 0x0000_FFFF_FFFF_FFFF || (value >> 16) == 0x0000_FFFF =>
            {
                return lookup(value & 0xFFFF);
            }
            _ => {}
        }
        if value >> 32 == 0xFFFF_FFFF {
            lookup(value & 0xFFFF_FFFF)
        } else {
            None
        }
    }

    fn try_combination(&self, ty: &TypeKey, value: u64) -> Option<Arc<[Arc<str>]>> {
        let full = normalize_nested_name(&ty.full_name());
        if value == 0 || !self.flags.contains(&full) {
            return None;
        }
        let members = self.members.get(&full)?;
        let mut rest = value;
        let mut taken: Vec<(u64, Arc<str>)> = Vec::new();
        let mut ordered: Vec<&(u64, Arc<str>)> =
            members.iter().filter(|item| item.0 != 0).collect();
        // C# OrderByDescending (stable).
        ordered.sort_by(|a, b| b.0.cmp(&a.0));
        for member in ordered {
            if member.0 & rest == member.0 {
                taken.push((member.0, member.1.clone()));
                rest &= !member.0;
            }
        }
        if rest != 0 || taken.len() < 2 {
            return None;
        }
        taken.sort_by(|a, b| a.0.cmp(&b.0));
        Some(Arc::from(
            taken.into_iter().map(|(_, name)| name).collect::<Vec<_>>(),
        ))
    }

    fn underlying(&self, ty: &TypeKey) -> Option<(i32, bool)> {
        if let Some(exact) = self.underlying_by_key.get(ty) {
            return Some(*exact);
        }
        let full = normalize_nested_name(&ty.full_name());
        if !ty.assembly.is_empty() && self.ambiguous_full_names.contains(&full) {
            return None;
        }
        self.underlying.get(&full).copied()
    }
}

/// C# `UnderlyingOf`: `value__` type name → (width, signed).
fn underlying_of(rendered: &str) -> Option<(i32, bool)> {
    Some(match rendered {
        "sbyte" | "System.SByte" => (8, true),
        "byte" | "System.Byte" => (8, false),
        "short" | "System.Int16" => (16, true),
        "ushort" | "System.UInt16" | "char" | "System.Char" => (16, false),
        "int" | "System.Int32" => (32, true),
        "uint" | "System.UInt32" => (32, false),
        "long" | "System.Int64" => (64, true),
        "ulong" | "System.UInt64" => (64, false),
        _ => return None,
    })
}

fn enum_keys(
    model: &MetadataMemberModel,
    ty: &MetadataTypeMembers,
    by_index: &HashMap<i32, &MetadataTypeMembers>,
    declaring_types: &IndexMap<i32, i32>,
    simple: &str,
) -> Vec<TypeKey> {
    let image = image_name(model, ty.index);
    let mut seen: HashSet<String> = HashSet::new();
    let mut keys = Vec::new();
    let mut add = |ns: &str, name: &str, keys: &mut Vec<TypeKey>| {
        if seen.insert(format!("{ns}\0{name}")) {
            keys.push(TypeKey::new(
                image.clone(),
                ns.to_string(),
                name.to_string(),
            ));
        }
    };
    add(&ty.namespace, simple, &mut keys);
    let nested = nested_namespace(ty, by_index, declaring_types, &mut HashSet::new());
    add(&nested, simple, &mut keys);
    if simple.contains(['/', '+']) {
        let parts: Vec<&str> = simple
            .split(['/', '+'])
            .filter(|part| !part.is_empty())
            .collect();
        if let Some((name, head_parts)) = parts.split_last() {
            let head = head_parts.join(".");
            let ns = if nested.is_empty() {
                head
            } else {
                format!("{nested}.{head}")
            };
            add(&ns, name, &mut keys);
        }
    }
    keys
}

fn nested_namespace(
    ty: &MetadataTypeMembers,
    by_index: &HashMap<i32, &MetadataTypeMembers>,
    declaring_types: &IndexMap<i32, i32>,
    visiting: &mut HashSet<i32>,
) -> String {
    let Some(parent_index) = declaring_types.get(&ty.index) else {
        return ty.namespace.clone();
    };
    if *parent_index == ty.index || !visiting.insert(ty.index) {
        return ty.namespace.clone();
    }
    let Some(parent) = by_index.get(parent_index) else {
        return ty.namespace.clone();
    };
    let parent_ns = nested_namespace(parent, by_index, declaring_types, visiting);
    let parent_name = MetadataTypeNaming::simple(&parent.name)
        .replace('/', ".")
        .replace('+', ".");
    if parent_ns.is_empty() {
        parent_name
    } else {
        format!("{parent_ns}.{parent_name}")
    }
}

/// C# `NormalizeNestedName`: `/`/`+` → `.`, strip `` `N `` arity suffixes
/// when everything after the backtick on a segment is digits.
pub fn normalize_nested_name(full_name: &str) -> String {
    if full_name.is_empty() {
        return String::new();
    }
    let normalized = full_name.replace('/', ".").replace('+', ".");
    if !normalized.contains('`') {
        return normalized;
    }
    normalized
        .split('.')
        .map(|part| match part.find('`') {
            Some(tick)
                if tick > 0
                    && tick + 1 < part.len()
                    && part[tick + 1..].chars().all(|c| c.is_ascii_digit()) =>
            {
                part[..tick].to_string()
            }
            _ => part.to_string(),
        })
        .collect::<Vec<_>>()
        .join(".")
}

fn try_compressed_enum_bits(model: &MetadataMemberModel, field_index: i32) -> Option<u64> {
    if model.version < 29 {
        return None;
    }
    let def = model.field_defaults.get(&field_index)?;
    if def.data_index < 0 || def.data_index as usize >= model.default_value_data.len() {
        return None;
    }
    let mut number: i32 = 0;
    let mut consumed: i32 = 0;
    if !MetadataBlobReader::try_read_compressed_int32(
        &model.default_value_data[def.data_index as usize..],
        &mut number,
        &mut consumed,
    ) {
        return None;
    }
    Some((number as u32) as u64)
}

fn fields_of(model: &MetadataMemberModel, ty: &MetadataTypeMembers) -> Vec<MetadataFieldMember> {
    let mut out = Vec::new();
    let end = ty.fields.start.saturating_add(ty.fields.count);
    let mut index = ty.fields.start;
    while index < end {
        if index >= 0 && (index as usize) < model.fields.len() {
            out.push(model.fields[index as usize].clone());
        }
        index += 1;
    }
    out
}

fn image_name(model: &MetadataMemberModel, type_index: i32) -> String {
    for image in &model.images {
        if type_index >= image.type_start && type_index < image.type_start + image.type_count {
            return image.name.clone();
        }
    }
    String::new()
}
