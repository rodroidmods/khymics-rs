//! Port of `Khymics.Decompiler/Metadata/Il2CppTypeGraph.cs`.
//!
//! Decodes `Il2CppType` values from `MetadataRegistration.types`. The C# holds an
//! `ElfImage?`; Rust borrows it for the graph's lifetime.

use std::collections::HashMap;
use std::sync::Mutex;

use khymics_core::model::safe_numerics;

use super::fact_models::RegistrationTable;
use super::il2cpp_type_bitfield::Il2CppTypeBitfield;
use crate::binary::elf_image::ElfImage;

/// `Il2CppTypeNode`.
#[derive(Clone, Debug, PartialEq)]
pub struct Il2CppTypeNode {
    pub kind: i32,
    pub by_ref: bool,
    pub attributes: i32,
    pub type_definition_index: Option<i32>,
    pub element: Option<Box<Il2CppTypeNode>>,
    pub array_rank: i32,
    pub generic_parameter_index: Option<i32>,
    pub generic_arguments: Vec<Il2CppTypeNode>,
    pub modifier_type_definition_index: Option<i32>,
}

impl Il2CppTypeNode {
    pub fn new(kind: i32, by_ref: bool, attributes: i32) -> Self {
        Self {
            kind,
            by_ref,
            attributes,
            type_definition_index: None,
            element: None,
            array_rank: 0,
            generic_parameter_index: None,
            generic_arguments: Vec::new(),
            modifier_type_definition_index: None,
        }
    }

    pub fn arguments(&self) -> &[Il2CppTypeNode] {
        &self.generic_arguments
    }
}

pub const VOID: i32 = 0x01;
pub const PTR: i32 = 0x0F;
pub const BY_REF_KIND: i32 = 0x10;
pub const VALUE_TYPE: i32 = 0x11;
pub const CLASS: i32 = 0x12;
pub const VAR: i32 = 0x13;
pub const ARRAY: i32 = 0x14;
pub const GENERIC_INSTANCE: i32 = 0x15;
pub const TYPED_BY_REF: i32 = 0x16;
pub const FUNCTION_POINTER: i32 = 0x1B;
pub const SZ_ARRAY: i32 = 0x1D;
pub const M_VAR: i32 = 0x1E;
pub const C_MOD_REQD: i32 = 0x1F;
pub const C_MOD_OPT: i32 = 0x20;

const MAXIMUM_DEPTH: i32 = 64;
const MAXIMUM_GENERIC_ARGUMENTS: u32 = 32;

/// `Il2CppTypeGraph`.
pub struct Il2CppTypeGraph<'a> {
    image: Option<&'a ElfImage>,
    table: u64,
    count: i32,
    type_definitions: i32,
    by_ref_bit: i32,
    cache: Mutex<HashMap<i32, Option<Il2CppTypeNode>>>,
}

impl<'a> Il2CppTypeGraph<'a> {
    /// `FromSynthetic`.
    pub fn from_synthetic(nodes: HashMap<i32, Il2CppTypeNode>) -> Self {
        let count = match nodes.keys().max() {
            Some(max) => max + 1,
            None => 0,
        };
        Self {
            image: None,
            table: 0,
            count,
            type_definitions: 0,
            by_ref_bit: 0,
            cache: Mutex::new(nodes.into_iter().map(|(k, v)| (k, Some(v))).collect()),
        }
    }

    pub fn new(image: &'a ElfImage, types: RegistrationTable, type_definitions: i32) -> Self {
        let count = if types.count > i32::MAX as u64 {
            0
        } else {
            types.count as i32
        };
        let by_ref_bit = Il2CppTypeBitfield::detect(image, types.address, count);
        Self {
            image: Some(image),
            table: types.address,
            count,
            type_definitions,
            by_ref_bit,
            cache: Mutex::new(HashMap::new()),
        }
    }

    pub fn count(&self) -> i32 {
        self.count
    }

    /// Decode by metadata `TypeIndex`.
    pub fn decode(&self, type_index: i32) -> Option<Il2CppTypeNode> {
        if type_index < 0 || type_index >= self.count {
            return None;
        }

        {
            let guard = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(cached) = guard.get(&type_index) {
                return cached.clone();
            }
        }

        let image = self.image?;

        let slot_disp =
            safe_numerics::try_mul_uint64(type_index as u64, image.pointer_size() as u64)?;
        let slot = safe_numerics::try_add_uint64(self.table, slot_disp)?;

        let node = if image.try_read_pointer(slot).is_some() {
            self.decode_at(self.pointer(slot), 0)
        } else {
            None
        };

        let mut guard = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.insert(type_index, node.clone());
        node
    }

    /// Decode by `Il2CppType*` address. Recursion depth is bounded.
    pub fn decode_at(&self, address: u64, depth: i32) -> Option<Il2CppTypeNode> {
        let image = self.image?;
        if address == 0 || depth >= MAXIMUM_DEPTH {
            return None;
        }
        let bits_address =
            safe_numerics::try_add_uint64(address, image.pointer_size() as u64)?;
        let bits = image.try_read_uint32(bits_address)?;

        let kind = ((bits >> 16) & 0xFF) as i32;
        let attributes = (bits & 0xFFFF) as i32;
        let by_ref = Il2CppTypeBitfield::is_by_ref(bits, self.by_ref_bit);
        let data = self.data(address);
        match kind {
            CLASS | VALUE_TYPE => self.definition(kind, by_ref, attributes, data),
            PTR | BY_REF_KIND | SZ_ARRAY | C_MOD_REQD | C_MOD_OPT => {
                let mut node = Il2CppTypeNode::new(kind, by_ref, attributes);
                node.element = self.decode_at(data, depth + 1).map(Box::new);
                Some(node)
            }
            ARRAY => self.multi_dimensional(by_ref, attributes, data, depth),
            VAR | M_VAR => {
                let mut node = Il2CppTypeNode::new(kind, by_ref, attributes);
                node.generic_parameter_index = Some(data as u32 as i32);
                Some(node)
            }
            GENERIC_INSTANCE => self.instance(by_ref, attributes, data, depth),
            FUNCTION_POINTER => Some(Il2CppTypeNode::new(FUNCTION_POINTER, by_ref, attributes)),
            _ => Some(Il2CppTypeNode::new(kind, by_ref, attributes)),
        }
    }

    fn data(&self, address: u64) -> u64 {
        self.pointer(address)
    }

    fn pointer(&self, address: u64) -> u64 {
        let Some(image) = self.image else {
            return 0;
        };
        if let Some(relocated) = image.try_read_relocated_pointer(address) {
            if relocated != 0 {
                return relocated;
            }
        }
        image.try_read_pointer(address).unwrap_or(0)
    }

    fn definition(
        &self,
        kind: i32,
        by_ref: bool,
        attributes: i32,
        data: u64,
    ) -> Option<Il2CppTypeNode> {
        let index = data as u32 as i32;
        if index >= 0 && index < self.type_definitions {
            let mut node = Il2CppTypeNode::new(kind, by_ref, attributes);
            node.type_definition_index = Some(index);
            Some(node)
        } else {
            None
        }
    }

    fn multi_dimensional(
        &self,
        by_ref: bool,
        attributes: i32,
        data: u64,
        depth: i32,
    ) -> Option<Il2CppTypeNode> {
        let image = self.image?;
        if data == 0 {
            return None;
        }
        let rank_addr = safe_numerics::try_add_uint64(data, image.pointer_size() as u64)?;
        let word = image.try_read_uint32(rank_addr)?;
        let rank = (word & 0xFF) as i32;
        let mut node = Il2CppTypeNode::new(ARRAY, by_ref, attributes);
        node.element = self.decode_at(self.pointer(data), depth + 1).map(Box::new);
        node.array_rank = if rank < 1 { 1 } else { rank };
        Some(node)
    }

    fn instance(
        &self,
        by_ref: bool,
        attributes: i32,
        data: u64,
        depth: i32,
    ) -> Option<Il2CppTypeNode> {
        let image = self.image?;
        if data == 0 {
            return None;
        }

        let pointer = image.pointer_size() as u64;
        let definition_index = if image.try_get_relocation_target(data).is_none()
            && image
                .try_read_uint32(data)
                .map(|raw| raw < self.type_definitions as u32)
                .unwrap_or(false)
        {
            image.try_read_uint32(data).map(|raw| raw as i32)
        } else {
            self.decode_at(self.pointer(data), depth + 1)
                .and_then(|node| node.type_definition_index)
        };
        let definition_index = definition_index?;

        let mut arguments: Vec<Il2CppTypeNode> = Vec::new();
        if let Some(instance_slot) = safe_numerics::try_add_uint64(data, pointer) {
            let instance = self.pointer(instance_slot);
            if instance != 0 {
                if let Some(argc) = image.try_read_uint32(instance) {
                    if argc > 0 && argc <= MAXIMUM_GENERIC_ARGUMENTS {
                        if let Some(argv_slot) = safe_numerics::try_add_uint64(instance, pointer) {
                            let argv = self.pointer(argv_slot);
                            let mut builder = Vec::with_capacity(argc as usize);
                            let mut index = 0u32;
                            while argv != 0 && index < argc {
                                let Some(elem_disp) =
                                    safe_numerics::try_mul_uint64(index as u64, pointer)
                                else {
                                    break;
                                };
                                let Some(slot) = safe_numerics::try_add_uint64(argv, elem_disp)
                                else {
                                    break;
                                };
                                if let Some(argument) =
                                    self.decode_at(self.pointer(slot), depth + 1)
                                {
                                    builder.push(argument);
                                }
                                index += 1;
                            }
                            if builder.len() == argc as usize {
                                arguments = builder;
                            }
                        }
                    }
                }
            }
        }

        let mut node = Il2CppTypeNode::new(GENERIC_INSTANCE, by_ref, attributes);
        node.type_definition_index = Some(definition_index);
        node.generic_arguments = arguments;
        Some(node)
    }
}
