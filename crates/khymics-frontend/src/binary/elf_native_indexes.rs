//! Port of `Khymics.Decompiler/Binary/ElfNativeIndexes.cs`.
//!
//! The fields this file declares in C# live on the single [`ElfImage`] struct in
//! `elf_image.rs`; only the accessors and relocation decoding live here.

use super::elf_image::ElfImage;
use super::elf_models::{ElfMachine, ElfRelocation};

/// C# `PointerRelocationKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PointerRelocationKind {
    Relative,
    Absolute,
    SymbolSlot,
}

impl ElfImage {
    pub fn try_get_relocation(&self, address: u64) -> Option<&ElfRelocation> {
        self.relocations_by_offset.get(&address)
    }

    pub fn try_get_import_for_got_slot(&self, address: u64) -> Option<String> {
        self.imports_by_got_slot.get(&address).cloned()
    }

    pub fn try_read_relocated_pointer(&self, address: u64) -> Option<u64> {
        if let Some(value) = self.try_get_relocation_target(address) {
            return Some(value);
        }

        if let Some(value) = self.try_read_pointer(address) {
            return Some(value);
        }

        // BSS (inside PT_LOAD memsz but outside filesz) loads as zero; without a
        // RELATIVE relocation it is a null pointer.
        if self
            .load_segments
            .iter()
            .any(|segment| segment.contains_memory_address(address))
        {
            return Some(0);
        }

        None
    }

    pub fn read_relocated_pointer(
        &self,
        address: u64,
    ) -> Result<u64, super::error::BinaryImageError> {
        if let Some(value) = self.try_read_relocated_pointer(address) {
            return Ok(value);
        }

        Err(super::error::BinaryImageError::invalid_data(format!(
            "无法读取指针 0x{address:X}：不在 PT_LOAD。"
        )))
    }

    pub fn try_get_relocation_target(&self, address: u64) -> Option<u64> {
        let relocation = self.relocations_by_offset.get(&address)?;
        self.try_get_relocation_target_of(relocation)
    }

    /// Target of an already-fetched relocation: callers iterating
    /// `relocations` avoid the per-entry hash lookup into the offset index.
    pub fn try_get_relocation_target_of(&self, relocation: &ElfRelocation) -> Option<u64> {
        let address = relocation.offset;

        // The relocation type must be verified: R_AARCH64_NONE(0), IRELATIVE(1032,
        // resolver address is not a target), TLS(1028..1031) and COPY(1024) are all
        // not static pointer targets.
        let kind = self.try_classify_pointer_relocation(relocation.relocation_type)?;

        let addend = match relocation.addend {
            Some(addend) => addend,
            None => {
                // SHT_REL / RELR: the implicit addend lives at the relocated address;
                // it must never be silently dropped as zero.
                let implicit_word = self.try_read_pointer(address)?;
                implicit_word as i64
            }
        };

        if kind == PointerRelocationKind::Relative {
            if addend < 0 {
                return None;
            }

            return Some(addend as u64);
        }

        // Symbolic relocations (ABS64 / GLOB_DAT / JUMP_SLOT): target = symbol.Value + addend.
        // If SymbolIndex != 0 but SymbolValue is 0 (an external undefined import such as
        // __cxa_throw / puts), never return a fake target of 0.
        if relocation.symbol_index != 0 {
            if relocation.symbol_value != 0 {
                let symbol_value = relocation.symbol_value;
                if addend >= 0 {
                    let delta = addend as u64;
                    if symbol_value > u64::MAX - delta {
                        return None;
                    }

                    return Some(symbol_value + delta);
                }

                let delta = addend.unsigned_abs();
                if symbol_value < delta {
                    return None;
                }

                return Some(symbol_value - delta);
            }

            return None;
        }

        if kind == PointerRelocationKind::Absolute && addend >= 0 {
            return Some(addend as u64);
        }

        None
    }

    fn try_classify_pointer_relocation(
        &self,
        relocation_type: u32,
    ) -> Option<PointerRelocationKind> {
        if relocation_type == 0 {
            return None;
        }

        match self.machine {
            ElfMachine::AArch64 => match relocation_type {
                1027 => Some(PointerRelocationKind::Relative), // R_AARCH64_RELATIVE
                257 => Some(PointerRelocationKind::Absolute),  // R_AARCH64_ABS64
                1025 | 1026 => Some(PointerRelocationKind::SymbolSlot), // GLOB_DAT / JUMP_SLOT
                // Exclude R_AARCH64_COPY(1024), TLS(1028..1031), IRELATIVE(1032) and
                // other non-static-pointer relocations.
                _ => None,
            },
            ElfMachine::X64 => match relocation_type {
                8 => Some(PointerRelocationKind::Relative), // R_X86_64_RELATIVE
                1 => Some(PointerRelocationKind::Absolute), // R_X86_64_64
                6 | 7 => Some(PointerRelocationKind::SymbolSlot), // GLOB_DAT / JUMP_SLOT
                _ => None,
            },
            ElfMachine::Arm => match relocation_type {
                23 => Some(PointerRelocationKind::Relative), // R_ARM_RELATIVE
                2 => Some(PointerRelocationKind::Absolute),  // R_ARM_ABS32
                21 | 22 => Some(PointerRelocationKind::SymbolSlot), // GLOB_DAT / JUMP_SLOT
                _ => None,
            },
            _ => {
                if relocation_type == self.relative_relocation_type() {
                    Some(PointerRelocationKind::Relative)
                } else {
                    Some(PointerRelocationKind::Absolute)
                }
            }
        }
    }
}
