//! Port of `Khymics.Decompiler/Binary/ElfPltSymbols.cs`.
//!
//! AArch64 ELF `.plt` slots. The caller `bl` targets the stub address, not the
//! GOT slot.
//!
//! Each stub states which GOT slot it jumps through:
//! `adrp x16, page; ldr x17, [x16, #off]; add x16, x16, #off; br x17` (with BTI /
//! PAC it gains a leading `bti c` and an `autia1716` before `br`). The relocation
//! on that slot carries the import symbol — decode by stub, look up the symbol by
//! GOT slot, never rely on "stubs and .rela.plt correspond one-to-one in order".
//! Packers strip some imports from `.rela.plt` and bind them at runtime (Google
//! Play PairIP: 586 stubs but only 387 relocations, with memcpy / pthread_* among
//! the 200 removed), so stub count and relocation count disagree; counting in
//! order yields no names at all, and `__cxa_begin_catch` / `__cxa_end_catch` go
//! unrecognised, leaving every finally / catch landing site an unknown call.
//! Stubs whose relocation was removed have no name (the image holds no such fact)
//! and stay unknown external calls. Only when no stub decodes at all (another PLT
//! shape) does it fall back to counting `.rela.plt` in order: GNU has a 32-byte
//! resolver followed by 16-byte stubs.

use indexmap::IndexMap;

use super::elf_image::ElfImage;
use super::elf_models::{ElfAddressRange, ElfMachine, ElfSegmentPermissions};

pub const STUB_SIZE: i32 = 16;

const BRANCH_TARGET_IDENTIFICATION_C: u32 = 0xD503245F;
const BRANCH_TARGET_IDENTIFICATION_JC: u32 = 0xD50324DF;
const AUTHENTICATE_IA1716: u32 = 0xD503219F;
const BRANCH_X17: u32 = 0xD61F0220;
const BRANCH_X16: u32 = 0xD61F0200;
const BRANCH_AUTH_IA_ZERO_X16: u32 = 0xD61F0A1F; // braaz x16
const BRANCH_AUTH_IB_ZERO_X16: u32 = 0xD61F0E1F; // brabz x16
const BRANCH_AUTH_IA_X17_X16: u32 = 0xD71F0A30; // braa x17, x16
const BRANCH_AUTH_IB_X17_X16: u32 = 0xD71F0E30; // brab x17, x16

/// C# `ElfPltSymbols` static class.
pub struct ElfPltSymbols;

impl ElfPltSymbols {
    pub fn from_image(image: &ElfImage) -> IndexMap<u64, String> {
        if image.machine == ElfMachine::Arm {
            return Self::from_image_arm32(image);
        }
        if !image.plt_ranges.is_empty() {
            let mut decoded: IndexMap<u64, String> = IndexMap::new();
            for range in &image.plt_ranges {
                for (key, value) in Self::from_stubs(image, range) {
                    decoded.entry(key).or_insert(value);
                }
            }

            if !decoded.is_empty() {
                return decoded;
            }

            return match image.plt_range {
                Some(primary) => Self::from_order(image, &primary),
                None => decoded,
            };
        }

        if let Some(plt) = image.plt_range {
            let decoded = Self::from_stubs(image, &plt);
            return if !decoded.is_empty() {
                decoded
            } else {
                Self::from_order(image, &plt)
            };
        }

        // Section-stripped binaries have no `.plt` section header, but PT_DYNAMIC has
        // already recovered DT_JMPREL or the -z now GLOB_DAT import table: match
        // standard AArch64 PLT / .plt.got stub patterns in executable PT_LOAD
        // segments whose target hits an import GOT slot.
        if !image.plt_relocations.is_empty() || !image.imports_by_got_slot.is_empty() {
            let mut recovered: IndexMap<u64, String> = IndexMap::new();
            for segment in &image.load_segments {
                if !segment.permissions.has_flag(ElfSegmentPermissions::EXECUTE)
                    || segment.file_size < 12
                {
                    continue;
                }

                let range = ElfAddressRange::new(segment.virtual_address, segment.file_size);
                for (key, value) in Self::from_stubs(image, &range) {
                    recovered.entry(key).or_insert(value);
                }
            }

            if !recovered.is_empty() {
                return recovered;
            }
        }

        IndexMap::new()
    }

    /// AArch32 `.plt` slots: each stub is
    /// `add ip, pc, #imm1; add ip, ip, #imm2; ldr pc, [ip, #imm3]{!}` (12 bytes,
    /// padded to 16 with `0xd4d4d4d4` by lld), and the GOT slot it jumps through
    /// is `(entry + 8) + imm1 + imm2 ± imm3`.
    fn from_image_arm32(image: &ElfImage) -> IndexMap<u64, String> {
        let mut mapped: IndexMap<u64, String> = IndexMap::new();
        let ranges: Vec<ElfAddressRange> = if !image.plt_ranges.is_empty() {
            image.plt_ranges.clone()
        } else if let Some(plt) = image.plt_range.clone() {
            vec![plt]
        } else if !image.plt_relocations.is_empty() || !image.imports_by_got_slot.is_empty() {
            image
                .load_segments
                .iter()
                .filter(|segment| {
                    segment.permissions.has_flag(ElfSegmentPermissions::EXECUTE)
                        && segment.file_size >= 12
                })
                .map(|segment| ElfAddressRange::new(segment.virtual_address, segment.file_size))
                .collect()
        } else {
            return mapped;
        };

        for range in &ranges {
            let mut address = range.start;
            while range.contains(address) && range.contains(address.wrapping_add(11)) {
                if let Some((slot, entry)) = Self::try_stub_slot_arm32(image, range, address) {
                    if let Some(symbol) = image.try_get_import_for_got_slot(slot) {
                        let name = Self::strip_version(Some(&symbol));
                        if !name.is_empty() {
                            mapped.entry(entry).or_insert(name);
                        }
                    }
                }
                address = address.wrapping_add(4);
            }
        }
        if !mapped.is_empty() {
            Self::collect_arm32_veneers(image, &mut mapped);
        }
        mapped
    }

    /// AArch32 callers reach a PLT slot through a local thunk: either a plain
    /// `b <plt>` or the linker's far-jump veneer
    /// `movw ip, #lo; movt ip, #hi; add ip, ip, pc; bx ip`. Both carry the
    /// import's name, so map the thunk address to the same symbol.
    fn collect_arm32_veneers(image: &ElfImage, mapped: &mut IndexMap<u64, String>) {
        const CHUNK: u64 = 1 << 20;
        let word_at = |bytes: &[u8], offset: usize| -> u32 {
            u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ])
        };
        // A plain `b` thunk can sit before the far-jump veneer it branches to,
        // so keep scanning until a pass adds no new thunk names.
        for _ in 0..8 {
            let before = mapped.len();
            for segment in &image.load_segments {
                if !segment.permissions.has_flag(ElfSegmentPermissions::EXECUTE)
                    || segment.file_size < 16
                {
                    continue;
                }
                let start = segment.virtual_address;
                let size = segment.file_size;
                let mut offset = 0u64;
                while offset + 4 <= size {
                    let take = CHUNK.min(size - offset) as i32;
                    let Ok(bytes) = image.read_bytes(start.wrapping_add(offset), take) else {
                        break;
                    };
                    let mut index = 0usize;
                    while index + 4 <= bytes.len() {
                        let word = word_at(bytes, index);
                        let address = start.wrapping_add(offset).wrapping_add(index as u64);
                        if word & 0xFF00_0000 == 0xEA00_0000 {
                            let immediate = ((word & 0xFF_FFFF) as i32) << 8 >> 8;
                            let target = address
                                .wrapping_add(8)
                                .wrapping_add((immediate as i64 * 4) as u64);
                            if let Some(name) = mapped.get(&target).cloned() {
                                mapped.entry(address).or_insert(name);
                            }
                        }
                        if index + 16 <= bytes.len() && word & 0xFFF0_F000 == 0xE300_C000 {
                            let second = word_at(bytes, index + 4);
                            let third = word_at(bytes, index + 8);
                            let fourth = word_at(bytes, index + 12);
                            if second & 0xFFF0_F000 == 0xE340_C000
                                && third & 0xFFFF_F000 == 0xE08C_C000
                                && third & 0xF == 0xF
                                && fourth == 0xE12F_FF1C
                            {
                                let low = arm_mov_imm16(word);
                                let high = arm_mov_imm16(second);
                                let value = u64::from(low | (high << 16));
                                let target = address.wrapping_add(16).wrapping_add(value);
                                if let Some(name) = mapped.get(&target).cloned() {
                                    mapped.entry(address).or_insert(name);
                                }
                            }
                        }
                        index += 4;
                    }
                    offset += take as u64;
                }
            }
            if mapped.len() == before {
                break;
            }
        }
    }

    fn try_stub_slot_arm32(
        image: &ElfImage,
        plt: &ElfAddressRange,
        address: u64,
    ) -> Option<(u64, u64)> {
        if !plt.contains(address) {
            return None;
        }
        let first = image.try_read_uint32(address)?;
        let second = image.try_read_uint32(address.wrapping_add(4))?;
        let third = image.try_read_uint32(address.wrapping_add(8))?;
        if first & 0xFFFF_F000 != 0xE28F_C000 || second & 0xFFFF_F000 != 0xE28C_C000 {
            return None;
        }
        // `ldr pc, [ip, #imm]!` (pre-indexed writeback) or `ldr pc, [ip, #imm]`.
        if third & 0xFFFF_F000 != 0xE5BC_F000 && third & 0xFFFF_F000 != 0xE59C_F000 {
            return None;
        }
        let imm1 = u64::from(arm_rotate_immediate(first));
        let imm2 = u64::from(arm_rotate_immediate(second));
        let imm3 = u64::from(third & 0xFFF);
        let base = address.wrapping_add(8).wrapping_add(imm1).wrapping_add(imm2);
        let slot = if (third >> 23) & 1 != 0 {
            base.wrapping_add(imm3)
        } else {
            base.wrapping_sub(imm3)
        };
        Some((slot, address))
    }

    /// Scan `.plt` instruction by instruction: where a stub is recognised, take the
    /// symbol from the GOT slot it reads.
    fn from_stubs(image: &ElfImage, plt: &ElfAddressRange) -> IndexMap<u64, String> {
        let mut mapped: IndexMap<u64, String> = IndexMap::new();
        let mut address = plt.start;
        while plt.contains(address) && plt.contains(address.wrapping_add(11)) {
            if let Some((slot, entry)) = Self::try_stub_slot(image, plt, address) {
                if let Some(symbol) = image.try_get_import_for_got_slot(slot) {
                    let name = Self::strip_version(Some(&symbol));
                    if !name.is_empty() {
                        mapped.insert(entry, name);
                    }
                }
            }

            address = address.wrapping_add(4);
        }

        mapped
    }

    /// Whether `address` is a stub's `adrp x16`: supports both the standard 16-byte
    /// lazy PLT stub (including BTI `c`/`jc` and PAC `autia1716`/`braa`/`brab`) and
    /// the modern LLD `-z now` 12-byte `.plt.got` stub.
    pub fn try_stub_slot(
        image: &ElfImage,
        plt: &ElfAddressRange,
        address: u64,
    ) -> Option<(u64, u64)> {
        let mut entry = address;
        let adrp = image.try_read_uint32(address)?;
        if adrp & 0x9F00001F != 0x90000010 {
            return None;
        }

        let load = image.try_read_uint32(address.wrapping_add(4))?;
        let is_classic = load & 0xFFC003FF == 0xF9400211; // ldr x17, [x16, #imm]
        let is_plt_got = load & 0xFFC003FF == 0xF9400210; // ldr x16, [x16, #imm]
        if !is_classic && !is_plt_got {
            return None;
        }

        if is_plt_got {
            let br16 = image.try_read_uint32(address.wrapping_add(8))?;
            if !(br16 == BRANCH_X16
                || br16 == BRANCH_AUTH_IA_ZERO_X16
                || br16 == BRANCH_AUTH_IB_ZERO_X16)
            {
                return None;
            }
        } else {
            let add = image.try_read_uint32(address.wrapping_add(8))?;
            if add & 0xFFC003FF != 0x91000210 {
                return None;
            }

            let mut jump = image.try_read_uint32(address.wrapping_add(12))?;
            if jump == AUTHENTICATE_IA1716 {
                jump = image.try_read_uint32(address.wrapping_add(16))?;
                if jump != BRANCH_X17 {
                    return None;
                }
            } else if !(jump == BRANCH_X17
                || jump == BRANCH_AUTH_IA_X17_X16
                || jump == BRANCH_AUTH_IB_X17_X16)
            {
                return None;
            }
        }

        let high = ((adrp >> 5) & 0x7FFFF) as i64;
        let low = ((adrp >> 29) & 3) as i64;
        let mut pages = (high << 2) | low;
        if pages & (1i64 << 20) != 0 {
            pages -= 1i64 << 21;
        }

        let page = ((address & !0xFFF) as i64).wrapping_add(pages << 12) as u64;
        let slot = page.wrapping_add(u64::from((load >> 10) & 0xFFF) * 8);
        if address >= plt.start.wrapping_add(4) {
            if let Some(before) = image.try_read_uint32(address.wrapping_sub(4)) {
                if before == BRANCH_TARGET_IDENTIFICATION_C
                    || before == BRANCH_TARGET_IDENTIFICATION_JC
                {
                    entry = address.wrapping_sub(4);
                }
            }
        }

        Some((slot, entry))
    }

    fn from_order(image: &ElfImage, plt: &ElfAddressRange) -> IndexMap<u64, String> {
        if image.plt_relocations.is_empty() {
            return IndexMap::new();
        }

        let header = Self::header_size(plt.size, image.plt_relocations.len() as i32);
        if header < 0 {
            return IndexMap::new();
        }

        let mut mapped: IndexMap<u64, String> =
            IndexMap::with_capacity(image.plt_relocations.len());
        for (index, relocation) in image.plt_relocations.iter().enumerate() {
            let name = Self::strip_version(relocation.symbol_name.as_deref());
            if name.is_empty() {
                continue;
            }

            let address = plt
                .start
                .wrapping_add(header as u64)
                .wrapping_add(index as u64 * STUB_SIZE as u64);
            if !plt.contains(address) {
                continue;
            }

            mapped.insert(address, name);
        }

        mapped
    }

    pub fn header_size(plt_size: u64, relocation_count: i32) -> i32 {
        if relocation_count <= 0 {
            return -1;
        }

        let stubs = relocation_count as u64 * STUB_SIZE as u64;
        if plt_size == stubs + 32 {
            return 32;
        }

        if plt_size == stubs + 16 {
            return 16;
        }

        if plt_size == stubs {
            return 0;
        }

        -1
    }

    pub fn strip_version(symbol: Option<&str>) -> String {
        let Some(symbol) = symbol else {
            return String::new();
        };

        if symbol.is_empty() {
            return String::new();
        }

        match symbol.find('@') {
            Some(version) => symbol[..version].to_owned(),
            None => symbol.to_owned(),
        }
    }
}

/// The 16-bit immediate of `movw`/`movt`.
fn arm_mov_imm16(word: u32) -> u32 {
    (((word >> 16) & 0xF) << 12) | (((word >> 8) & 0xF) << 8) | (word & 0xFF)
}

/// Rotate the 8-bit immediate of an A32 data-processing instruction.
fn arm_rotate_immediate(word: u32) -> u32 {
    let imm8 = word & 0xFF;
    let rotate = ((word >> 8) & 0xF) * 2;
    if rotate == 0 {
        imm8
    } else {
        (imm8 >> rotate) | (imm8 << (32 - rotate))
    }
}
