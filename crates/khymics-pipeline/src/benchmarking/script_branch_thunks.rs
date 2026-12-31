//! Port of `Khymics.Decompiler/Benchmarking/ScriptBranchThunks.cs` (150 lines).
//!
//! il2cpp 的 icall / PInvoke 包装经常是一条无条件 `b` 跳到 PLT。
//! 调用方编译器会把 `bl 包装` 收成直接 `bl PLT`，script.json 里却仍记着
//! 包装入口。按「唯一一条入口指令跳到该 PLT」把名字找回来。
//! 目标本身已是某方法入口时不收录——那是方法间跳板，`bl` 会写那个入口。
//!
//! NOTE(port): `ScriptMethodRecord` is taken from the canonical sibling home
//! `crate::benchmarking::script_method_catalog::ScriptMethodRecord` (the
//! `ScriptMethodCatalog.cs` port, owned by a parallel agent). Assumed shape
//! (identical to the interim mirror already compiled in
//! `script_method_clones.rs` and to the C# record):
//! fields `address: u64`, `name: String`, `signature: String`,
//! `token: Option<u32>`, `image_name: String`, `type_signature: String`,
//! `method_definition_index: Option<i32>`, `class_arguments: Vec<i32>`,
//! `method_arguments: Vec<i32>`; `new(address, name, signature, token,
//! image_name)`; `method(&self) -> MethodKey`. This file only reads
//! `address`. `ElfImage` is the already-ported
//! `khymics_frontend::binary::elf_image::ElfImage` (`try_read_uint32`,
//! `try_get_relocation_target`).

use std::collections::{HashMap, HashSet};

use khymics_frontend::binary::elf_image::ElfImage;

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;

const UNCONDITIONAL_BRANCH: u32 = 0b000101;
const BTI_MASK: u32 = 0xFFFFFF3F;
const BTI_ENCODING: u32 = 0xD503241F;
const PACIASP_ENCODING: u32 = 0xD503233F;
const PACIBSP_ENCODING: u32 = 0xD503237F;
const NOP_ENCODING: u32 = 0xD503201F;

/// C# `public static class ScriptBranchThunks`.
pub struct ScriptBranchThunks;

impl ScriptBranchThunks {
    /// C# `FromImage(ElfImage image, IEnumerable<ScriptMethodRecord> records)`:
    /// destination → the single record whose entry instruction branches there,
    /// skipping destinations that are themselves method entries and
    /// destinations claimed by more than one record.
    pub fn from_image(
        image: &ElfImage,
        records: &[ScriptMethodRecord],
    ) -> HashMap<u64, ScriptMethodRecord> {
        let methods: Vec<&ScriptMethodRecord> = records
            .iter()
            .filter(|record| record.address != 0)
            .collect();
        let entries: HashSet<u64> = methods.iter().map(|record| record.address).collect();
        let mut destinations: HashMap<u64, Vec<ScriptMethodRecord>> = HashMap::new();
        for record in &methods {
            let Some(target) = Self::try_branch_target(image, record.address) else {
                continue;
            };
            if entries.contains(&target) {
                continue;
            }
            destinations
                .entry(target)
                .or_default()
                .push((*record).clone());
        }

        destinations
            .into_iter()
            .filter(|(_, owners)| owners.len() == 1)
            .map(|(target, mut owners)| (target, owners.remove(0)))
            .collect()
    }

    /// C# `internal static bool TryBranchTarget(ElfImage image, ulong address,
    /// out ulong target)`: decode the entry instruction at `address` (after
    /// skipping up to two BTI/PAC/NOP prologue words) as either an
    /// unconditional `b` or an LLD far-jump veneer
    /// (`adrp`/`add`/`br`, or `adrp`/`ldr` GOT/`br`).
    pub fn try_branch_target(image: &ElfImage, address: u64) -> Option<u64> {
        if image.machine == khymics_frontend::binary::elf_models::ElfMachine::Arm {
            return Self::try_branch_target_arm32(image, address);
        }
        let mut cursor = address;
        // 跳过现代 Clang/LLD 在函数入口发射的 BTI / PAC 前导指令（最多 2 条）
        for _skip in 0..2 {
            let prefix = image.try_read_uint32(cursor)?;
            if (prefix & BTI_MASK) == BTI_ENCODING
                || prefix == PACIASP_ENCODING
                || prefix == PACIBSP_ENCODING
                || prefix == NOP_ENCODING
            {
                cursor = cursor.wrapping_add(4);
                continue;
            }
            break;
        }

        let word = image.try_read_uint32(cursor)?;
        if word >> 26 == UNCONDITIONAL_BRANCH {
            let mut imm26 = (word & 0x3FF_FFFF) as i32;
            if (imm26 & (1 << 25)) != 0 {
                imm26 |= !0x3FF_FFFFi32;
            }
            let target = (cursor as i64).wrapping_add((imm26 as i64) << 2) as u64;
            return if target != address {
                Some(target)
            } else {
                None
            };
        }

        // 识别 LLD / 链接器生成的 AArch64 远跳 veneer：
        // adrp x16/x17, page; add x16/x17, x16/x17, #lo12; br x16/x17 (或 ldr x16, [x16, #off]; br x16)
        if (word & 0x9F00_0000) == 0x9000_0000 {
            let second = image.try_read_uint32(cursor.wrapping_add(4))?;
            let third = image.try_read_uint32(cursor.wrapping_add(8))?;
            let rd = word & 0x1F;
            if rd == 16 || rd == 17 {
                let immlo = ((word >> 29) & 0x3) as i64;
                let immhi = ((word >> 5) & 0x7_FFFF) as i64;
                let mut page_delta = (immhi << 2) | immlo;
                if (page_delta & (1i64 << 20)) != 0 {
                    page_delta |= !((1i64 << 21) - 1);
                }
                let page = (((cursor as i64) & !0xFFF) + (page_delta << 12)) as u64;
                // br xN / braaz xN / brabz xN
                let is_br = third == (0xD61F_0000 | (rd << 5))
                    || third == (0xD61F_081F | (rd << 5))
                    || third == (0xD61F_0C1F | (rd << 5));
                if !is_br {
                    return None;
                }

                // add xN, xN, #imm12
                if (second & 0xFFC0_0000) == 0x9100_0000
                    && (second & 0x1F) == rd
                    && ((second >> 5) & 0x1F) == rd
                {
                    let imm12 = ((second >> 10) & 0xFFF) as u64;
                    let shift = if ((second >> 22) & 1) != 0 { 12 } else { 0 };
                    let target = page.checked_add(imm12 << shift)?;
                    return if target != address {
                        Some(target)
                    } else {
                        None
                    };
                }

                // ldr xN, [xN, #imm12*8]（GOT 间接跳板）
                if (second & 0xFFC0_0000) == 0xF940_0000
                    && (second & 0x1F) == rd
                    && ((second >> 5) & 0x1F) == rd
                {
                    let imm12 = ((second >> 10) & 0xFFF) as u64;
                    let slot = page.checked_add(imm12 << 3)?;
                    if let Some(got_target) = image.try_get_relocation_target(slot) {
                        if got_target != 0 {
                            return if got_target != address {
                                Some(got_target)
                            } else {
                                None
                            };
                        }
                    }
                }
            }
        }

        None
    }

    /// AArch32 entry thunk: `b target` (A32/T32), the A32 far-jump veneer
    /// `movw ip, #lo; movt ip, #hi; add ip, ip, pc; bx ip`, or an A32
    /// `ldr pc, [pc, #imm]` literal branch.
    fn try_branch_target_arm32(image: &ElfImage, address: u64) -> Option<u64> {
        let executable = |target: u64| {
            image
                .load_segments
                .iter()
                .any(|segment| segment.is_executable() && segment.contains_memory_address(target))
        };
        let word = |at: u64| -> Option<u32> {
            let bytes = image.read_bytes(at, 4).ok()?;
            Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        };
        let halfword = |at: u64| -> Option<u16> {
            let bytes = image.read_bytes(at, 2).ok()?;
            Some(u16::from_le_bytes([bytes[0], bytes[1]]))
        };
        let accept = |target: u64| -> Option<u64> {
            if target != address && executable(target) {
                Some(target)
            } else {
                None
            }
        };
        if let Some(first) = word(address) {
            if first & 0xFF00_0000 == 0xEA00_0000 {
                let immediate = ((first & 0xFF_FFFF) as i32) << 8 >> 8;
                let target = address
                    .wrapping_add(8)
                    .wrapping_add((immediate as i64 * 4) as u64);
                if let Some(target) = accept(target) {
                    return Some(target);
                }
            }
            if first & 0xFFF0_F000 == 0xE300_C000 {
                if let (Some(second), Some(third), Some(fourth)) = (
                    word(address.wrapping_add(4)),
                    word(address.wrapping_add(8)),
                    word(address.wrapping_add(12)),
                ) && second & 0xFFF0_F000 == 0xE340_C000
                    && third & 0xFFFF_F000 == 0xE08C_C000
                    && third & 0xF == 0xF
                    && fourth == 0xE12F_FF1C
                {
                    let low = (((first >> 16) & 0xF) << 12)
                        | (((first >> 8) & 0xF) << 8)
                        | (first & 0xFF);
                    let high = (((second >> 16) & 0xF) << 12)
                        | (((second >> 8) & 0xF) << 8)
                        | (second & 0xFF);
                    let target = address
                        .wrapping_add(16)
                        .wrapping_add(u64::from(low | (high << 16)));
                    if let Some(target) = accept(target) {
                        return Some(target);
                    }
                }
            }
            if first & 0x0F7F_F000 == 0x051F_F000
                && (first >> 12) & 0xF == 0xF
                && (first >> 28) == 0xE
                && let Some(pointer) =
                    word(address.wrapping_add(8).wrapping_add(u64::from(first & 0xFFF)))
                && let Some(target) = accept(u64::from(pointer))
            {
                return Some(target);
            }
        }
        // T32: 16-bit `b` or 32-bit `b.w`.
        if address & 1 == 0
            && let Some(first) = halfword(address)
        {
            if first & 0xF800 == 0xE000 {
                let immediate = (((first & 0x7FF) as i16) << 5) >> 5;
                let target = address
                    .wrapping_add(4)
                    .wrapping_add((i64::from(immediate) * 2) as u64);
                if let Some(target) = accept(target) {
                    return Some(target);
                }
            } else if first & 0xF800 == 0xF000
                && let Some(second) = halfword(address.wrapping_add(2))
                && second & 0x8000 == 0x8000
            {
                let s = u32::from((first >> 10) & 1);
                let imm10 = u32::from(first & 0x3FF);
                let j1 = u32::from((second >> 13) & 1);
                let j2 = u32::from((second >> 11) & 1);
                let imm11 = u32::from(second & 0x7FF);
                let i1 = !(j1 ^ s) & 1;
                let i2 = !(j2 ^ s) & 1;
                let raw = (s << 24) | (i1 << 23) | (i2 << 22) | (imm10 << 12) | (imm11 << 1);
                let offset = ((raw as i32) << 7) >> 7;
                let target = address.wrapping_add(4).wrapping_add(offset as i64 as u64);
                if let Some(target) = accept(target) {
                    return Some(target);
                }
            }
        }
        None
    }
}
