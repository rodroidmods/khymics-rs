//! Port of `Khymics.Decompiler/Semantics/OutlinedFloatAggregateMultiply.cs`.
//!
//! 认出 clang / il2cpp 描出去的 16×float / 64 字节矩阵乘法叶子。
//! AAPCS64：`x0` 是左矩阵地址，`x1` 是右矩阵地址，`x8` 是 sret 结果。
//! 叶子只做 SIMD `ldp` / `fmul`（或 `fmla`）/ `fadd` / `stp`，没有 `bl`，也没有进 script.json——
//! `Matrix4x4.operator *` 经常被描成这种无名函数。只认体形状和 ABI，不绑类型名、游戏或 Unity 版本。

use khymics_frontend::binary::elf_image::ElfImage;

pub const AGGREGATE_BYTES: i32 = 64;

const RET: u32 = 0xD65F_03C0;
const MAXIMUM_INSTRUCTIONS: i32 = 64;

pub struct OutlinedFloatAggregateMultiply;

struct PairAccess {
    base: i32,
    offset: i32,
    width: i32,
    load: bool,
}

#[derive(Clone, Copy, Default)]
struct Coverage {
    mask: i32,
}

impl Coverage {
    fn add(&mut self, offset: i32, width: i32) {
        if offset < 0 || offset >= AGGREGATE_BYTES {
            return;
        }
        let span = width.min(AGGREGATE_BYTES - offset);
        let mut index = 0;
        while index < span {
            self.mask |= 1 << ((offset + index) / 4);
            index += 4;
        }
    }

    fn covers(&self, bytes: i32) -> bool {
        bytes == AGGREGATE_BYTES && self.mask == 0xFFFF
    }
}

impl OutlinedFloatAggregateMultiply {
    /// C# default `end = null`.
    pub fn try_match(image: &ElfImage, entry: u64, end: Option<u64>) -> bool {
        let Some(first) = image.try_read_uint32(entry) else {
            return false;
        };
        if !Self::is_simd_pair_transfer(first) {
            return false;
        }

        let limit = match end {
            Some(bound) if bound > entry => {
                let count = ((bound - entry) / 4) as i64;
                MAXIMUM_INSTRUCTIONS.min(count as i32)
            }
            _ => MAXIMUM_INSTRUCTIONS,
        };
        let mut load_x0 = Coverage::default();
        let mut load_x1 = Coverage::default();
        let mut store_x8 = Coverage::default();
        let mut multiplies = 0;
        let mut adds = 0;
        let mut saw_return = false;
        for index in 0..limit {
            let address = entry + (index as u64) * 4;
            let Some(word) = image.try_read_uint32(address) else {
                return false;
            };

            if word == RET {
                saw_return = true;
                break;
            }

            if Self::is_control_transfer(word) {
                return false;
            }

            if Self::is_simd_pair_transfer(word)
                && let Some(pair) = Self::try_pair_access(word)
            {
                if pair.load {
                    if pair.base == 0 {
                        load_x0.add(pair.offset, pair.width);
                    } else if pair.base == 1 {
                        load_x1.add(pair.offset, pair.width);
                    } else {
                        return false;
                    }
                } else if pair.base == 8 {
                    store_x8.add(pair.offset, pair.width);
                } else {
                    return false;
                }

                continue;
            }

            if Self::is_vector_multiply(word) {
                multiplies += 1;
                if Self::is_fused_multiply_add(word) {
                    adds += 1;
                }

                continue;
            }

            if Self::is_vector_add(word) {
                adds += 1;
                continue;
            }

            if Self::is_benign(word) {
                continue;
            }

            return false;
        }

        saw_return
            && multiplies >= 8
            && adds >= 4
            && load_x0.covers(AGGREGATE_BYTES)
            && load_x1.covers(AGGREGATE_BYTES)
            && store_x8.covers(AGGREGATE_BYTES)
    }

    /// `bl` / `b` / 条件跳 / 间接跳：乘法叶子是直线。
    fn is_control_transfer(word: u32) -> bool {
        let opcode = word >> 26;
        if matches!(opcode, 0b100101 | 0b000101) {
            return true;
        }

        let top = word >> 24;
        if matches!(top, 0x54 | 0x34 | 0x35 | 0xB4 | 0xB5) {
            return true;
        }

        matches!(word & 0xFFFF_FC1F, 0xD61F_0000 | 0xD63F_0000)
    }

    /// SIMD&FP `ldp`/`stp` 无符号位移：bits 29–23 = `1011010`。
    fn is_simd_pair_transfer(word: u32) -> bool {
        ((word >> 23) & 0x7F) == 0x5A && (word >> 30) <= 2
    }

    fn try_pair_access(word: u32) -> Option<PairAccess> {
        let opc = word >> 30;
        if opc > 2 {
            return None;
        }

        let scale = 4i32 << opc;
        Some(PairAccess {
            base: ((word >> 5) & 31) as i32,
            offset: ((word >> 15) & 127) as i32 * scale,
            width: scale * 2,
            load: ((word >> 22) & 1) != 0,
        })
    }

    /// `fmul` / `fmla` 的 4s 向量或按元素形。FMLA 一次就算乘也算加。
    fn is_vector_multiply(word: u32) -> bool {
        matches!(word & 0xFF20_FC00, 0x4F00_9000 | 0x4F00_1000)
            || matches!(word & 0xFFE0_FC00, 0x4E20_9C00 | 0x4E20_CC00)
    }

    fn is_fused_multiply_add(word: u32) -> bool {
        (word & 0xFF20_FC00) == 0x4F00_1000 || (word & 0xFFE0_FC00) == 0x4E20_CC00
    }

    fn is_vector_add(word: u32) -> bool {
        matches!(word & 0xFFE0_FC00, 0x4E20_D400 | 0x4EA0_D400)
    }

    fn is_benign(word: u32) -> bool {
        matches!(word, 0xD503_201F | 0xD503_233F | 0xD503_23BF)
    }
}
