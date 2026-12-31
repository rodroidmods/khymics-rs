//! Port of `Khymics.Decompiler/Disassembly/Arm64MemoryOperand.cs`.

/// `Arm64MemoryOperand`: immediate displacement ranges read/written by one word.
pub struct Arm64MemoryOperand;

impl Arm64MemoryOperand {
    /// Span covered by a "base + immediate" access (or address computation).
    pub fn try_range(word: u32) -> Option<(i64, i32)> {
        let simd = (word >> 26) & 1;
        if (word & 0x3B000000) == 0x39000000 {
            // LDR / STR (unsigned immediate)
            let scale = scale(word, simd);
            let start = i64::from((word >> 10) & 0xFFF) << scale;
            let width = 1i32 << scale;
            return Some((start, width));
        }

        if (word & 0x3B200000) == 0x38000000 {
            // LDUR / STUR and pre/post-index
            let raw = ((word >> 12) & 0x1FF) as i32;
            let start = i64::from((raw << 23) >> 23);
            let width = if ((word >> 10) & 1) == 1 && !on_stack(word) {
                ADDRESSED_SPAN
            } else {
                1i32 << scale(word, simd)
            };
            return Some((start, width));
        }

        if (word & 0x3A000000) == 0x28000000 {
            // LDP / STP
            let opc = (word >> 30) as i32;
            let scale = if simd == 1 {
                2 + opc
            } else if opc == 2 {
                3
            } else {
                2
            };
            let raw = ((word >> 15) & 0x7F) as i32;
            let signed = (raw << 25) >> 25;
            let start = i64::from(signed) << scale;
            let width = if ((word >> 23) & 3) != 2 && !on_stack(word) {
                ADDRESSED_SPAN
            } else {
                2i32 << scale
            };
            return Some((start, width));
        }

        if (word & 0xFF800000) == 0x91000000 {
            // ADD Xd, Xn, #imm
            let shift = if ((word >> 22) & 1) == 1 { 12 } else { 0 };
            let start = i64::from((word >> 10) & 0xFFF) << shift;
            return Some((start, ADDRESSED_SPAN));
        }

        None
    }
}

const ADDRESSED_SPAN: i32 = 256;

fn on_stack(word: u32) -> bool {
    ((word >> 5) & 0x1F) == 31
}

fn scale(word: u32, simd: u32) -> i32 {
    let size = (word >> 30) as i32;
    if simd == 1 && ((word >> 23) & 1) == 1 {
        4
    } else {
        size
    }
}
