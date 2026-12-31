//! Port of `Khymics.Decompiler/Disassembly/Arm64RegisterAccess.cs`.

/// `enum Arm64RegisterFlow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm64RegisterFlow {
    Next,
    Jump,
    Call,
    ConditionalJump,
    IndirectJump,
    IndirectCall,
    Return,
    Trap,
    Unknown,
}

/// `readonly record struct Arm64RegisterAccess`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arm64RegisterAccess {
    pub general_reads: u32,
    pub general_writes: u32,
    pub vector_reads: u32,
    pub vector_writes: u32,
    pub flow: Arm64RegisterFlow,
    pub target: u64,
}

const ALL_VECTORS: u32 = 0xFFFF_FFFF;

impl Arm64RegisterAccess {
    fn new(
        general_reads: u32,
        general_writes: u32,
        vector_reads: u32,
        vector_writes: u32,
        flow: Arm64RegisterFlow,
    ) -> Self {
        Self {
            general_reads,
            general_writes,
            vector_reads,
            vector_writes,
            flow,
            target: 0,
        }
    }

    fn full(
        general_reads: u32,
        general_writes: u32,
        vector_reads: u32,
        vector_writes: u32,
        flow: Arm64RegisterFlow,
        target: u64,
    ) -> Self {
        Self {
            general_reads,
            general_writes,
            vector_reads,
            vector_writes,
            flow,
            target,
        }
    }

    fn unknown() -> Self {
        Self::new(0, 0, 0, 0, Arm64RegisterFlow::Unknown)
    }

    fn general(reads: u32, writes: u32) -> Self {
        Self::new(reads, writes, 0, 0, Arm64RegisterFlow::Next)
    }

    fn vector(reads: u32, writes: u32) -> Self {
        Self::new(0, 0, reads, writes, Arm64RegisterFlow::Next)
    }

    pub fn classify(word: u32, address: u64) -> Self {
        let rd = (word & 0x1F) as i32;
        let rn = ((word >> 5) & 0x1F) as i32;
        let rm = ((word >> 16) & 0x1F) as i32;
        let ra = ((word >> 10) & 0x1F) as i32;
        match (word >> 25) & 0xF {
            0b1000 | 0b1001 => immediate(word, rd, rn, rm),
            0b1010 | 0b1011 => branch_or_system(word, address, rd, rn),
            0b0100 | 0b0110 | 0b1100 | 0b1110 => load_store(word, rd, rn, rm, ra),
            0b0101 | 0b1101 => register_op(word, rd, rn, rm, ra),
            0b0111 | 0b1111 => float_or_simd(word, rd, rn, rm, ra),
            // udf: compiler trap.
            _ => {
                if (word >> 16) == 0 {
                    Self::new(0, 0, 0, 0, Arm64RegisterFlow::Trap)
                } else {
                    Self::unknown()
                }
            }
        }
    }
}

fn g(register: i32) -> u32 {
    if register == 31 {
        0
    } else {
        1u32 << ((register as u32) & 31)
    }
}

fn v(register: i32) -> u32 {
    1u32 << ((register as u32) & 31)
}

/// Data processing (immediate).
fn immediate(word: u32, rd: i32, rn: i32, rm: i32) -> Arm64RegisterAccess {
    let opc = (word >> 29) & 0x3;
    match (word >> 23) & 0x7 {
        0b000 | 0b001 => Arm64RegisterAccess::general(0, g(rd)),
        0b010 | 0b100 => Arm64RegisterAccess::general(g(rn), g(rd)),
        0b101 if opc != 0b01 => {
            Arm64RegisterAccess::general(if opc == 0b11 { g(rd) } else { 0 }, g(rd))
        }
        0b110 if opc != 0b11 => {
            Arm64RegisterAccess::general(g(rn) | (if opc == 0b01 { g(rd) } else { 0 }), g(rd))
        }
        0b111 if opc == 0b00 && (word & (1u32 << 21)) == 0 => {
            Arm64RegisterAccess::general(g(rn) | g(rm), g(rd))
        }
        _ => Arm64RegisterAccess::unknown(),
    }
}

/// Branches, exceptions, system.
fn branch_or_system(word: u32, address: u64, rt: i32, rn: i32) -> Arm64RegisterAccess {
    if (word & 0x7C000000) == 0x14000000 {
        let offset = ((word << 6) as i32 as i64) >> 4;
        let target = address.wrapping_add(offset as u64);
        return Arm64RegisterAccess::full(
            0,
            0,
            0,
            0,
            if (word & 0x80000000) != 0 {
                Arm64RegisterFlow::Call
            } else {
                Arm64RegisterFlow::Jump
            },
            target,
        );
    }

    if (word & 0xFF000000) == 0x54000000 {
        // b.cond / bc.cond.
        return Arm64RegisterAccess::full(
            0,
            0,
            0,
            0,
            Arm64RegisterFlow::ConditionalJump,
            relative19(word, address),
        );
    }

    if (word & 0x7E000000) == 0x34000000 {
        // cbz / cbnz.
        return Arm64RegisterAccess::full(
            g(rt),
            0,
            0,
            0,
            Arm64RegisterFlow::ConditionalJump,
            relative19(word, address),
        );
    }

    if (word & 0x7E000000) == 0x36000000 {
        // tbz / tbnz.
        let target = address.wrapping_add(((((word << 13) as i32 as i64) >> 16) & !3i64) as u64);
        return Arm64RegisterAccess::full(
            g(rt),
            0,
            0,
            0,
            Arm64RegisterFlow::ConditionalJump,
            target,
        );
    }

    if (word & 0xFF000000) == 0xD4000000 {
        // brk is a trap; svc/hvc/smc enter the kernel.
        return if (word & 0xFFE0001F) == 0xD4200000 {
            Arm64RegisterAccess::new(0, 0, 0, 0, Arm64RegisterFlow::Trap)
        } else {
            Arm64RegisterAccess::unknown()
        };
    }

    if (word & 0xFFC00000) == 0xD5000000 {
        if (word & 0xFFFFF01F) == 0xD503201F {
            let hint = (word >> 5) & 0x7F;
            return match hint {
                0..=6 | 16 | 17 | 18 | 20 | 32 | 34 | 36 | 38 => Arm64RegisterAccess::general(0, 0),
                7 | 24..=31 => Arm64RegisterAccess::general(g(30), g(30)),
                8 | 10 | 12 | 14 => Arm64RegisterAccess::general(g(16) | g(17), g(17)),
                _ => Arm64RegisterAccess::general(g(16) | g(17) | g(30), g(17) | g(30)),
            };
        }

        if (word & 0xFFFFF01F) == 0xD503301F {
            return Arm64RegisterAccess::general(0, 0);
        }

        return match word & 0xFFF80000 {
            0xD5300000 | 0xD5380000 => Arm64RegisterAccess::general(0, g(rt)),
            0xD5100000 | 0xD5180000 | 0xD5080000 => Arm64RegisterAccess::general(g(rt), 0),
            _ => Arm64RegisterAccess::unknown(),
        };
    }

    if (word & 0xFE000000) == 0xD6000000 {
        if (word & 0xFFFFFC1F) == 0xD61F0000 || (word & 0xFFFFF81F) == 0xD61F081F {
            return Arm64RegisterAccess::new(g(rn), 0, 0, 0, Arm64RegisterFlow::IndirectJump);
        }

        if (word & 0xFFFFF800) == 0xD71F0800 {
            return Arm64RegisterAccess::new(
                g(rn) | g(rt),
                0,
                0,
                0,
                Arm64RegisterFlow::IndirectJump,
            );
        }

        if (word & 0xFFFFFC1F) == 0xD63F0000 || (word & 0xFFFFF81F) == 0xD63F081F {
            return Arm64RegisterAccess::new(g(rn), 0, 0, 0, Arm64RegisterFlow::IndirectCall);
        }

        if (word & 0xFFFFF800) == 0xD73F0800 {
            return Arm64RegisterAccess::new(
                g(rn) | g(rt),
                0,
                0,
                0,
                Arm64RegisterFlow::IndirectCall,
            );
        }

        if (word & 0xFFFFFC1F) == 0xD65F0000 {
            return Arm64RegisterAccess::new(g(rn), 0, 0, 0, Arm64RegisterFlow::Return);
        }

        if word == 0xD65F0BFF || word == 0xD65F0FFF {
            return Arm64RegisterAccess::new(g(30), 0, 0, 0, Arm64RegisterFlow::Return);
        }
    }

    Arm64RegisterAccess::unknown()
}

fn relative19(word: u32, address: u64) -> u64 {
    address.wrapping_add(((((word << 8) as i32 as i64) >> 11) & !3i64) as u64)
}

/// Load / store.
fn load_store(word: u32, rt: i32, rn: i32, rm: i32, rt2: i32) -> Arm64RegisterAccess {
    let vector = (word & (1u32 << 26)) != 0;
    let size = word >> 30;

    if (word & 0x3B000000) == 0x18000000 {
        return if vector {
            if size == 0b11 {
                Arm64RegisterAccess::unknown()
            } else {
                Arm64RegisterAccess::vector(0, v(rt))
            }
        } else {
            Arm64RegisterAccess::general(0, if size == 0b11 { 0 } else { g(rt) })
        };
    }

    if (word & 0x38000000) == 0x28000000 {
        let form = (word >> 23) & 0x3;
        let load = (word & (1u32 << 22)) != 0;
        let write_back = if form == 0b01 || form == 0b11 {
            g(rn)
        } else {
            0
        };
        if vector {
            return if size == 0b11 {
                Arm64RegisterAccess::unknown()
            } else {
                Arm64RegisterAccess::new(
                    g(rn),
                    write_back,
                    if load { 0 } else { v(rt) | v(rt2) },
                    if load { v(rt) | v(rt2) } else { 0 },
                    Arm64RegisterFlow::Next,
                )
            };
        }

        return if size == 0b11 || (size == 0b01 && !load) {
            Arm64RegisterAccess::unknown()
        } else {
            Arm64RegisterAccess::general(
                g(rn) | (if load { 0 } else { g(rt) | g(rt2) }),
                write_back | (if load { g(rt) | g(rt2) } else { 0 }),
            )
        };
    }

    if (word & 0x3F200000) == 0x08000000 {
        return if (word & (1u32 << 22)) != 0 {
            Arm64RegisterAccess::general(g(rn), g(rt))
        } else {
            Arm64RegisterAccess::general(g(rn) | g(rt), g(rm))
        };
    }

    if (word & 0x3FA07C00) == 0x08A07C00 {
        return Arm64RegisterAccess::general(g(rn) | g(rm) | g(rt), g(rm));
    }

    if (word & 0xBFA07C00) == 0x08207C00 {
        return if (rm & 1) != 0 || (rt & 1) != 0 {
            Arm64RegisterAccess::unknown()
        } else {
            Arm64RegisterAccess::general(
                g(rn) | g(rm) | g(rm + 1) | g(rt) | g(rt + 1),
                g(rm) | g(rm + 1),
            )
        };
    }

    if (word & 0x3FE00000) == 0x08200000 {
        let pair_rt2 = ((word >> 10) & 0x1F) as i32;
        return if (word & (1u32 << 22)) != 0 {
            Arm64RegisterAccess::general(g(rn), g(rt) | g(pair_rt2))
        } else {
            Arm64RegisterAccess::general(g(rn) | g(rt) | g(pair_rt2), g(rm))
        };
    }

    if (word & 0x38000000) != 0x38000000 {
        if let Some(simd_mem) = try_simd_structure_load_store(word, rt, rn, rm) {
            return simd_mem;
        }
        return Arm64RegisterAccess::unknown();
    }

    let address: u32;
    let mut writes: u32 = 0;
    if (word & (1u32 << 24)) != 0 {
        address = g(rn);
    } else if (word & (1u32 << 21)) == 0 {
        address = g(rn);
        writes = if matches!((word >> 10) & 0x3, 0b01 | 0b11) {
            g(rn)
        } else {
            0
        };
    } else if ((word >> 10) & 0x3) == 0b10 {
        address = g(rn) | g(rm);
    } else if !vector && ((word >> 10) & 0x3) == 0b00 && (word & (1u32 << 24)) == 0 {
        let o3 = (word >> 15) & 1;
        let operation = (word >> 12) & 0x7;
        if o3 == 0 || operation == 0b000 {
            return Arm64RegisterAccess::general(g(rn) | g(rm), g(rt));
        }

        return if operation == 0b100 && rm == 31 && (word & 0x00C00000) == 0x00800000 {
            Arm64RegisterAccess::general(g(rn), g(rt))
        } else {
            Arm64RegisterAccess::unknown()
        };
    } else if !vector && (word & 0xFF200400) == 0xF8200400 {
        let write_back = if (word & (1u32 << 11)) != 0 { g(rn) } else { 0 };
        return Arm64RegisterAccess::general(g(rn), g(rt) | write_back);
    } else {
        return Arm64RegisterAccess::unknown();
    }

    let opc = (word >> 22) & 0x3;
    if vector {
        if opc >= 0b10 && size != 0b00 {
            return Arm64RegisterAccess::unknown();
        }

        let loads = (opc & 1) != 0;
        return Arm64RegisterAccess::new(
            address,
            writes,
            if loads { 0 } else { v(rt) },
            if loads { v(rt) } else { 0 },
            Arm64RegisterFlow::Next,
        );
    }

    match opc {
        0b00 => Arm64RegisterAccess::general(address | g(rt), writes),
        0b01 => Arm64RegisterAccess::general(address, writes | g(rt)),
        0b10 => Arm64RegisterAccess::general(
            address,
            if size == 0b11 { writes } else { writes | g(rt) },
        ),
        _ => {
            if size <= 0b01 {
                Arm64RegisterAccess::general(address, writes | g(rt))
            } else {
                Arm64RegisterAccess::unknown()
            }
        }
    }
}

/// Data processing (register).
fn register_op(word: u32, rd: i32, rn: i32, rm: i32, ra: i32) -> Arm64RegisterAccess {
    if (word & 0x1F000000) == 0x0A000000
        || (word & 0x1F000000) == 0x0B000000
        || (word & 0x1FE0FC00) == 0x1A000000
        || (word & 0x1FE00C00) == 0x1A800000
        || (word & 0x1FE00C00) == 0x1A800400
        || (word & 0x5FE00000) == 0x1AC00000
    {
        return Arm64RegisterAccess::general(g(rn) | g(rm), g(rd));
    }

    if (word & 0x1FE00410) == 0x1A400000 {
        return Arm64RegisterAccess::general(
            g(rn) | (if (word & (1u32 << 11)) == 0 { g(rm) } else { 0 }),
            0,
        );
    }

    if (word & 0x5FFF0000) == 0x5AC00000 {
        return Arm64RegisterAccess::general(g(rn), g(rd));
    }

    if (word & 0xFFFFE000) == 0xDAC10000 {
        return Arm64RegisterAccess::general(g(rd) | g(rn), g(rd));
    }

    if (word & 0xFFE0FC00) == 0x9AC03000 {
        return Arm64RegisterAccess::general(g(rn) | g(rm), g(rd));
    }

    if (word & 0x1F000000) == 0x1B000000 {
        return Arm64RegisterAccess::general(g(rn) | g(rm) | g(ra), g(rd));
    }

    Arm64RegisterAccess::unknown()
}

/// Scalar float and Advanced SIMD.
fn float_or_simd(word: u32, rd: i32, rn: i32, rm: i32, ra: i32) -> Arm64RegisterAccess {
    if (word & 0x7F200000) == 0x1E200000 {
        match (word >> 10) & 0x3 {
            0b01 => return Arm64RegisterAccess::vector(v(rn) | v(rm), 0),
            0b10 | 0b11 => return Arm64RegisterAccess::vector(v(rn) | v(rm), v(rd)),
            _ => {}
        }

        if (word & (1u32 << 12)) != 0 {
            return Arm64RegisterAccess::vector(0, v(rd));
        }

        if (word & (1u32 << 13)) != 0 {
            return Arm64RegisterAccess::vector(
                v(rn) | (if (word & 0x8) != 0 { 0 } else { v(rm) }),
                0,
            );
        }

        if (word & (1u32 << 14)) != 0 {
            return Arm64RegisterAccess::vector(v(rn), v(rd));
        }

        if (word & (1u32 << 15)) != 0 {
            return Arm64RegisterAccess::unknown();
        }

        let rmode = (word >> 19) & 0x3;
        return match (word >> 16) & 0x7 {
            0b010 | 0b011 => Arm64RegisterAccess::new(g(rn), 0, 0, v(rd), Arm64RegisterFlow::Next),
            0b111 => Arm64RegisterAccess::new(
                g(rn),
                0,
                if rmode == 0b00 { 0 } else { v(rd) },
                v(rd),
                Arm64RegisterFlow::Next,
            ),
            _ => Arm64RegisterAccess::new(0, g(rd), v(rn), 0, Arm64RegisterFlow::Next),
        };
    }

    if (word & 0x7F200000) == 0x1E000000 {
        return match (word >> 16) & 0x7 {
            0b010 | 0b011 => Arm64RegisterAccess::new(g(rn), 0, 0, v(rd), Arm64RegisterFlow::Next),
            0b000 | 0b001 => Arm64RegisterAccess::new(0, g(rd), v(rn), 0, Arm64RegisterFlow::Next),
            _ => Arm64RegisterAccess::unknown(),
        };
    }

    if (word & 0xFF000000) == 0x1F000000 {
        return Arm64RegisterAccess::vector(v(rn) | v(rm) | v(ra), v(rd));
    }

    if (word & 0x9FE08400) == 0x0E000400 {
        if (word & (1u32 << 29)) != 0 {
            return Arm64RegisterAccess::vector(v(rn) | v(rd), v(rd));
        }

        return match (word >> 11) & 0xF {
            0b0000 => Arm64RegisterAccess::vector(v(rn), v(rd)),
            0b0001 => Arm64RegisterAccess::new(g(rn), 0, 0, v(rd), Arm64RegisterFlow::Next),
            0b0011 => Arm64RegisterAccess::new(g(rn), 0, v(rd), v(rd), Arm64RegisterFlow::Next),
            0b0101 | 0b0111 => {
                Arm64RegisterAccess::new(0, g(rd), v(rn), 0, Arm64RegisterFlow::Next)
            }
            _ => Arm64RegisterAccess::unknown(),
        };
    }

    if (word & 0xFFE0FC00) == 0x5E000400 {
        return Arm64RegisterAccess::vector(v(rn), v(rd));
    }

    if (word & 0x9FF80400) == 0x0F000400 {
        let cmode = (word >> 12) & 0xF;
        let merges = (cmode & 0b1001) == 0b0001 || (cmode & 0b1101) == 0b1001;
        return Arm64RegisterAccess::vector(if merges { v(rd) } else { 0 }, v(rd));
    }

    if (word & 0x9F200400) == 0x0E200400 {
        let unsigned = (word & (1u32 << 29)) != 0;
        let pure = match (word >> 11) & 0x1F {
            0b00011 => !unsigned || ((word >> 22) & 0x3) == 0b00,
            0b10000 | 0b10001 | 0b10011 | 0b00110 | 0b00111 | 0b01100 | 0b01101 => true,
            0b11010 | 0b11011 | 0b11100 | 0b11110 | 0b11111 => true,
            _ => false,
        };
        return Arm64RegisterAccess::vector(v(rn) | v(rm) | (if pure { 0 } else { v(rd) }), v(rd));
    }

    if (word & 0xDF200400) == 0x5E200400 {
        return Arm64RegisterAccess::vector(v(rn) | v(rm), v(rd));
    }

    if (word & 0x9F3E0C00) == 0x0E200800 || (word & 0xDF3E0C00) == 0x5E200800 {
        return Arm64RegisterAccess::vector(v(rn) | v(rd), v(rd));
    }

    if (word & 0x9F3E0C00) == 0x0E300800 || (word & 0xDF3E0C00) == 0x5E300800 {
        return Arm64RegisterAccess::vector(v(rn), v(rd));
    }

    if (word & 0x9F000400) == 0x0F000000 || (word & 0xDF000400) == 0x5F000000 {
        return Arm64RegisterAccess::vector(v(rn) | v(rm) | v(rm & 0xF) | v(rd), v(rd));
    }

    if (word & 0xBF208400) == 0x2E000000 {
        return Arm64RegisterAccess::vector(v(rn) | v(rm), v(rd));
    }

    if (word & 0xBF208C00) == 0x0E000800 {
        return Arm64RegisterAccess::vector(v(rn) | v(rm), v(rd));
    }

    if (word & 0xBF209C00) == 0x0E000000 {
        let table_count = (((word >> 13) & 0x3) as i32) + 1;
        let mut table_mask = 0u32;
        for step in 0..table_count {
            table_mask |= v((rn + step) & 31);
        }

        let is_tbx = (word & (1u32 << 12)) != 0;
        return Arm64RegisterAccess::vector(
            table_mask | v(rm) | (if is_tbx { v(rd) } else { 0 }),
            v(rd),
        );
    }

    if ((word & 0x9F800400) == 0x0F000400 || (word & 0xDF800400) == 0x5F000400)
        && ((word >> 19) & 0xF) != 0
    {
        let opcode = (word >> 11) & 0x1F;
        let is_vector_high_narrow = (word & (1u32 << 28)) == 0
            && (word & (1u32 << 30)) != 0
            && matches!(opcode, 0b10000 | 0b10001 | 0b10010 | 0b10011);
        let is_rmw =
            matches!(opcode, 0b00010 | 0b00110 | 0b01000 | 0b01010) || is_vector_high_narrow;
        return Arm64RegisterAccess::vector(v(rn) | (if is_rmw { v(rd) } else { 0 }), v(rd));
    }

    if (word & 0x9E000000) == 0x0E000000
        || (word & 0xDE000000) == 0x5E000000
        || (word & 0xFF000000) == 0xCE000000
    {
        Arm64RegisterAccess::vector(ALL_VECTORS, v(rd))
    } else {
        Arm64RegisterAccess::unknown()
    }
}

fn try_simd_structure_load_store(
    word: u32,
    rt: i32,
    rn: i32,
    rm: i32,
) -> Option<Arm64RegisterAccess> {
    if (word & 0xBFBF0000) == 0x0C000000 || (word & 0xBFA00000) == 0x0C800000 {
        let count = match (word >> 12) & 0xF {
            0b0000 | 0b0010 => 4,
            0b0100 | 0b0110 => 3,
            0b1000 | 0b1010 => 2,
            0b0111 => 1,
            _ => 0,
        };
        if count == 0 {
            return None;
        }

        let loads = (word & (1u32 << 22)) != 0;
        let post_index = (word & (1u32 << 23)) != 0;
        let regs = consecutive_vectors(rt, count);
        return Some(Arm64RegisterAccess::new(
            g(rn) | (if post_index { g(rm) } else { 0 }),
            if post_index { g(rn) } else { 0 },
            if loads { 0 } else { regs },
            if loads { regs } else { 0 },
            Arm64RegisterFlow::Next,
        ));
    }

    if (word & 0xBF9F0000) == 0x0D000000 || (word & 0xBF800000) == 0x0D800000 {
        let loads = (word & (1u32 << 22)) != 0;
        let r_bit = (word >> 21) & 1;
        let opcode = (word >> 13) & 0x7;
        let is_replicating = opcode == 0b110 || opcode == 0b111;
        if is_replicating && !loads {
            return None;
        }

        let count = if (opcode & 1) == 0 {
            if r_bit == 0 { 1 } else { 2 }
        } else if r_bit == 0 {
            3
        } else {
            4
        };
        let post_index = (word & (1u32 << 23)) != 0;
        let regs = consecutive_vectors(rt, count);
        let vector_reads = if loads {
            if is_replicating { 0 } else { regs }
        } else {
            regs
        };
        let vector_writes = if loads { regs } else { 0 };
        return Some(Arm64RegisterAccess::new(
            g(rn) | (if post_index { g(rm) } else { 0 }),
            if post_index { g(rn) } else { 0 },
            vector_reads,
            vector_writes,
            Arm64RegisterFlow::Next,
        ));
    }

    None
}

fn consecutive_vectors(start: i32, count: i32) -> u32 {
    let mut mask = 0u32;
    for i in 0..count {
        mask |= v((start + i) & 31);
    }
    mask
}
