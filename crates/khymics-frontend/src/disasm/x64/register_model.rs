//! Port of `Khymics.Decompiler/Disassembly/X64/X64RegisterModel.cs`.
//!
//! The shared [`Register`] model stores an architectural index, not the x86-64
//! canonical name. The C# model overrides `CanonicalName` (`rax`, `rcx`, …,
//! `xmm0`, `rip`, `rflags`), so x64 code uses [`canonical_name`] everywhere a
//! C# caller would use `register.CanonicalName`.

use iced_x86::Register as IcedRegister;

use super::super::instruction_model::{ConditionCode, Register, RegisterClass};

pub const NAMES64: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
    "r13", "r14", "r15",
];
pub const NAMES32: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d",
    "r12d", "r13d", "r14d", "r15d",
];
pub const NAMES16: [&str; 16] = [
    "ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w",
    "r13w", "r14w", "r15w",
];
pub const NAMES8_LOW: [&str; 16] = [
    "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b",
    "r13b", "r14b", "r15b",
];
pub const NAMES8_HIGH: [&str; 4] = ["ah", "ch", "dh", "bh"];

pub const SYSV_INT_ARG_NAMES: [&str; 6] = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"];
pub const WIN64_INT_ARG_NAMES: [&str; 4] = ["rcx", "rdx", "r8", "r9"];

/// `X64RegisterModel.Rip`.
pub fn rip() -> Register {
    Register::full("rip", 64, RegisterClass::GeneralPurpose, -1, None, 0, 0)
}

/// `X64RegisterModel.Rflags`.
pub fn rflags() -> Register {
    Register::full("rflags", 4, RegisterClass::Flags, -1, None, 0, 0)
}

/// `X64RegisterModel.Gpr64(int index)`.
pub fn gpr64(index: i32) -> Register {
    gpr(index, 64, true)
}

/// `X64RegisterModel.Gpr32(int index)`.
pub fn gpr32(index: i32) -> Register {
    gpr(index, 32, true)
}

/// `X64RegisterModel.Gpr(int index, int widthBits, bool hasRex = true)`.
pub fn gpr(index: i32, width_bits: i32, has_rex: bool) -> Register {
    let index = index & 0xF;
    if width_bits == 8 && !has_rex && (4..=7).contains(&index) {
        let slot = (index - 4) as usize;
        return Register::full(
            NAMES8_HIGH[slot],
            8,
            RegisterClass::GeneralPurpose,
            index - 4,
            Some(1),
            8,
            0,
        );
    }

    let name = match width_bits {
        64 => NAMES64[index as usize],
        32 => NAMES32[index as usize],
        16 => NAMES16[index as usize],
        8 => NAMES8_LOW[index as usize],
        _ => NAMES64[index as usize],
    };
    let class = if index == 4 {
        RegisterClass::StackPointer
    } else {
        RegisterClass::GeneralPurpose
    };
    Register::full(name, width_bits, class, index, None, 0, 0)
}

/// `X64RegisterModel.Xmm(int index, int widthBits = 128)`.
pub fn xmm(index: i32) -> Register {
    xmm_with_width(index, 128)
}

/// `X64RegisterModel.Xmm(index, widthBits)` with an explicit view width.
pub fn xmm_with_width(index: i32, width_bits: i32) -> Register {
    let index = index & 0x1F;
    Register::full(
        format!("xmm{index}"),
        width_bits,
        RegisterClass::Vector,
        index,
        None,
        0,
        0,
    )
}

/// `X64RegisterModel.Ymm(int index)`.
pub fn ymm(index: i32) -> Register {
    let index = index & 0x1F;
    Register::full(
        format!("ymm{index}"),
        256,
        RegisterClass::Vector,
        index,
        None,
        0,
        0,
    )
}

/// C# `Register.CanonicalName` with the x64 model's override applied.
pub fn canonical_name(register: &Register) -> String {
    match register.class {
        RegisterClass::StackPointer => "rsp".to_string(),
        RegisterClass::GeneralPurpose => {
            if (0..16).contains(&register.index) {
                NAMES64[register.index as usize].to_string()
            } else {
                register.name.to_ascii_lowercase()
            }
        }
        RegisterClass::Vector => {
            let lower = register.name.to_ascii_lowercase();
            if (0..32).contains(&register.index)
                && (lower.starts_with("xmm")
                    || lower.starts_with("ymm")
                    || lower.starts_with("zmm"))
            {
                format!("xmm{}", register.index)
            } else {
                lower
            }
        }
        RegisterClass::Flags => "rflags".to_string(),
        _ => register.name.to_ascii_lowercase(),
    }
}

/// `X64RegisterModel.MapCondition(byte cc)`.
pub fn map_condition(cc: u8) -> (ConditionCode, &'static str, &'static str) {
    match cc & 0xF {
        0x0 => (ConditionCode::Vs, "o", "vs"),
        0x1 => (ConditionCode::Vc, "no", "vc"),
        0x2 => (ConditionCode::Cc, "b", "b"),
        0x3 => (ConditionCode::Cs, "ae", "ae"),
        0x4 => (ConditionCode::Eq, "e", "eq"),
        0x5 => (ConditionCode::Ne, "ne", "ne"),
        0x6 => (ConditionCode::Ls, "be", "be"),
        0x7 => (ConditionCode::Hi, "a", "a"),
        0x8 => (ConditionCode::Mi, "s", "mi"),
        0x9 => (ConditionCode::Pl, "ns", "pl"),
        0xA => (ConditionCode::None, "p", "p"),
        0xB => (ConditionCode::None, "np", "np"),
        0xC => (ConditionCode::Lt, "l", "l"),
        0xD => (ConditionCode::Ge, "ge", "ge"),
        0xE => (ConditionCode::Le, "le", "le"),
        _ => (ConditionCode::Gt, "g", "gt"),
    }
}

/// Convert an iced register to the shared [`Register`] model.
pub fn from_iced(register: IcedRegister) -> Option<Register> {
    if register == IcedRegister::None {
        return None;
    }

    let name = format!("{register:?}").to_ascii_lowercase();
    let width = (register.size() * 8) as i32;

    match name.as_str() {
        "rip" => return Some(rip()),
        "eip" => {
            return Some(Register::full(
                "eip",
                32,
                RegisterClass::GeneralPurpose,
                -1,
                None,
                0,
                0,
            ))
        }
        "rflags" | "eflags" | "flags" => return Some(rflags()),
        "ah" => return Some(high_byte(0)),
        "ch" => return Some(high_byte(1)),
        "dh" => return Some(high_byte(2)),
        "bh" => return Some(high_byte(3)),
        _ => {}
    }

    let base_index = match name.as_str() {
        "rax" | "eax" | "ax" | "al" => Some(0),
        "rcx" | "ecx" | "cx" | "cl" => Some(1),
        "rdx" | "edx" | "dx" | "dl" => Some(2),
        "rbx" | "ebx" | "bx" | "bl" => Some(3),
        "rsp" | "esp" | "sp" | "spl" => Some(4),
        "rbp" | "ebp" | "bp" | "bpl" => Some(5),
        "rsi" | "esi" | "si" | "sil" => Some(6),
        "rdi" | "edi" | "di" | "dil" => Some(7),
        _ => None,
    };
    if let Some(index) = base_index {
        return Some(gpr(index, width, true));
    }

    if let Some(rest) = name.strip_prefix('r') {
        let (digits, suffix_width) = match rest.chars().last() {
            Some('d') => (&rest[..rest.len() - 1], Some(32)),
            Some('w') => (&rest[..rest.len() - 1], Some(16)),
            Some('b') | Some('l') => (&rest[..rest.len() - 1], Some(8)),
            _ => (rest, None),
        };
        if let Ok(number) = digits.parse::<i32>() {
            if (8..=15).contains(&number) {
                return Some(gpr(number, suffix_width.unwrap_or(width), true));
            }
        }
    }

    if name.starts_with("xmm") || name.starts_with("ymm") || name.starts_with("zmm") {
        if let Ok(index) = name[3..].parse::<i32>() {
            if (0..=31).contains(&index) {
                return Some(Register::full(
                    name,
                    width.max(1),
                    RegisterClass::Vector,
                    index,
                    None,
                    0,
                    0,
                ));
            }
        }
    }

    if name.starts_with("mm") && name.len() == 3 {
        if let Ok(index) = name[2..].parse::<i32>() {
            return Some(Register::full(
                name,
                64,
                RegisterClass::Vector,
                index,
                None,
                0,
                0,
            ));
        }
    }

    if name.starts_with("st") && name.len() == 3 {
        if let Ok(index) = name[2..].parse::<i32>() {
            return Some(Register::full(
                name,
                80,
                RegisterClass::Vector,
                index,
                None,
                0,
                0,
            ));
        }
    }

    if name.starts_with('k') && name.len() >= 2 {
        if let Ok(index) = name[1..].parse::<i32>() {
            return Some(Register::full(
                name,
                width.max(1),
                RegisterClass::Vector,
                index,
                None,
                0,
                0,
            ));
        }
    }

    if matches!(name.as_str(), "es" | "cs" | "ss" | "ds" | "fs" | "gs") {
        return Some(Register::full(
            name,
            width.max(1),
            RegisterClass::System,
            -1,
            None,
            0,
            0,
        ));
    }

    Some(Register::full(
        name,
        width.max(1),
        RegisterClass::GeneralPurpose,
        -1,
        None,
        0,
        0,
    ))
}

fn high_byte(index: i32) -> Register {
    Register::full(
        NAMES8_HIGH[index as usize],
        8,
        RegisterClass::GeneralPurpose,
        index,
        Some(1),
        8,
        0,
    )
}
