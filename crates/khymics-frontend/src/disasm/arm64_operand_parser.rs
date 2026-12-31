//! Port of `Khymics.Decompiler/Disassembly/Arm64OperandParser.cs`.

use khymics_core::ir::OperandShiftKind;

use super::instruction_model::{
    ConditionCode, MemoryOperand, Operand, OperandKind, Register, RegisterClass,
};

pub(crate) struct Arm64OperandParser;

impl Arm64OperandParser {
    pub fn parse(operand_text: &str) -> Vec<Operand> {
        if operand_text.trim().is_empty() {
            return Vec::new();
        }

        let mut result: Vec<Operand> = split_operands(operand_text)
            .into_iter()
            .map(|token| parse_operand(&token))
            .collect();

        let mut index = 0;
        while index + 1 < result.len() {
            let operand = result[index].clone();
            let next = result[index + 1].clone();
            let is_post_index_immediate = next.kind == OperandKind::Immediate;
            let is_post_index_register = operand
                .memory
                .as_ref()
                .is_some_and(|memory| memory.index.is_none() && memory.displacement == 0)
                && next.kind == OperandKind::Register
                && next
                    .register
                    .as_ref()
                    .is_some_and(|reg| reg.class == RegisterClass::GeneralPurpose);
            if let Some(memory) = operand.memory.as_ref() {
                if !memory.write_back && (is_post_index_immediate || is_post_index_register) {
                    let mut updated = operand.clone();
                    if let Some(mem) = updated.memory.as_mut() {
                        mem.post_indexed = true;
                    }
                    result[index] = updated;
                }
            }
            index += 1;
        }

        result
    }

    pub fn parse_register(text: &str) -> Option<Register> {
        let mut name = text.trim().to_lowercase();
        let mut element_index: Option<i32> = None;
        let mut element_width = 0;
        let mut element_count = 0;
        let lane_separator = name.find('.');
        if let Some(sep) = lane_separator {
            let (ew, ei, ec) = parse_vector_arrangement(&name[sep + 1..]);
            element_width = ew;
            element_index = ei;
            element_count = ec;
            name = name[..sep].to_string();
        }

        if name == "sp" || name == "wsp" {
            return Some(Register::full(
                name.clone(),
                if name == "sp" { 64 } else { 32 },
                RegisterClass::StackPointer,
                31,
                None,
                0,
                0,
            ));
        }

        if name == "xzr" || name == "wzr" {
            return Some(Register::full(
                name.clone(),
                if name == "xzr" { 64 } else { 32 },
                RegisterClass::Zero,
                31,
                None,
                0,
                0,
            ));
        }

        if name == "fp" || name == "lr" || name == "ip0" || name == "ip1" {
            let index = match name.as_str() {
                "fp" => 29,
                "lr" => 30,
                "ip0" => 16,
                _ => 17,
            };
            return Some(Register::full(
                name,
                64,
                RegisterClass::GeneralPurpose,
                index,
                None,
                0,
                0,
            ));
        }

        if let Some(x_index) = try_indexed(&name, 'x') {
            return Some(Register::full(
                name,
                64,
                RegisterClass::GeneralPurpose,
                x_index,
                None,
                0,
                0,
            ));
        }

        if let Some(w_index) = try_indexed(&name, 'w') {
            return Some(Register::full(
                name,
                32,
                RegisterClass::GeneralPurpose,
                w_index,
                None,
                0,
                0,
            ));
        }

        let vector_width = if name.is_empty() {
            0
        } else {
            match name.as_bytes()[0] as char {
                'q' => 128,
                // AArch64 NEON arrangement width.
                'v' => {
                    if element_width > 0 && element_count > 0 {
                        element_width * element_count
                    } else {
                        128
                    }
                }
                'd' => 64,
                's' => 32,
                'h' => 16,
                'b' => 8,
                _ => 0,
            }
        };
        if vector_width != 0 {
            let prefix = name.as_bytes()[0] as char;
            if let Some(vector_index) = try_indexed(&name, prefix) {
                return Some(Register::full(
                    name,
                    vector_width,
                    RegisterClass::Vector,
                    vector_index,
                    element_index,
                    element_width,
                    element_count,
                ));
            }
        }

        if name == "nzcv" {
            return Some(Register::new("nzcv", 4, RegisterClass::Flags));
        }

        None
    }

    pub fn parse_condition(mnemonic: &str) -> ConditionCode {
        let Some(separator) = mnemonic.rfind('.') else {
            return ConditionCode::None;
        };
        if separator == mnemonic.len() - 1 {
            return ConditionCode::None;
        }
        parse_condition_token(&mnemonic[separator + 1..])
    }

    pub fn find_branch_target(mnemonic: &str, operands: &[Operand]) -> Option<u64> {
        let normalized = mnemonic.to_lowercase();
        let has_immediate_target = matches!(
            normalized.as_str(),
            "b" | "bl" | "cbz" | "cbnz" | "tbz" | "tbnz"
        ) || normalized.starts_with("b.")
            || normalized.starts_with("bc.");
        if !has_immediate_target {
            return None;
        }

        let immediate = operands
            .iter()
            .rev()
            .find(|item| item.kind == OperandKind::Immediate)
            .and_then(|item| item.immediate);
        immediate.map(|value| value as u64)
    }
}

fn parse_operand(token: &str) -> Operand {
    let text = token.trim();
    if text.starts_with('[') {
        return parse_memory(text);
    }

    if let Some(register) = Arm64OperandParser::parse_register(text) {
        return Operand {
            kind: OperandKind::Register,
            register: Some(register),
            immediate: None,
            memory: None,
            condition: ConditionCode::None,
            text: Some(text.to_string()),
        };
    }

    if let Some(immediate) = try_parse_immediate(text) {
        return Operand::immediate_value(immediate, Some(text.to_string()));
    }

    let condition = parse_condition_token(text);
    if condition == ConditionCode::None {
        Operand::other(text)
    } else {
        Operand::condition_value(condition)
    }
}

fn parse_memory(text: &str) -> Operand {
    let Some(close) = text.rfind(']') else {
        return Operand::other(text);
    };

    let write_back = text[close + 1..].trim().starts_with('!');
    let parts = split_operands(&text[1..close]);
    let mut base_register: Option<Register> = None;
    let mut index_register: Option<Register> = None;
    let mut displacement: i64 = 0;
    let mut shift = 0;
    let mut extend_kind = OperandShiftKind::None;

    if !parts.is_empty() {
        base_register = Arm64OperandParser::parse_register(&parts[0]);
    }

    if parts.len() > 1 {
        index_register = Arm64OperandParser::parse_register(&parts[1]);
        if index_register.is_none() {
            if let Some(value) = try_parse_immediate(&parts[1]) {
                displacement = value;
            }
        }
    }

    if parts.len() > 2 {
        let (kind, parsed_shift) = parse_memory_modifier(&parts[2]);
        extend_kind = kind;
        shift = parsed_shift;
    }

    Operand::memory_value(
        MemoryOperand::full(
            base_register,
            index_register,
            displacement,
            shift,
            write_back,
            false,
            extend_kind,
        ),
        Some(text.to_string()),
    )
}

fn split_operands(text: &str) -> Vec<String> {
    let mut result: Vec<String> = Vec::new();
    let mut start = 0;
    let mut square_depth = 0i32;
    let mut brace_depth = 0i32;

    for (index, ch) in text.char_indices() {
        match ch {
            '[' => square_depth += 1,
            ']' => square_depth -= 1,
            '{' => brace_depth += 1,
            '}' => brace_depth -= 1,
            _ => {}
        }
        if ch != ',' || square_depth != 0 || brace_depth != 0 {
            continue;
        }
        result.push(text[start..index].trim().to_string());
        start = index + ch.len_utf8();
    }

    result.push(text[start..].trim().to_string());
    result
}

fn try_parse_immediate(text: &str) -> Option<i64> {
    let mut normalized = text.trim().trim_start_matches(['#', '=']);
    let negative = normalized.starts_with('-');
    if negative {
        normalized = &normalized[1..];
    }

    if normalized.len() >= 2 && normalized[..2].eq_ignore_ascii_case("0x") {
        if let Ok(unsigned) = u64::from_str_radix(&normalized[2..], 16) {
            let value = unsigned as i64;
            return Some(if negative {
                value.wrapping_neg()
            } else {
                value
            });
        }
    }

    if let Ok(value) = normalized.parse::<i64>() {
        return Some(if negative { -value } else { value });
    }

    None
}

fn parse_memory_modifier(text: &str) -> (OperandShiftKind, i32) {
    let trimmed = text.trim().to_lowercase();
    let space = trimmed.find(' ');
    let name = match space {
        Some(pos) => &trimmed[..pos],
        None => &trimmed[..],
    };
    let kind = match name {
        "lsl" => OperandShiftKind::Lsl,
        "lsr" => OperandShiftKind::Lsr,
        "asr" => OperandShiftKind::Asr,
        "ror" => OperandShiftKind::Ror,
        "sxtb" => OperandShiftKind::Sxtb,
        "sxth" => OperandShiftKind::Sxth,
        "sxtw" => OperandShiftKind::Sxtw,
        "sxtx" => OperandShiftKind::Sxtx,
        "uxtb" => OperandShiftKind::Uxtb,
        "uxth" => OperandShiftKind::Uxth,
        "uxtw" => OperandShiftKind::Uxtw,
        "uxtx" => OperandShiftKind::Uxtx,
        _ => OperandShiftKind::None,
    };
    let separator = trimmed.find('#');
    let shift = match separator {
        Some(pos) => match try_parse_immediate(&trimmed[pos..]) {
            Some(value) => i32::try_from(value).expect("shift must fit in i32"),
            None => 0,
        },
        None => 0,
    };
    (kind, shift)
}

fn parse_condition_token(text: &str) -> ConditionCode {
    match text.trim().to_lowercase().as_str() {
        "eq" => ConditionCode::Eq,
        "ne" => ConditionCode::Ne,
        "cs" | "hs" => ConditionCode::Cs,
        "cc" | "lo" => ConditionCode::Cc,
        "mi" => ConditionCode::Mi,
        "pl" => ConditionCode::Pl,
        "vs" => ConditionCode::Vs,
        "vc" => ConditionCode::Vc,
        "hi" => ConditionCode::Hi,
        "ls" => ConditionCode::Ls,
        "ge" => ConditionCode::Ge,
        "lt" => ConditionCode::Lt,
        "gt" => ConditionCode::Gt,
        "le" => ConditionCode::Le,
        "al" => ConditionCode::Al,
        "nv" => ConditionCode::Nv,
        _ => ConditionCode::None,
    }
}

fn is_ascii_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

fn try_indexed(name: &str, prefix: char) -> Option<i32> {
    if name.len() > 1
        && name.starts_with(prefix)
        && is_ascii_digits(&name[1..])
        && name[1..].parse::<i32>().is_ok()
    {
        let index = name[1..].parse::<i32>().ok()?;
        if (0..=31).contains(&index) {
            return Some(index);
        }
    }
    None
}

/// ARM64 SIMD arrangement: `2s` is a whole register, `s[1]` is lane 1.
fn parse_vector_arrangement(suffix: &str) -> (i32, Option<i32>, i32) {
    let mut element_width = 0;
    let mut element_index: Option<i32> = None;
    let mut element_count = 0;
    if suffix.is_empty() {
        return (element_width, element_index, element_count);
    }

    let mut size_part = suffix;
    if let Some(open) = suffix.find('[') {
        if let Some(close) = suffix[open + 1..].find(']').map(|pos| open + 1 + pos) {
            if close > open + 1 && is_ascii_digits(&suffix[open + 1..close]) {
                element_index = suffix[open + 1..close].parse::<i32>().ok();
            }
        }
        size_part = &suffix[..open];
    }

    if size_part.is_empty() {
        return (element_width, element_index, element_count);
    }

    element_width = match size_part.as_bytes()[size_part.len() - 1] as char {
        'b' => 8,
        'h' => 16,
        's' => 32,
        'd' => 64,
        _ => 0,
    };
    if element_width == 0 || size_part.len() == 1 {
        return (element_width, element_index, element_count);
    }

    let count_part = &size_part[..size_part.len() - 1];
    if is_ascii_digits(count_part) {
        if let Ok(count) = count_part.parse::<i32>() {
            if count > 0 {
                element_count = count;
            }
        }
    }

    (element_width, element_index, element_count)
}
