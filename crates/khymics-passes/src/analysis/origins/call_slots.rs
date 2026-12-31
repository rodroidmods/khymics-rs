//! Port of `Khymics.Decompiler/Analysis/Origins/CallSlots.cs`.
//!
//! 调用指令的输入各在哪颗传参寄存器里。「这一格是哪颗寄存器」看它在输入里的位置，不看值叫什么。

use std::sync::Arc;

use khymics_core::ir::SsaOperation;

pub struct CallSlots;

fn parse_digits(text: &str) -> Option<i32> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse::<i32>().ok()
}

fn split_register(name: &str) -> Option<(&str, i32)> {
    let digit_index = name.find(|ch: char| ch.is_ascii_digit())?;
    if digit_index == 0 || digit_index >= name.len() {
        return None;
    }
    let prefix = &name[..digit_index];
    let number = parse_digits(&name[digit_index..])?;
    Some((prefix, number))
}

fn attribute<'a>(operation: &'a SsaOperation, key: &str) -> Option<&'a str> {
    operation
        .attributes
        .as_ref()
        .and_then(|attributes| attributes.get(key))
        .map(|value| value.as_ref())
}

impl CallSlots {
    /// 各输入所在的寄存器名（间接目标那一格不算，长度到它为止）；输入个数与布局对不上（被裁过）为空。
    pub fn registers(call: &SsaOperation) -> Option<Vec<Arc<str>>> {
        let layout = attribute(call, "argument-registers").filter(|layout| !layout.is_empty())?;

        let mut names: Vec<Arc<str>> = Vec::new();
        for part in layout
            .split(',')
            .map(|part| part.trim())
            .filter(|part| !part.is_empty())
        {
            let Some(dash) = part.find('-') else {
                names.push(Arc::from(part));
                continue;
            };
            let start_text = part[..dash].trim();
            let end_text = part[dash + 1..].trim();
            let (start_prefix, from) = split_register(start_text)?;
            let (end_prefix, to) = split_register(end_text)?;
            if !start_prefix.eq_ignore_ascii_case(end_prefix) || from > to {
                return None;
            }
            let mut register = from;
            while register <= to {
                names.push(Arc::from(format!("{}{}", start_prefix, register)));
                register += 1;
            }
        }

        let expected = Self::target_input(call)
            .map(|index| index as usize)
            .unwrap_or(call.inputs.len());
        if expected == names.len() {
            Some(names)
        } else {
            None
        }
    }

    /// 间接调用（`blr xn`）的目标在输入里的下标；直接调用为空。
    pub fn target_input(call: &SsaOperation) -> Option<i32> {
        if attribute(call, "indirect") != Some("true") {
            return None;
        }
        let text = attribute(call, "target-input-index")?;
        let index = parse_digits(text)?;
        if index >= 0 && (index as usize) < call.inputs.len() {
            Some(index)
        } else {
            None
        }
    }

    /// 直接调用（`bl 地址`）的目标地址；间接调用、没记目标的为空。
    pub fn direct_target(call: &SsaOperation) -> Option<u64> {
        let text = attribute(call, "target").filter(|text| !text.is_empty())?;
        let digits = if text.len() >= 2 && text[..2].eq_ignore_ascii_case("0x") {
            &text[2..]
        } else {
            text
        };
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return None;
        }
        let target = u64::from_str_radix(digits, 16).ok()?;
        if target != 0 { Some(target) } else { None }
    }
}
