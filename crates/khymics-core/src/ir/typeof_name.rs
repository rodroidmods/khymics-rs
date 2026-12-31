//! Port of `Khymics.Decompiler/Ir/TypeofName.cs`.

use crate::model::TypeKey;

/// Type arguments carried in a `typeof` token name
/// (`metadata.type:{assembly}:{full name}`). Usage names do not carry arguments
/// by themselves — `List`1` could be `List<int>` or open `List<>` — and typeof
/// folding replaces the expression type with `System.Type`, so the type key's
/// arguments never reach the emitter. The typeof name therefore appends the
/// argument list to the full name: closed writes
/// `SortedSet`1<Ns.PathNodeId>`, open writes `List`1<>`, `Dictionary`2<,>`.
pub struct TypeofName;

impl TypeofName {
    /// Token-name body with arguments `{assembly}:{full name}<args,…>`; without
    /// arguments it is `TypeKey.ToString()`.
    pub fn of(ty: &TypeKey) -> String {
        format!("{}:{}", ty.assembly, Self::printed(ty))
    }

    /// Open generic definition: full name (with total backtick arity) followed
    /// by an empty argument list.
    pub fn open(name: &str, arity: i32) -> String {
        format!("{}<{}>", name, ",".repeat((arity - 1).max(0) as usize))
    }

    /// Split the trailing `<…>` group (top-level commas; empty entries are open
    /// argument slots) when its count matches the head's total backtick arity.
    pub fn try_split(full_name: &str) -> Option<(String, Vec<String>)> {
        if !full_name.ends_with('>') {
            return None;
        }

        let chars: Vec<char> = full_name.chars().collect();
        let mut depth = 0;
        let mut open: Option<usize> = None;
        let mut index = chars.len().saturating_sub(1);
        while index > 0 {
            let character = chars[index];
            if character == '>' {
                depth += 1;
            } else if character == '<' {
                depth -= 1;
                if depth == 0 {
                    open = Some(index);
                    break;
                }
            }
            index -= 1;
        }

        let open = open?;
        if open == 0 {
            return None;
        }

        let head: String = chars[..open].iter().copied().collect();
        let inner: String = chars[open + 1..chars.len() - 1].iter().copied().collect();
        let parts = Self::split_top_level(&inner);
        if parts.len() as i32 != Self::arity(&head) {
            return None;
        }

        Some((head, parts))
    }

    fn printed(ty: &TypeKey) -> String {
        if ty.is_constructed() {
            format!(
                "{}<{}>",
                ty.full_name(),
                ty.arguments()
                    .iter()
                    .map(Self::printed)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        } else {
            ty.full_name()
        }
    }

    /// Total backtick arity over the `.` / `+` separated segments.
    fn arity(name: &str) -> i32 {
        let mut total = 0i32;
        for segment in name.split(['.', '+']) {
            if let Some(tick) = segment.rfind('`') {
                let digits = &segment[tick + 1..];
                if let Some(value) = parse_ascii_int32(digits) {
                    total = total.wrapping_add(value);
                }
            }
        }
        total
    }

    fn split_top_level(text: &str) -> Vec<String> {
        let mut parts = Vec::new();
        let mut angle_depth = 0i32;
        let mut bracket_depth = 0i32;
        let mut start = 0usize;
        for (index, character) in text.char_indices() {
            match character {
                '<' => angle_depth += 1,
                '>' => angle_depth -= 1,
                '[' => bracket_depth += 1,
                ']' => bracket_depth -= 1,
                ',' if angle_depth == 0 && bracket_depth == 0 => {
                    parts.push(text[start..index].trim().to_string());
                    start = index + 1;
                }
                _ => {}
            }
        }

        parts.push(text[start..].trim().to_string());
        parts
    }
}

/// `int.TryParse` with `NumberStyles.None`: digits only, no sign/whitespace.
fn parse_ascii_int32(text: &str) -> Option<i32> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }

    text.parse::<i32>().ok()
}
