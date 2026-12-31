//! Port of `Khymics.Decompiler/Compatibility/LegacyJson.cs` (63 lines).
//!
//! Faithful 1:1 over `serde_json::Value`: `JsonElement` maps to `Value`,
//! `TryGetProperty` to `Value::get`, and the C# `InvalidDataException`
//! throws to `Err(String)` returns carrying the identical Chinese text.
//! `EvidenceAt` keeps the C# literal note `由旧 Python IR 导入` and the
//! `EvidenceRef::instruction(address, 0, rule_id, …)` shape (port already
//! in `khymics-core`, so the raw `serde_json` helper stays dependency-light
//! apart from core's `EvidenceSet`/`EvidenceRef`).

use khymics_core::evidence::{EvidenceRef, EvidenceSet};
use serde_json::Value;

/// C# `internal static class LegacyJson` (namespace `Khymics.Decompiler.Compatibility`).
pub struct LegacyJson;

impl LegacyJson {
    /// C# `RequiredString(JsonElement value, string name)`:
    /// present property → `GetString() ?? throw InvalidDataException("字段 {name} 为空。")`;
    /// absent → `throw InvalidDataException("缺少字段 {name}。")`.
    ///
    /// `Err` carries the exact C# exception message. A present non-string
    /// property makes .NET `GetString()` throw `InvalidOperationException`;
    /// no faithful `Err` arm exists for it in C# either (it is not the
    /// `InvalidDataException` above), so it panics here like the original
    /// runtime failure rather than masquerading as the empty-field case.
    pub fn required_string(value: &Value, name: &str) -> Result<String, String> {
        match value.get(name) {
            Some(property) => match property.as_str() {
                Some(s) => Ok(s.to_owned()),
                None if property.is_null() => Err(format!("字段 {name} 为空。")),
                None => panic!("JsonElement.GetString called on non-string property {name}"),
            },
            None => Err(format!("缺少字段 {name}。")),
        }
    }

    /// C# `OptionalString(JsonElement value, string name)`:
    /// present *and* `ValueKind == String` → `GetString()`, else `null`.
    pub fn optional_string(value: &Value, name: &str) -> Option<String> {
        match value.get(name) {
            Some(property) => property.as_str().map(str::to_owned),
            None => None,
        }
    }

    /// C# `OptionalInt32(JsonElement value, string name)`:
    /// `TryGetInt32` succeeds only for a number in `i32` range.
    pub fn optional_int32(value: &Value, name: &str) -> Option<i32> {
        value
            .get(name)
            .and_then(Value::as_i64)
            .and_then(|n| i32::try_from(n).ok())
    }

    /// C# `OptionalUInt64(JsonElement value, string name)`:
    /// `TryGetUInt64` succeeds only for a non-negative number in `u64` range.
    pub fn optional_u_int64(value: &Value, name: &str) -> Option<u64> {
        value.get(name).and_then(Value::as_u64)
    }

    /// C# `EvidenceAt(JsonElement value, ulong fallback, string ruleId)`.
    pub fn evidence_at(value: &Value, fallback: u64, rule_id: &str) -> EvidenceSet {
        let address = Self::optional_u_int64(value, "address").unwrap_or(fallback);
        EvidenceSet::new([EvidenceRef::instruction(
            address,
            0,
            rule_id,
            "由旧 Python IR 导入",
        )])
    }

    /// C# `Operator(string operation)`: the full opcode→C# operator table;
    /// unmapped names pass through unchanged.
    pub fn operator(operation: &str) -> &str {
        match operation {
            "add" | "fadd" => "+",
            "sub" | "fsub" => "-",
            "mul" | "fmul" => "*",
            "sdiv" | "udiv" | "fdiv" => "/",
            "frem" => "%",
            "and" => "&",
            "or" => "|",
            "xor" => "^",
            "logical_and" => "&&",
            "logical_or" => "||",
            "shl" => "<<",
            "shr" | "asr" => ">>",
            "eq" => "==",
            "ne" => "!=",
            "lt" | "ult" => "<",
            "le" | "ule" => "<=",
            "gt" | "ugt" => ">",
            "ge" | "uge" => ">=",
            "neg" | "fneg" => "-",
            "not" => "~",
            "logical_not" => "!",
            other => other,
        }
    }
}
