//! Port of `KnownVectorConstants` from
//! `Khymics.Decompiler/Semantics/KnownVectorConstants.cs`.

pub struct KnownVectorConstants;

impl KnownVectorConstants {
    /// Unity 向量常量（`Vector3.zero`、`Vector3.up` …）的分量值。UnityCsReference
    /// 2020–6000 一致；访问名与背后的 static readonly 字段（`zeroVector`）都认。
    pub fn component(type_name: &str, constant: &str, component: &str) -> Option<f64> {
        if !matches!(type_name, "Vector2" | "Vector3" | "Vector4") {
            return None;
        }
        let name = constant.strip_suffix("Vector").unwrap_or(constant);
        match (name, component) {
            ("zero", _) => Some(0.0),
            ("one", _) => Some(1.0),
            ("up", "y") | ("right", "x") | ("forward", "z") => Some(1.0),
            ("down", "y") | ("left", "x") | ("back", "z") => Some(-1.0),
            ("up" | "down" | "left" | "right" | "forward" | "back", _) => Some(0.0),
            _ => None,
        }
    }
}
