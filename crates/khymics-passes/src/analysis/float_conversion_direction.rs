//! Port of `Khymics.Decompiler/Analysis/FloatConversionDirection.cs`.
//!
//! 浮点 ↔ 整数的转换只有一侧是浮点：fcvtzs / fcvtzu 的结果、scvtf / ucvtf 的操作数是整数，有无符号取自指令。落在 SIMD 标量寄存器里
//! （`fcvtzs s0, s0; scvtf s0, s0` 是不经通用寄存器的 `(float)(int)x`）也一样。向量排布（`fcvtzs v0.2s`，升层时记了 simd-lanes）
//! 按 lane 走另一套折叠（il2cpp 的 +Inf 哨兵两条 lane 一起做时是 `fcmeq` + `bit`），定型照旧。重命名定初值、约束传播定终值，判据同一份。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::Signedness;

pub struct FloatConversionDirection;

impl FloatConversionDirection {
    pub(crate) fn produces_integer(attributes: Option<&IndexMap<Arc<str>, Arc<str>>>) -> bool {
        matches!(
            Self::mnemonic(attributes),
            Some(
                "fcvtzs"
                    | "fcvtzu"
                    | "fcvtas"
                    | "fcvtau"
                    | "fcvtms"
                    | "fcvtmu"
                    | "fcvtns"
                    | "fcvtnu"
                    | "fcvtps"
                    | "fcvtpu"
                    | "fjcvtzs"
            )
        ) && Self::is_scalar(attributes)
    }

    pub(crate) fn consumes_integer(attributes: Option<&IndexMap<Arc<str>, Arc<str>>>) -> bool {
        matches!(Self::mnemonic(attributes), Some("scvtf" | "ucvtf")) && Self::is_scalar(attributes)
    }

    pub(crate) fn integer_signedness(
        attributes: Option<&IndexMap<Arc<str>, Arc<str>>>,
    ) -> Signedness {
        match Self::mnemonic(attributes) {
            Some("fcvtzu" | "fcvtau" | "fcvtmu" | "fcvtnu" | "fcvtpu" | "ucvtf") => {
                Signedness::Unsigned
            }
            _ => Signedness::Signed,
        }
    }

    fn mnemonic(attributes: Option<&IndexMap<Arc<str>, Arc<str>>>) -> Option<&str> {
        attributes
            .and_then(|attributes| attributes.get("mnemonic"))
            .map(|value| value.as_ref())
    }

    fn is_scalar(attributes: Option<&IndexMap<Arc<str>, Arc<str>>>) -> bool {
        attributes.is_none_or(|attributes| !attributes.contains_key("simd-lanes"))
    }
}
