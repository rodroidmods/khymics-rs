//! Port of `Khymics.Decompiler/Benchmarking/ElfPltMathCallResolver.cs` (65 lines).
//!
//! `bl PLT` 按 ELF 导入符号收成 `Mathf`/`MathF`/`Math`。
//!
//! IL2CPP 把 `Mathf.Log10` 编成对 `log10f` 的直接调用；包装方法本身还带着
//! cctor 检查，`ScriptBranchThunks` 认的「入口第一条就是 `b PLT`」对不上。
//! 这是 ELF + libm + AAPCS64（浮点从 v0 起）的约定：本解析器先看操作属性
//! 里的 `target` 地址，命中 PLT 符号表且 libm 名能绑上时以 Fact 证据返回
//! `CallTargetBinding`，否则原样转手给回退解析器。
//!
//! NOTE(port): `LibmMathBindings::try_bind` 由同批 `libm_math_bindings`
//! 端口提供，假设签名为
//! `try_bind(symbol: &str, unity_mathf: Option<&TypeKey>, evidence: &EvidenceSet) -> Option<CallTargetBinding>`
//! （C# `TryBind(string, TypeKey?, EvidenceSet, out CallTargetBinding)` 的惯用
//! Rust 形态）；集成时以该文件落盘签名为准对齐。

use std::collections::BTreeMap;
use std::sync::Arc;

use khymics_core::evidence::{
    EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind, ProvenFact,
};
use khymics_core::ir::{SsaMethod, SsaOperation};
use khymics_core::model::TypeKey;
use khymics_passes::semantics::semantic_resolvers::{CallTargetBinding, ICallTargetResolver};

use crate::benchmarking::libm_math_bindings::LibmMathBindings;

/// C# `public sealed class ElfPltMathCallResolver(...) : ICallTargetResolver`。
pub struct ElfPltMathCallResolver {
    plt_symbols: BTreeMap<u64, String>,
    fallback: Arc<dyn ICallTargetResolver>,
    unity_mathf: Option<TypeKey>,
}

impl ElfPltMathCallResolver {
    /// C# 主构造 `(IReadOnlyDictionary<ulong,string> pltSymbols,
    /// ICallTargetResolver fallback, TypeKey? unityMathf = null)` 的三参形态；
    /// `pltSymbols`/`fallback` 为空时 C# 抛 `ArgumentNullException`，Rust 侧
    /// 由类型系统保证非空（不可选入参），故无对应检查。
    pub fn new(
        plt_symbols: BTreeMap<u64, String>,
        fallback: Arc<dyn ICallTargetResolver>,
        unity_mathf: Option<TypeKey>,
    ) -> Self {
        Self {
            plt_symbols,
            fallback,
            unity_mathf,
        }
    }

    /// C# 两参构造点（`unityMathf` 取默认 `null`）。
    pub fn without_unity_mathf(
        plt_symbols: BTreeMap<u64, String>,
        fallback: Arc<dyn ICallTargetResolver>,
    ) -> Self {
        Self::new(plt_symbols, fallback, None)
    }

    /// C# `TryAddress(string value, out ulong address)`：可选 `0x`/`0X` 前缀，
    /// 其余按十六进制解析（`NumberStyles.AllowHexSpecifier`：只认十六进制数字，
    /// 不认符号与空白）。
    fn try_address(value: &str) -> Option<u64> {
        let text = if value.len() >= 2
            && value
                .get(..2)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("0x"))
        {
            &value[2..]
        } else {
            value
        };
        if text.is_empty() || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(text, 16).ok()
    }
}

impl ICallTargetResolver for ElfPltMathCallResolver {
    fn resolve_call(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<CallTargetBinding>> {
        let text = operation
            .attributes
            .as_ref()
            .and_then(|attributes| attributes.get("target"));
        if let Some(text) = text {
            if let Some(address) = Self::try_address(text) {
                if let Some(symbol) = self.plt_symbols.get(&address) {
                    if let Some(binding) = LibmMathBindings::try_bind(
                        symbol,
                        self.unity_mathf.as_ref(),
                        &operation.evidence,
                    ) {
                        let proof = EvidenceSet::new([EvidenceRef {
                            source_kind: EvidenceSourceKind::Derived,
                            confidence: EvidenceConfidence::Fact,
                            rule_id: Arc::from("elf.plt-libm"),
                            note: Arc::from(
                                format!("PLT 导入 {symbol} 对应 {}", binding.display_name).as_str(),
                            ),
                            address_start: Some(address),
                            address_end: Some(address),
                            metadata_token: None,
                            image_hash: None,
                            unity_profile: None,
                        }]);
                        return Some(ProvenFact::new(
                            binding,
                            EvidenceConfidence::Fact,
                            operation.evidence.union(&proof),
                        ));
                    }
                }
            }
        }

        self.fallback.resolve_call(method, operation)
    }
}
