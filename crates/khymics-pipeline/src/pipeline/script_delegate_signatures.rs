//! Port of `Khymics.Decompiler/Pipeline/ScriptDelegateSignatures.cs` (132 lines).
//!
//! 从 script.json 的 C++ 签名取委托 `Invoke` 的形参类型。
//!
//! 委托的 `Invoke`/`BeginInvoke`/`EndInvoke` 是 runtime-implemented：调用走
//! il2cpp 生成的 C++ 代码，不经过反射，所以 metadata 的形参表里没有它们的条目。
//! 但 il2cpp 生成的函数签名本身带着完整形参，dump 出来就在 script.json 里。
//!
//! 解析复用 `ScriptSignatureTypeModel::try_parse`——`__this` 和尾部的
//! `MethodInfo*` 它已经剥掉了。
//!
//! 名字这边要绕一下：script.json 写的是外层限定名（`AdsSystem.AdsCallBack$$Invoke`），
//! 而语义层拿到的委托 `TypeKey` 只有嵌套类型自己的名字。所以按简单名认，同名的
//! 撞上多个就当认不出——宁可不填，也不能填错一个委托的签名。
//!
//! 转储没有 C++ 签名或撞名认不出时，按 metadata 的 `Invoke` 定义取（泛型委托已代换实参）；
//! 返回类型只从那里取。C# 的 `metadata` 自由参在 Rust 落盘为泛型代换入口
//! `FactDbSemanticAdapters::metadata_delegate_invoke` 的闭包面
//! （`metadata_delegate_invoke` 返回 `MetadataDelegateInvokeSignature`，正是 C#
//! `Func<TypeKey, (ImmutableArray<TypeConstraint>, TypeConstraint?)?>` 的落盘对应物）。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::TypeConstraint;
use khymics_core::model::TypeKey;
use khymics_passes::semantics::fact_db_semantic_adapters_delegate_signatures::MetadataDelegateInvokeSignature;
use khymics_passes::semantics::semantic_resolvers::IDelegateSignatureLookup;

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;
use crate::benchmarking::script_signature_type_model::ScriptSignatureTypeModel;

/// C# `ScriptDelegateSignatures(IEnumerable<ScriptMethodRecord>, Func<...>?) : IDelegateSignatureLookup`。
pub struct ScriptDelegateSignatures {
    /// C# `_cache`：按委托简单名缓存 script.json 解析结果。
    cache: Mutex<HashMap<String, Option<Arc<[TypeConstraint]>>>>,
    /// C# `_metadataCache`：按委托类型缓存 metadata 的 Invoke 定义。
    metadata_cache: Mutex<HashMap<TypeKey, Option<MetadataDelegateInvokeSignature>>>,
    /// C# `_invokes`（`ILookup`）：简单所有者名 → 全部 `$$Invoke` 记录。
    invokes: HashMap<String, Vec<ScriptMethodRecord>>,
    /// C# `_metadata`（`adapters.MetadataDelegateInvoke`）。
    metadata:
        Option<Arc<dyn Fn(&TypeKey) -> Option<MetadataDelegateInvokeSignature> + Send + Sync>>,
}

impl ScriptDelegateSignatures {
    pub fn new(
        methods: impl IntoIterator<Item = ScriptMethodRecord>,
        metadata: Option<
            Arc<dyn Fn(&TypeKey) -> Option<MetadataDelegateInvokeSignature> + Send + Sync>,
        >,
    ) -> Self {
        let mut invokes: HashMap<String, Vec<ScriptMethodRecord>> = HashMap::new();
        for method in methods {
            if let Some(owner) = Self::simple_owner(&method.name) {
                invokes.entry(owner).or_default().push(method);
            }
        }
        Self {
            cache: Mutex::new(HashMap::new()),
            metadata_cache: Mutex::new(HashMap::new()),
            invokes,
            metadata,
        }
    }

    /// metadata 的定义说得全时用它：C++ 名字里按值传的结构体（`UnityEngine_Vector3_o`）
    /// 解出来是 Unknown，形参类型不全就绑不了寄存器。泛型委托和只有 C++ 签名说得出
    /// 形参的才看 script.json。
    fn parameters(&self, delegate_type: &TypeKey) -> Option<Arc<[TypeConstraint]>> {
        let resolved = {
            let mut cache = self.cache.lock().expect("script delegate cache poisoned");
            match cache.get(&*delegate_type.name) {
                Some(cached) => cached.clone(),
                None => {
                    let resolved = self.resolve(&delegate_type.name);
                    cache.insert(delegate_type.name.to_string(), resolved.clone());
                    resolved
                }
            }
        };

        if let Some(declared) = self.metadata(delegate_type).map(|m| m.parameters) {
            if !declared.is_empty() || resolved.is_none() {
                return Some(declared);
            }
        }
        resolved
    }

    fn metadata(&self, delegate_type: &TypeKey) -> Option<MetadataDelegateInvokeSignature> {
        let metadata = self.metadata.as_ref()?;
        let mut cache = self
            .metadata_cache
            .lock()
            .expect("script delegate metadata cache poisoned");
        if let Some(cached) = cache.get(delegate_type) {
            return cached.clone();
        }
        let signature = metadata(delegate_type);
        cache.insert(delegate_type.clone(), signature.clone());
        signature
    }

    fn resolve(&self, name: &str) -> Option<Arc<[TypeConstraint]>> {
        let candidates: &Vec<ScriptMethodRecord> = self.invokes.get(name)?;
        if candidates.len() != 1 {
            return None;
        }
        let signature = ScriptSignatureTypeModel::try_parse(&candidates[0], &Self::evidence())?;
        Some(
            signature
                .parameters
                .iter()
                .map(|parameter| parameter.ty.clone())
                .collect::<Vec<_>>()
                .into(),
        )
    }

    /// `外层.委托名$$Invoke` 里那个委托名。不是 `Invoke` 就返回 `None`。
    fn simple_owner(name: &str) -> Option<String> {
        let at = name.rfind("$$")?;
        if at == 0 || &name[at + 2..] != "Invoke" {
            return None;
        }
        let owner = &name[..at];
        match owner.rfind('.') {
            Some(dot) => Some(owner[dot + 1..].to_string()),
            None => Some(owner.to_string()),
        }
    }

    fn evidence() -> EvidenceSet {
        EvidenceSet::new([EvidenceRef::new(
            EvidenceSourceKind::Metadata,
            EvidenceConfidence::Fact,
            "script.delegate",
            "script.json 里 Invoke 的 C++ 签名",
        )])
    }
}

impl IDelegateSignatureLookup for ScriptDelegateSignatures {
    /// C# `InvokeParameterTypes`。
    fn invoke_parameter_types(&self, delegate_type: &TypeKey) -> Arc<[TypeConstraint]> {
        self.parameters(delegate_type)
            .unwrap_or_else(|| Arc::from(Vec::<TypeConstraint>::new()))
    }

    /// C# `InvokeReturnType`：只从 metadata 取。
    fn invoke_return_type(&self, delegate_type: &TypeKey) -> Option<TypeConstraint> {
        self.metadata(delegate_type)?.return_type
    }

    /// C# `InvokeArity`。
    fn invoke_arity(&self, delegate_type: &TypeKey) -> Option<i32> {
        self.parameters(delegate_type)
            .map(|parameters| parameters.len() as i32)
    }
}
