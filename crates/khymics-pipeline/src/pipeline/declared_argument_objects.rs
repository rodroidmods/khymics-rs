//! Port of `Khymics.Decompiler/Pipeline/DeclaredArgumentObjects.cs` (125 lines).
//!
//! 经传参寄存器交给直接调用的帧对象至少有多大（metadata 签名 + AAPCS64）：
//! 值类型实例方法的 this 指着整颗声明类型的值，sret 缓冲（x8）是整颗返回值，
//! 按引用传的 >16 字节值类型实参、ref / out 值类型形参指着整颗形参类型的值。
//! 被调方的机器码只说明它读写到哪儿（`ElfPointerExtent`）：
//! spine MecanimTranslator 把 36 字节的 AnimatorStateInfo 交给 `get_fullPathHash`
//! （只碰前 12 字节）、`get_normalizedTime`（16 字节），按被调方碰到的范围切，
//! 这颗值在帧上就散成几段，整颗拷贝认不出来、逐字段抄出私有字段（CS0122）。
//! 对象的范围取两者中大的那个。地址上没有脚本记录、签名解析不出来时不给下限
//! （只用机器码的范围）。
//!
//! NOTE(port) — `IInstanceFieldLookup` 的上下文参：C# 的
//! `fields.IsValueType(key)` / `fields.UnboxedInstanceSize(key)` 只有类型键一参；
//! Rust 落盘面（`khymics_passes::semantics::semantic_resolvers::IInstanceFieldLookup`）
//! 多一个 `context_declaring_type: Option<&TypeKey>`。本文件没有"正在反编译的方法"
//! 可作上下文（C# 同样没有），一律传 `None`。

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use khymics_core::ir::TypeConstraint;
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::call_abi;
use khymics_frontend::disasm::aapcs64_models::{
    Aapcs64HiddenArgumentKind, Aapcs64MethodSignature, Aapcs64Parameter,
};
use khymics_passes::semantics::semantic_resolvers::{AbiLayoutClassifier, IInstanceFieldLookup};

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;
use crate::benchmarking::script_signature_type_model::{
    ScriptParsedSignature, ScriptSignatureTypeModel,
};

/// C# `DeclaredArgumentObjects(IEnumerable<ScriptMethodRecord>,
/// ScriptSignatureTypeModel, IAbiLayoutClassifier, IInstanceFieldLookup?)`。
pub struct DeclaredArgumentObjects {
    /// 按地址分组的脚本记录（C# `_records`，`Address != 0`）。
    records: HashMap<u64, Vec<ScriptMethodRecord>>,
    /// C# `_cache`：`(Target, Register) -> Bytes`；寄存器只有 `x0`–`x8` 八种，按序号记键不分配。
    cache: Mutex<HashMap<(u64, u8), Option<i64>>>,
    signatures: Arc<ScriptSignatureTypeModel>,
    abi: Arc<dyn AbiLayoutClassifier + Send + Sync>,
    fields: Option<Arc<dyn IInstanceFieldLookup + Send + Sync>>,
}

impl DeclaredArgumentObjects {
    pub fn new(
        records: impl IntoIterator<Item = ScriptMethodRecord>,
        signatures: Arc<ScriptSignatureTypeModel>,
        abi: Arc<dyn AbiLayoutClassifier + Send + Sync>,
        fields: Option<Arc<dyn IInstanceFieldLookup + Send + Sync>>,
    ) -> Self {
        let mut grouped: HashMap<u64, Vec<ScriptMethodRecord>> = HashMap::new();
        for record in records {
            if record.address != 0 {
                grouped.entry(record.address).or_default().push(record);
            }
        }
        Self {
            records: grouped,
            cache: Mutex::new(HashMap::new()),
            signatures,
            abi,
            fields,
        }
    }

    /// 交给 `target` 的 `register`（x0–x8）指着的对象至少多少字节；说不清时为 `None`。
    ///
    /// C# `Bytes(ulong, string)`。
    pub fn bytes(&self, target: u64, register: &str) -> Option<i64> {
        let bytes = register.as_bytes();
        if bytes.len() != 2 || bytes[0] != b'x' || !bytes[1].is_ascii_digit() {
            return self.compute(target, register);
        }
        let key = (target, bytes[1] - b'0');
        {
            let cache = self.cache.lock().expect("declared-object cache poisoned");
            if let Some(cached) = cache.get(&key) {
                return *cached;
            }
        }
        let computed = self.compute(target, register);
        self.cache
            .lock()
            .expect("declared-object cache poisoned")
            .insert(key, computed);
        computed
    }

    fn compute(&self, target: u64, register: &str) -> Option<i64> {
        let Some(candidates) = self.records.get(&target) else {
            if trace() {
                eprintln!("[declared-obj] 0x{target:X} {register} -> no script record");
            }
            return None;
        };

        let mut largest: Option<i64> = None;
        for record in candidates {
            let Some((signature, _)) = self.signatures.try_get_call_signature(record) else {
                if trace() {
                    eprintln!(
                        "[declared-obj] 0x{target:X} {register} {} → 签名解析不出",
                        record.method()
                    );
                }
                continue;
            };

            let bytes = self.bytes_for(record, &signature, register);
            if trace() {
                eprintln!(
                    "[declared-obj] 0x{target:X} {register} {} static={} → {}",
                    record.method(),
                    signature.is_static,
                    bytes
                        .map(|b| b.to_string())
                        .unwrap_or_else(|| "-".to_string()),
                );
            }

            if let Some(found) = bytes {
                largest = Some(largest.unwrap_or(0).max(found));
            }
        }

        largest
    }

    fn bytes_for(
        &self,
        record: &ScriptMethodRecord,
        signature: &ScriptParsedSignature,
        register: &str,
    ) -> Option<i64> {
        if register == "x8" {
            return self.indirect_bytes(&signature.return_type);
        }

        let method = record.method();
        if register == "x0" && !signature.is_static {
            return if self.is_value_type(&method.declaring_type) {
                self.value_bytes(&method.declaring_type)
            } else {
                None
            };
        }

        let layout = call_abi::classify(&Aapcs64MethodSignature::full(
            self.abi.classify(&signature.return_type),
            signature
                .parameters
                .iter()
                .map(|parameter| {
                    Aapcs64Parameter::new(
                        parameter.name.clone(),
                        self.abi.classify_parameter(&parameter.ty),
                    )
                })
                .collect(),
            !signature.is_static,
            false,
            false,
        ));
        let users: Vec<_> = layout
            .parameters
            .iter()
            .filter(|entry| entry.parameter.hidden_kind == Aapcs64HiddenArgumentKind::None)
            .collect();
        for (index, user) in users.iter().enumerate() {
            if index >= signature.parameters.len() {
                break;
            }
            if !user.location.registers.iter().any(|r| r == register) {
                continue;
            }

            let ty = &signature.parameters[index].ty;
            return match ty {
                TypeConstraint::ManagedByRef {
                    ty: Some(referenced),
                    ..
                } if self.is_value_type(referenced) => self.value_bytes(referenced),
                other => self.indirect_bytes(other),
            };
        }

        None
    }

    /// 按值传 / 返回的值类型经指针间接传递（AAPCS64：不是 HFA、大于 16 字节的复合值）时，
    /// 那颗副本有多大。
    fn indirect_bytes(&self, ty: &TypeConstraint) -> Option<i64> {
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty
            && !self.abi.classify(ty).is_homogeneous_floating_aggregate()
            && let Some(bytes) = self.value_bytes(key)
            && bytes > 16
        {
            Some(bytes)
        } else {
            None
        }
    }

    /// 值类型未装箱的体积（metadata 的 instance_size 去掉对象头）。
    fn value_bytes(&self, key: &TypeKey) -> Option<i64> {
        let fields = self.fields.as_ref()?;
        let size = fields.unboxed_instance_size(key, None)?;
        if size > 0 {
            Some(i64::from(size))
        } else {
            None
        }
    }

    fn is_value_type(&self, key: &TypeKey) -> bool {
        self.fields
            .as_ref()
            .and_then(|fields| fields.is_value_type(key, None))
            == Some(true)
    }
}

/// IL2CPP_TRACE_DECLAREDOBJ=1：每次查询的结果与原因。
fn trace() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| khymics_passes::cached_env!("IL2CPP_TRACE_DECLAREDOBJ") == Some("1"))
}
