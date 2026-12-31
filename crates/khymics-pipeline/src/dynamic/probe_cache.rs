//! Port of `Khymics.Decompiler/Dynamic/ProbeCache.cs` (202 lines):
//! `ProbeCacheKey` (readonly record struct)、`IProbeCache` 与
//! `FileProbeCache`（原子写 JSON 信封到 `{root}/{key[..2]}/{key}.json`）。
//!
//! NOTE(port) — SHA-256 seam: C# calls `SHA256.HashData` for the request
//! hash and routes the config/digest hashes through
//! `BehaviorDigestBuilder.Hash`. `khymics-pipeline` declares no `sha2`
//! dependency, so — exactly as `cutover_gate.rs` /
//! `behavior_digest.rs` — every hashing entry point takes an extra
//! `sha256: &dyn Sha256Provider`
//! ([`crate::verification::cutover_gate::Sha256Provider`]) parameter:
//! `ProbeCacheKey::create(..., sha256)`, `read(key, sha256)` (the C#
//! `ReadAsync` verifies the digest, which hashes). `write` hashes nothing
//! and takes no provider.
//!
//! NOTE(port) — async/CancellationToken: C# `ValueTask ... ReadAsync/
//! WriteAsync(..., CancellationToken)` becomes synchronous
//! `read(&self, key, sha256) -> Option<BehaviorDigest>` /
//! `write(&self, key, digest) -> Result<(), String>`; cancellation is not
//! observed between the file operations (the reads/writes are single
//! small-file operations).
//!
//! NOTE(port) — JSON wire format: C# `JsonSerializer` with camelCase
//! naming, indented output and `WhenWritingNull`. This port emits the
//! same envelope (`schema`, `key`, `digest`) and the same camelCase
//! `BehaviorDigest` fields through `serde_json::Value` (indented), with
//! enums as their C# member names and the get-only computed
//! `isPromotionEligible` included after the constructor properties
//! exactly as .NET reflection enumerates them. Byte-level differences
//! from .NET that remain (interop with C#-written cache files only, never
//! Rust round-trips): .NET's default encoder escapes some characters
//! (`<`, `>`, `&`, non-ASCII) as `\uXXXX` while this writer emits raw
//! UTF-8; .NET indented output uses `\r\n` on Windows; `serde_json`
//! without the `preserve_order` feature sorts object keys. The read
//! side accepts any key order and ignores unknown fields (including
//! `isPromotionEligible`), matching the C# deserializer. Sealing/
//! verifying within the Rust port is self-consistent either way.
//!
//! NOTE(port) — C# throw surfaces: malformed keys / whitespace arguments
//! surface as `Err(String)` (`new` / `create` / `FileProbeCache::new` /
//! `write`); `read` mirrors the C# catch-all (`JsonException` /
//! `IOException` / `InvalidOperationException` / `NullReferenceException`
//! → `None`), except `GetPath`'s default-key throw, which in C# precedes
//! the try block and therefore propagates — here it panics. The temp
//! file suffix uses a process counter instead of `Guid.NewGuid():N`
//! (same uniqueness purpose, as in `benchmark_artifacts::write_atomic`).
//!
//! NOTE(port) — `String.Length` in `ComputeRequestHash` counts UTF-16
//! code units; `utf16_len` reproduces that for segment/slot/register
//! names. C# `{value:x}`/`{bool}` interpolation keeps the lowercase-hex
//! and `True`/`False` forms (see `behavior_digest::csharp_bool`).

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

use crate::verification::cutover_gate::Sha256Provider;

use super::behavior_digest::{
    BehaviorDigest, BehaviorDigestBuilder, csharp_bool, is_null_or_white_space,
};
use super::probe_models::{
    CallKind, MemoryAccessKind, ProbeCase, ProbeConfig, ProbeRequest, StopReason,
};

/// C# `public readonly record struct ProbeCacheKey`。
///
/// `Default` 是 C# `default(ProbeCacheKey)`（`Value == null`）的对应面：
/// 空字符串值，`FileProbeCache::get_path` 对其抛
/// `"缓存键不能使用默认值。"`（与 C# 一致）。
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ProbeCacheKey {
    pub value: String,
}

impl ProbeCacheKey {
    /// C# `public ProbeCacheKey(string value)`：必须恰为 64 位十六进制
    /// 字符（`Uri.IsHexDigit`：0-9/a-f/A-F），规范化为小写不变量。
    pub fn new(value: impl Into<String>) -> Result<Self, String> {
        let value = value.into();
        if value.encode_utf16().count() != 64 || !value.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err("缓存键必须是 64 位 SHA256 十六进制字符串。".to_string());
        }
        Ok(Self {
            value: value.to_lowercase(),
        })
    }

    /// C# `public static ProbeCacheKey Create(ProbeRequest request,
    /// ProbeConfig config, string executorId, string irSchema =
    /// "machine-ir/1")`。
    ///
    /// NOTE(port): extra trailing `sha256` parameter — see the
    /// module-level SHA-256 seam. The argument-null/whitespace throws
    /// surface as `Err(String)`.
    pub fn create(
        request: &ProbeRequest,
        config: &ProbeConfig,
        executor_id: &str,
        ir_schema: &str,
        sha256: &dyn Sha256Provider,
    ) -> Result<Self, String> {
        if is_null_or_white_space(&request.image_hash) {
            return Err(null_or_white_space("imageHash"));
        }
        if is_null_or_white_space(&request.profile_hash) {
            return Err(null_or_white_space("profileHash"));
        }
        if is_null_or_white_space(executor_id) {
            return Err(null_or_white_space("executorId"));
        }
        if is_null_or_white_space(ir_schema) {
            return Err(null_or_white_space("irSchema"));
        }
        let canonical = format!(
            "cache=il2cpp-probe-cache/1\nimage={}\nentry=0x{:x}\nprofile={}\narch={:?}\npointer={}\nendian={:?}\nthumb={}\ncase={}\nconfig={}\nrequest={}\nexecutor={}\nir={}",
            request.image_hash.trim().to_lowercase(),
            request.entry_address,
            request.profile_hash.trim().to_lowercase(),
            request.abi.architecture,
            request.abi.pointer_size,
            request.abi.endianness,
            csharp_bool(request.arm32_thumb),
            request.case,
            BehaviorDigestBuilder::compute_config_hash(config, sha256)?,
            compute_request_hash(request, sha256),
            executor_id,
            ir_schema,
        );
        Self::new(BehaviorDigestBuilder::hash(&canonical, sha256))
    }

    /// C# `Create` 的默认 schema 形态（`irSchema = "machine-ir/1"`）。
    pub fn create_with_default_ir_schema(
        request: &ProbeRequest,
        config: &ProbeConfig,
        executor_id: &str,
        sha256: &dyn Sha256Provider,
    ) -> Result<Self, String> {
        Self::create(request, config, executor_id, "machine-ir/1", sha256)
    }

    /// C# `ToString() => Value`。
    pub fn as_str(&self) -> &str {
        &self.value
    }
}

impl std::fmt::Display for ProbeCacheKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.value)
    }
}

/// C# 私有 `ComputeRequestHash`：段/哨兵按请求顺序（不排序），寄存器按
/// 请求顺序；名字长度为 UTF-16 码元数，段数据摘要为对原始字节的
/// SHA-256（小写十六进制）。
fn compute_request_hash(request: &ProbeRequest, sha256: &dyn Sha256Provider) -> String {
    let mut text = String::new();
    for segment in &request.segments {
        text.push_str(&format!(
            "s={}:{}:0x{:x}:{}:{}:{}:",
            utf16_len(&segment.name),
            segment.name,
            segment.address,
            segment.effective_size(),
            segment.permissions.bits(),
            csharp_bool(segment.is_plt),
        ));
        text.push_str(&to_hex_lower(&sha256.sha256(&segment.data)));
        text.push('\n');
    }
    for slot in &request.sentinels {
        text.push_str(&format!(
            "m={}:{}:0x{:x}:{}:{}:",
            utf16_len(&slot.name),
            slot.name,
            slot.address,
            slot.size,
            csharp_bool(slot.writable),
        ));
        text.push_str(&to_hex_lower(&sha256.sha256(&slot.initial_data)));
        text.push('\n');
    }
    for register in &request.registers {
        text.push_str(&format!(
            "r={}:{}:0x{:x}\n",
            utf16_len(&register.name),
            register.name,
            register.value,
        ));
    }
    BehaviorDigestBuilder::hash(&text, sha256)
}

/// C# `public interface IProbeCache` —— 见模块头 NOTE(port)：
/// async `ReadAsync`/`WriteAsync` 落为同步 `read`/`write`。
pub trait IProbeCache {
    /// C# `ValueTask<BehaviorDigest?> ReadAsync(ProbeCacheKey key,
    /// CancellationToken cancellationToken = default)`。
    ///
    /// NOTE(port): extra `sha256` parameter (digest verification hashes);
    /// the cancellation token is not modelled (see the module header).
    fn read(&self, key: &ProbeCacheKey, sha256: &dyn Sha256Provider) -> Option<BehaviorDigest>;

    /// C# `ValueTask WriteAsync(ProbeCacheKey key, BehaviorDigest digest,
    /// CancellationToken cancellationToken = default)`。
    ///
    /// NOTE(port): the cancellation token is not modelled (see the
    /// module header).
    fn write(&self, key: &ProbeCacheKey, digest: &BehaviorDigest) -> Result<(), String>;
}

/// C# `public sealed class FileProbeCache : IProbeCache`。
pub struct FileProbeCache {
    root: PathBuf,
}

impl FileProbeCache {
    /// C# `private const string Schema = "il2cpp-probe-cache/1";`。
    pub const SCHEMA: &'static str = "il2cpp-probe-cache/1";

    /// C# `public FileProbeCache(string root)`：空白抛参数异常，
    /// 根目录经 `Path.GetFullPath` 词法绝对化。
    pub fn new(root: impl AsRef<Path>) -> Result<Self, String> {
        let root = root.as_ref();
        if root.to_string_lossy().trim().is_empty() {
            return Err(null_or_white_space("root"));
        }
        Ok(Self {
            root: full_path(root),
        })
    }

    /// 规范化后的缓存根（C# 的私有 `_root` 字段面）。
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// C# 私有 `GetPath`：`Path.Combine(_root, key.Value[..2],
    /// $"{key.Value}.json")`；默认值键抛参数异常。
    fn get_path(&self, key: &ProbeCacheKey) -> Result<PathBuf, String> {
        if is_null_or_white_space(&key.value) {
            return Err("缓存键不能使用默认值。".to_string());
        }
        // C# 切片取前两个 UTF-16 码元；对合法的 64 位十六进制键与
        // `chars().take(2)` 等价，且对 `new` 之外手工构造的键不 panic。
        let prefix: String = key.value.chars().take(2).collect();
        Ok(self.root.join(prefix).join(format!("{}.json", key.value)))
    }
}

impl IProbeCache for FileProbeCache {
    fn read(&self, key: &ProbeCacheKey, sha256: &dyn Sha256Provider) -> Option<BehaviorDigest> {
        let path = match self.get_path(key) {
            Ok(path) => path,
            // C# 的 `GetPath` 在 try 之外，此抛错直接传播（模块头 NOTE）。
            Err(message) => panic!("{message}"),
        };
        if !path.exists() {
            return None;
        }
        let text = std::fs::read_to_string(&path).ok()?;
        let envelope = parse_envelope(&text)?;
        if envelope.0 == Self::SCHEMA
            && envelope.1 == key.value
            && BehaviorDigestBuilder::verify(&envelope.2, sha256)
        {
            Some(envelope.2)
        } else {
            None
        }
    }

    fn write(&self, key: &ProbeCacheKey, digest: &BehaviorDigest) -> Result<(), String> {
        let path = self.get_path(key)?;
        let directory = path
            .parent()
            .ok_or_else(|| "缓存路径没有父目录。".to_string())?
            .to_path_buf();
        std::fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
        let file_name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let temporary = directory.join(format!(
            ".{}.{}.{}.tmp",
            file_name,
            std::process::id(),
            unique
        ));
        let contents = format!("{}\n", serialize_envelope(key, digest));
        let result = (|| -> Result<(), String> {
            {
                let mut stream = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&temporary)
                    .map_err(|e| e.to_string())?;
                stream
                    .write_all(contents.as_bytes())
                    .map_err(|e| e.to_string())?;
                // C# `stream.Flush(flushToDisk: true)`。
                stream.sync_all().map_err(|e| e.to_string())?;
            }
            match std::fs::rename(&temporary, &path) {
                Ok(()) => Ok(()),
                Err(first) => {
                    // `File.Move(..., overwrite: true)`：Windows 下目标已存在
                    // 时先删后移（与 `benchmark_artifacts::write_atomic` 同策略）。
                    if path.exists() {
                        std::fs::remove_file(&path).map_err(|e| e.to_string())?;
                        std::fs::rename(&temporary, &path).map_err(|e| e.to_string())
                    } else {
                        Err(first.to_string())
                    }
                }
            }
        })();
        let _ = std::fs::remove_file(&temporary);
        result
    }
}

/// C# 私有 `CacheEnvelope` 记录的 JSON 解析面：任一字段缺失/类型不符
/// 均返回 `None`（对应 C# 的 `JsonException` → null 路径）。
fn parse_envelope(text: &str) -> Option<(String, String, BehaviorDigest)> {
    let document: Value = serde_json::from_str(text).ok()?;
    let schema = document.get("schema")?.as_str()?.to_string();
    let key = document.get("key")?.as_str()?.to_string();
    let digest = parse_digest(document.get("digest")?)?;
    Some((schema, key, digest))
}

fn parse_digest(value: &Value) -> Option<BehaviorDigest> {
    let case = ProbeCase::from_name(value.get("case")?.as_str()?)?;
    let entry_point = value.get("entryPoint")?.as_str()?.to_string();
    let entry_address = value.get("entryAddress")?.as_u64()?;
    let reads = parse_accesses(value.get("reads")?)?;
    let writes = parse_accesses(value.get("writes")?)?;
    let return_expression = value.get("returnExpression")?.as_str()?.to_string();
    let direct_calls = parse_calls(value.get("directCalls")?)?;
    let indirect_calls = parse_calls(value.get("indirectCalls")?)?;
    let path_hash = value.get("pathHash")?.as_str()?.to_string();
    let config_hash = value.get("configHash")?.as_str()?.to_string();
    let profile_hash = value.get("profileHash")?.as_str()?.to_string();
    let image_hash = value.get("imageHash")?.as_str()?.to_string();
    let stop_reason = StopReason::from_name(value.get("stopReason")?.as_str()?)?;
    let used_synthetic_zero_page = value.get("usedSyntheticZeroPage")?.as_bool()?;
    let hit_plt_return_stub = value.get("hitPltReturnStub")?.as_bool()?;
    let budget_exceeded = value.get("budgetExceeded")?.as_bool()?;
    let stability_fingerprint = value.get("stabilityFingerprint")?.as_str()?.to_string();
    let digest_hash = value.get("digestHash")?.as_str()?.to_string();
    Some(BehaviorDigest::new(
        case,
        entry_point,
        entry_address,
        reads,
        writes,
        return_expression,
        direct_calls,
        indirect_calls,
        path_hash,
        config_hash,
        profile_hash,
        image_hash,
        stop_reason,
        used_synthetic_zero_page,
        hit_plt_return_stub,
        budget_exceeded,
        stability_fingerprint,
        digest_hash,
    ))
}

fn parse_accesses(value: &Value) -> Option<Vec<super::behavior_digest::NormalizedMemoryAccess>> {
    let items = value.as_array()?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(super::behavior_digest::NormalizedMemoryAccess::new(
            item.get("instruction")?.as_str()?,
            item.get("location")?.as_str()?,
            i32::try_from(item.get("size")?.as_i64()?).ok()?,
            item.get("valueExpression")?.as_str()?,
            MemoryAccessKind::from_name(item.get("kind")?.as_str()?)?,
        ));
    }
    Some(out)
}

fn parse_calls(value: &Value) -> Option<Vec<super::behavior_digest::NormalizedCall>> {
    let items = value.as_array()?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(super::behavior_digest::NormalizedCall::new(
            item.get("instruction")?.as_str()?,
            item.get("target")?.as_str()?,
            CallKind::from_name(item.get("kind")?.as_str()?)?,
            i32::try_from(item.get("depth")?.as_i64()?).ok()?,
        ));
    }
    Some(out)
}

/// C# `WriteAsync` 的信封序列化面（camelCase、缩进；见模块头 JSON 说明）。
fn serialize_envelope(key: &ProbeCacheKey, digest: &BehaviorDigest) -> String {
    let value = serde_json::json!({
        "schema": FileProbeCache::SCHEMA,
        "key": key.value,
        "digest": digest_json(digest),
    });
    serde_json::to_string_pretty(&value).unwrap_or_default()
}

fn digest_json(digest: &BehaviorDigest) -> Value {
    serde_json::json!({
        "case": digest.case.to_string(),
        "entryPoint": digest.entry_point,
        "entryAddress": digest.entry_address,
        "reads": digest.reads.iter().map(access_json).collect::<Vec<Value>>(),
        "writes": digest.writes.iter().map(access_json).collect::<Vec<Value>>(),
        "returnExpression": digest.return_expression,
        "directCalls": digest.direct_calls.iter().map(call_json).collect::<Vec<Value>>(),
        "indirectCalls": digest.indirect_calls.iter().map(call_json).collect::<Vec<Value>>(),
        "pathHash": digest.path_hash,
        "configHash": digest.config_hash,
        "profileHash": digest.profile_hash,
        "imageHash": digest.image_hash,
        "stopReason": digest.stop_reason.to_string(),
        "usedSyntheticZeroPage": digest.used_synthetic_zero_page,
        "hitPltReturnStub": digest.hit_plt_return_stub,
        "budgetExceeded": digest.budget_exceeded,
        "stabilityFingerprint": digest.stability_fingerprint,
        "digestHash": digest.digest_hash,
        "isPromotionEligible": digest.is_promotion_eligible(),
    })
}

fn access_json(access: &super::behavior_digest::NormalizedMemoryAccess) -> Value {
    serde_json::json!({
        "instruction": access.instruction,
        "location": access.location,
        "size": access.size,
        "valueExpression": access.value_expression,
        "kind": access.kind.to_string(),
    })
}

fn call_json(call: &super::behavior_digest::NormalizedCall) -> Value {
    serde_json::json!({
        "instruction": call.instruction,
        "target": call.target,
        "kind": call.kind.to_string(),
        "depth": call.depth,
    })
}

/// C# `Convert.ToHexStringLower(bytes)`。
fn to_hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// C# `string.Length`（UTF-16 码元数）。
fn utf16_len(value: &str) -> usize {
    value.encode_utf16().count()
}

/// .NET `ArgumentException.ThrowIfNullOrWhiteSpace` 的参数文案形态；
/// `ProbeCacheKey::new` 的长度/十六进制校验沿用 C# 自定义中文消息。
fn null_or_white_space(param: &str) -> String {
    format!(
        "The value cannot be an empty string or composed entirely of whitespace. (Parameter '{param}')"
    )
}

/// 词法 `Path.GetFullPath` 等价面（与 `benchmark_artifacts::full_path` 同策略）。
fn full_path(path: &Path) -> PathBuf {
    let joined: PathBuf = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut out = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}
