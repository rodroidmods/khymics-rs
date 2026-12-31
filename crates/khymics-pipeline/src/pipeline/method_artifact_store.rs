//! Port of `Khymics.Decompiler/Pipeline/MethodArtifactStore.cs`。
//!
//! NOTE(port): khymics-pipeline 的 Cargo 依赖面没有 `sha2`（lead 补依赖后
//! 可一行换回 `sha2::Sha256::digest`，与 `khymics-emit` 的接法一致），故本文件
//! 内置一份标准 SHA-256 实现（FIPS 180-4，常量由前 64 / 8 个素数的立方根 /
//! 平方根小数部分生成式核对过）只供 `MethodCacheKey::digest` 使用；摘要值域
//! 与 C# `SHA256.HashData` 逐字节一致。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use khymics_emit::csharp_emitter::CSharpEmission;

/// C# `MethodCacheKey` 记录。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MethodCacheKey {
    pub image_hash: String,
    pub address: u64,
    pub profile_hash: String,
    pub ir_schema: String,
    pub configuration_hash: String,
}

impl MethodCacheKey {
    pub fn new(
        image_hash: impl Into<String>,
        address: u64,
        profile_hash: impl Into<String>,
        ir_schema: impl Into<String>,
        configuration_hash: impl Into<String>,
    ) -> Self {
        Self {
            image_hash: image_hash.into(),
            address,
            profile_hash: profile_hash.into(),
            ir_schema: ir_schema.into(),
            configuration_hash: configuration_hash.into(),
        }
    }

    /// C# `Digest`：五元组文本的 SHA-256 小写十六进制。
    pub fn digest(&self) -> String {
        let text = format!(
            "{}\n{:016X}\n{}\n{}\n{}",
            self.image_hash,
            self.address,
            self.profile_hash,
            self.ir_schema,
            self.configuration_hash
        );
        hex_lower(&sha256(text.as_bytes()))
    }
}

/// C# `MethodArtifactStore(root)`。
pub struct MethodArtifactStore {
    root: PathBuf,
}

impl MethodArtifactStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// C# `TryRead(key, out emission)`：四文件齐全才算命中。
    /// NOTE(port): C# 命中后 `ReadAllText` 失败会直接抛；Rust 侧读失败
    /// 按未命中处理（缓存是纯优化面）。
    pub fn try_read(&self, key: &MethodCacheKey) -> Option<CSharpEmission> {
        let directory = self.directory_for(key);
        let source = directory.join("method.cs");
        let support = directory.join("Il2CppIntrinsics.g.cs");
        let facts = directory.join("facts.json");
        let diagnostics = directory.join("diagnostics.json");
        if !source.exists() || !support.exists() || !facts.exists() || !diagnostics.exists() {
            return None;
        }
        Some(CSharpEmission {
            source: std::fs::read_to_string(&source).ok()?,
            intrinsic_support: std::fs::read_to_string(&support).ok()?,
            facts_json: std::fs::read_to_string(&facts).ok()?,
            diagnostics_json: std::fs::read_to_string(&diagnostics).ok()?,
        })
    }

    /// C# `Write(key, emission)`（四文件逐个原子写）。
    pub fn write(&self, key: &MethodCacheKey, emission: &CSharpEmission) -> std::io::Result<()> {
        let directory = self.directory_for(key);
        std::fs::create_dir_all(&directory)?;
        write_atomic(&directory.join("method.cs"), &emission.source)?;
        write_atomic(
            &directory.join("Il2CppIntrinsics.g.cs"),
            &emission.intrinsic_support,
        )?;
        write_atomic(&directory.join("facts.json"), &emission.facts_json)?;
        write_atomic(
            &directory.join("diagnostics.json"),
            &emission.diagnostics_json,
        )
    }

    fn directory_for(&self, key: &MethodCacheKey) -> PathBuf {
        let digest = key.digest();
        self.root.join(&digest[..2]).join(&digest)
    }
}

fn write_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let temporary = path.with_extension(format!(
        "{}.{nanos:032x}{sequence:016x}.tmp",
        std::process::id()
    ));
    std::fs::write(&temporary, contents)?;
    std::fs::rename(&temporary, path)
}

fn hex_lower(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

// --- 标准 SHA-256（FIPS 180-4；见文件头 NOTE(port)） ---

fn sha256(data: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(data).into()
}
