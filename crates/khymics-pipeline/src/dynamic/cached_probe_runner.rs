//! Port of `Khymics.Decompiler/Dynamic/CachedProbeRunner.cs` (42 lines).
//!
//! Sibling faces are the landed Dynamic ports, called at their landed
//! signatures:
//! - `crate::dynamic::probe_models::IProbeExecutor::execute(&self,
//!   request: &ProbeRequest, config: &ProbeConfig,
//!   cancellation_token: &CancellationToken) -> RawTrace` (infallible;
//!   `CancellationToken` is `khymics_core::model::CancellationToken`).
//! - `crate::dynamic::probe_cache::{IProbeCache, ProbeCacheKey}`:
//!   `ProbeCacheKey::create(request, config, executor_id, ir_schema,
//!   sha256) -> Result<Self, String>` and trait
//!   `read(&self, key: &ProbeCacheKey, sha256: &dyn Sha256Provider) ->
//!   Option<BehaviorDigest>` /
//!   `write(&self, key: &ProbeCacheKey, digest: &BehaviorDigest) ->
//!   Result<(), String>` (the cache trait models no cancellation token).
//! - `crate::dynamic::behavior_digest::BehaviorDigestBuilder::build(
//!   request, config, trace, sha256) -> Result<BehaviorDigest, String>`.
//!
//! NOTE(port): C# `ValueTask<CachedProbeResult> RunAsync` becomes sync
//! `run(...) -> Result<CachedProbeResult, String>` with an extra trailing
//! `sha256: &dyn Sha256Provider` parameter (the SHA-256 seam shared with
//! the sibling ports, cf. `verification::benchmark_artifacts`). C#
//! performs no cancellation check of its own; neither does this port.

use std::sync::Arc;

use khymics_core::model::CancellationToken;

use crate::dynamic::behavior_digest::{BehaviorDigest, BehaviorDigestBuilder};
use crate::dynamic::probe_cache::{IProbeCache, ProbeCacheKey};
use crate::dynamic::probe_models::{IProbeExecutor, ProbeConfig, ProbeRequest};
use crate::verification::cutover_gate::Sha256Provider;

/// C# `public sealed record CachedProbeResult(ProbeCacheKey Key,
/// BehaviorDigest Digest, bool FromCache)`.
#[derive(Clone, Debug)]
pub struct CachedProbeResult {
    pub key: ProbeCacheKey,
    pub digest: BehaviorDigest,
    pub from_cache: bool,
}

impl CachedProbeResult {
    pub fn new(key: ProbeCacheKey, digest: BehaviorDigest, from_cache: bool) -> Self {
        Self {
            key,
            digest,
            from_cache,
        }
    }
}

/// C# `public sealed class CachedProbeRunner(IProbeExecutor executor,
/// IProbeCache cache, string irSchema = "machine-ir/1")`.
pub struct CachedProbeRunner {
    executor: Arc<dyn IProbeExecutor>,
    cache: Arc<dyn IProbeCache>,
    ir_schema: String,
}

impl CachedProbeRunner {
    /// C# `irSchema = "machine-ir/1"` default form.
    pub fn new(executor: Arc<dyn IProbeExecutor>, cache: Arc<dyn IProbeCache>) -> Self {
        Self::with_ir_schema(executor, cache, "machine-ir/1")
    }

    /// C# three-argument primary-constructor form.
    pub fn with_ir_schema(
        executor: Arc<dyn IProbeExecutor>,
        cache: Arc<dyn IProbeCache>,
        ir_schema: impl Into<String>,
    ) -> Self {
        Self {
            executor,
            cache,
            ir_schema: ir_schema.into(),
        }
    }

    /// C# `RunAsync(ProbeRequest request, ProbeConfig config,
    /// CancellationToken cancellationToken = default)`: cache hit returns
    /// immediately; on a miss the trace is executed, digested, and written
    /// back only when `trace.StopReason.IsSuccessful()`.
    pub fn run(
        &self,
        request: &ProbeRequest,
        config: &ProbeConfig,
        cancellation_token: &CancellationToken,
        sha256: &dyn Sha256Provider,
    ) -> Result<CachedProbeResult, String> {
        let key = ProbeCacheKey::create(
            request,
            config,
            self.executor.name(),
            &self.ir_schema,
            sha256,
        )?;
        if let Some(cached) = self.cache.read(&key, sha256) {
            return Ok(CachedProbeResult::new(key, cached, true));
        }

        let trace = self.executor.execute(request, config, cancellation_token);
        let digest = BehaviorDigestBuilder::build(request, config, &trace, sha256)?;
        if trace.stop_reason.is_successful() {
            self.cache.write(&key, &digest)?;
        }
        Ok(CachedProbeResult::new(key, digest, false))
    }
}
