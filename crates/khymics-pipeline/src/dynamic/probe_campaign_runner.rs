//! Port of `Khymics.Decompiler/Dynamic/ProbeCampaignRunner.cs` (42 lines).
//!
//! Sibling faces are the landed Dynamic ports, called at their landed
//! signatures: `CachedProbeRunner`/`CachedProbeResult` from
//! `cached_probe_runner`, `ProbeRequest.case` from `probe_models`, and
//! `crate::dynamic::fact_promoter::{FactPromoter, FactPromotionResult,
//! LayoutAcceptance, SourceRuleMatch}` — `FactPromoter::new()` (C#
//! `promoter ?? new FactPromoter()`) and
//! `promote(&self, source_rule: Option<&SourceRuleMatch>,
//! layout: Option<&LayoutAcceptance>, observations: &[BehaviorDigest],
//! sha256: &dyn Sha256Provider) -> FactPromotionResult` (C# takes
//! `IEnumerable<BehaviorDigest>`; digests are collected into a slice at
//! the call site below, and the trailing `sha256` is the shared seam).
//!
//! NOTE(port) — sync conversion: C# `ValueTask<ProbeCampaignResult>
//! RunAsync` becomes `run(...) -> Result<ProbeCampaignResult, String>`
//! with an extra trailing `sha256: &dyn Sha256Provider` parameter (shared
//! SHA-256 seam; forwarded to the cached runner). The per-iteration
//! `cancellationToken.ThrowIfCancellationRequested()` checkpoint runs
//! through the landed `khymics_core::model::CancellationToken` and
//! surfaces as `Err(String)`. C# null throws
//! (`probes ?? throw`, `ThrowIfNull(requests/config)`) have no Rust
//! analogue for owned/`&` parameters and are dropped. Ordering by
//! `request.Case` uses the C# enum declaration order (Z/L/B/H) via a local
//! rank function; the landed `ProbeCase` derives no `Ord`.

use khymics_core::model::CancellationToken;

use crate::dynamic::behavior_digest::BehaviorDigest;
use crate::dynamic::cached_probe_runner::{CachedProbeResult, CachedProbeRunner};
use crate::dynamic::fact_promoter::{
    FactPromoter, FactPromotionResult, LayoutAcceptance, SourceRuleMatch,
};
use crate::dynamic::probe_models::{ProbeCase, ProbeConfig, ProbeRequest};
use crate::verification::cutover_gate::Sha256Provider;

/// C# `public sealed record ProbeCampaignResult(
/// ImmutableArray<CachedProbeResult> Probes, FactPromotionResult Promotion)`.
#[derive(Clone, Debug)]
pub struct ProbeCampaignResult {
    pub probes: Vec<CachedProbeResult>,
    pub promotion: FactPromotionResult,
}

impl ProbeCampaignResult {
    pub fn new(probes: Vec<CachedProbeResult>, promotion: FactPromotionResult) -> Self {
        Self { probes, promotion }
    }
}

/// C# `public sealed class ProbeCampaignRunner(CachedProbeRunner probes,
/// FactPromoter? promoter = null)`.
pub struct ProbeCampaignRunner {
    probes: CachedProbeRunner,
    promoter: FactPromoter,
}

impl ProbeCampaignRunner {
    /// C# `promoter ?? new FactPromoter()` default form.
    pub fn new(probes: CachedProbeRunner) -> Self {
        Self {
            probes,
            promoter: FactPromoter::new(),
        }
    }

    /// C# constructor with an explicit `promoter`.
    pub fn with_promoter(probes: CachedProbeRunner, promoter: FactPromoter) -> Self {
        Self { probes, promoter }
    }

    /// C# `RunAsync(IEnumerable<ProbeRequest> requests, ProbeConfig config,
    /// SourceRuleMatch? sourceRule, LayoutAcceptance? layout,
    /// CancellationToken cancellationToken = default)`: requests run in
    /// `Case` order, then every digest is handed to the promoter.
    pub fn run(
        &self,
        requests: &[ProbeRequest],
        config: &ProbeConfig,
        source_rule: Option<&SourceRuleMatch>,
        layout: Option<&LayoutAcceptance>,
        cancellation_token: &CancellationToken,
        sha256: &dyn Sha256Provider,
    ) -> Result<ProbeCampaignResult, String> {
        let mut ordered: Vec<&ProbeRequest> = requests.iter().collect();
        ordered.sort_by_key(|request| probe_case_order(request.case));
        let mut results: Vec<CachedProbeResult> = Vec::with_capacity(ordered.len());
        for request in ordered {
            cancellation_token
                .throw_if_cancellation_requested()
                .map_err(|error| error.to_string())?;
            results.push(
                self.probes
                    .run(request, config, cancellation_token, sha256)?,
            );
        }

        let digests: Vec<BehaviorDigest> =
            results.iter().map(|result| result.digest.clone()).collect();
        let promotion = self.promoter.promote(source_rule, layout, &digests, sha256);
        Ok(ProbeCampaignResult::new(results, promotion))
    }
}

/// C# `OrderBy(request => request.Case)`: enum declaration order Z/L/B/H.
fn probe_case_order(case: ProbeCase) -> u8 {
    match case {
        ProbeCase::Z => 0,
        ProbeCase::L => 1,
        ProbeCase::B => 2,
        ProbeCase::H => 3,
    }
}
