//! Port of `Khymics.Decompiler/Dynamic/RuntimeEvidence.cs` (66 lines):
//! wraps a promoted runtime fact (or a rejected candidate) as an
//! `EvidenceSet`, and mints a `HelperAddressBinding` from a fact.
//!
//! Finished-layer faces used as landed:
//! - `khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet,
//!   EvidenceSourceKind}` — `EvidenceRef` is built by struct literal over
//!   its pub fields (`address_start`/`address_end`/`metadata_token`/
//!   `image_hash`/`unity_profile`), and `EvidenceSet::new([...])` collects
//!   the single ref (no `Default` construction).
//! - `khymics_passes::semantics::runtime_operations::`{`HelperAddressBinding`,
//!   `HelperEffect`, `HelperIdentity`, `RuntimeOperation`} —
//!   `RuntimeOperation::try_parse_intrinsic(name) -> Option<RuntimeOperation>`
//!   is the landed face of C# `RuntimeOperationNames.TryParseIntrinsic`.
//!
//! The remaining face is the landed `crate::dynamic::fact_promoter`
//! (`RuntimeFact`/`RuntimeCandidate` with pub fields in C# record order;
//! `RuntimeCandidateReason` variants keep their C# PascalCase names, so
//! `{:?}` prints the C# enum name in the candidate note, as
//! `$"{candidate.Reason}"` does) and the landed
//! `crate::dynamic::behavior_digest::BehaviorDigest` pub fields
//! `entry_address`, `image_hash`, `profile_hash`.
//!
//! NOTE(port): C# `TryCreateHelperBinding(fact, effects, out binding)`
//! returns `Option<HelperAddressBinding>` here (`None` ↔ `false` with
//! `binding = default!`); the C# name computation (prepend `il2cpp.` when
//! the semantic id does not already start with it, ordinal) is unchanged.

use std::sync::Arc;

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_passes::semantics::runtime_operations::{
    HelperAddressBinding, HelperEffect, HelperIdentity, RuntimeOperation,
};

use crate::dynamic::fact_promoter::{RuntimeCandidate, RuntimeFact};

/// C# `public static class RuntimeEvidence`.
pub struct RuntimeEvidence;

impl RuntimeEvidence {
    /// C# `ForFact(RuntimeFact fact)`.
    pub fn for_fact(fact: &RuntimeFact) -> EvidenceSet {
        EvidenceSet::new([EvidenceRef {
            source_kind: EvidenceSourceKind::Dynamic,
            confidence: EvidenceConfidence::Fact,
            rule_id: Arc::from(fact.rule_id.as_str()),
            note: Arc::from(format!(
                "四类受控探针通过；semantic={}; digest={}",
                fact.semantic_id, fact.stability_fingerprint
            )),
            address_start: Some(fact.entry_address),
            address_end: Some(fact.entry_address),
            metadata_token: None,
            image_hash: Some(Arc::from(fact.image_hash.as_str())),
            unity_profile: Some(Arc::from(fact.profile_hash.as_str())),
        }])
    }

    /// C# `ForCandidate(RuntimeCandidate candidate)`: address/image/profile
    /// come from the first digest (`FirstOrDefault()`), `None` when absent.
    pub fn for_candidate(candidate: &RuntimeCandidate) -> EvidenceSet {
        let first = candidate.digests.first();
        EvidenceSet::new([EvidenceRef {
            source_kind: EvidenceSourceKind::Dynamic,
            confidence: EvidenceConfidence::Candidate,
            rule_id: Arc::from(candidate.rule_id.as_str()),
            note: Arc::from(format!("{:?}: {}", candidate.reason, candidate.note)),
            address_start: first.map(|digest| digest.entry_address),
            address_end: first.map(|digest| digest.entry_address),
            metadata_token: None,
            image_hash: first.map(|digest| Arc::from(digest.image_hash.as_str())),
            unity_profile: first.map(|digest| Arc::from(digest.profile_hash.as_str())),
        }])
    }

    /// C# `TryCreateHelperBinding(RuntimeFact fact, HelperEffect effects,
    /// out HelperAddressBinding binding)`.
    pub fn try_create_helper_binding(
        fact: &RuntimeFact,
        effects: HelperEffect,
    ) -> Option<HelperAddressBinding> {
        let name = if fact.semantic_id.starts_with("il2cpp.") {
            fact.semantic_id.clone()
        } else {
            format!("il2cpp.{}", fact.semantic_id)
        };
        let operation = RuntimeOperation::try_parse_intrinsic(&name)?;
        let evidence = Self::for_fact(fact);
        Some(HelperAddressBinding {
            address: fact.entry_address,
            identity: HelperIdentity {
                operation,
                name: Arc::from(fact.semantic_id.as_str()),
                effects,
                argument_count: None,
                return_type: None,
                managed_type: None,
                argument_map: Arc::from(Vec::<i32>::new()),
                message: None,
            },
            confidence: EvidenceConfidence::Fact,
            evidence,
        })
    }
}
