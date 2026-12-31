//! Port of `Khymics.Decompiler/Metadata/MetadataFactProviders.cs`.

use khymics_core::evidence::{
    EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind, ProvenFact,
};

use super::global_metadata::GlobalMetadata;

/// `MetadataFactProviders`.
pub struct MetadataFactProviders;

impl MetadataFactProviders {
    /// `MetadataFactProviders.StringLiteral`.
    pub fn string_literal(metadata: &GlobalMetadata, index: u32) -> Option<ProvenFact<String>> {
        if index > i32::MAX as u32 {
            return None;
        }
        let literal = metadata.string_literal_at(index as i32)?;

        let evidence = EvidenceSet::new([EvidenceRef::new(
            EvidenceSourceKind::Metadata,
            EvidenceConfidence::Fact,
            "metadata.string-literal",
            format!("stringLiteral[{index}] 通过表布局和 UTF-8 校验"),
        )]);
        Some(ProvenFact::new(literal, EvidenceConfidence::Fact, evidence))
    }
}
