//! Port of `Khymics.Decompiler/Profiles/TargetRegistrationAcceptance.cs`。
//!
//! 判定 registration 是否被**目标自身**唯一确定（而不是靠画像先验）：
//! 指针图、CodeGenModule 与 images 计数、fieldOffsets / typeDefinitionSizes
//! 与 typeDefinitions 对齐、types / methodSpecs 非空，全部成立才算通过。
//! [`TargetRegistrationAcceptance::promote`] 通过时用纯目标侧不变量重建证据。

use khymics_core::evidence::{
    EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind, ProvenFact,
};

use crate::metadata::fact_models::{CodeRegistration, MetadataRegistration};
use crate::metadata::global_metadata::GlobalMetadata;

/// C# `TargetRegistrationInvariant` 记录。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetRegistrationInvariant {
    pub id: String,
    pub passed: bool,
    pub detail: String,
}

impl TargetRegistrationInvariant {
    pub fn new(id: impl Into<String>, passed: bool, detail: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            passed,
            detail: detail.into(),
        }
    }
}

/// C# `TargetRegistrationAcceptanceResult` 记录。`Checked`/`Passed`/`Accepted`/
/// `Failures` 在 C# 是计算属性，此处为同名方法；`Empty` 为 [`Self::empty`]。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetRegistrationAcceptanceResult {
    pub invariants: Vec<TargetRegistrationInvariant>,
}

impl TargetRegistrationAcceptanceResult {
    /// C# `Empty`。
    pub fn empty() -> Self {
        Self {
            invariants: Vec::new(),
        }
    }

    pub fn new(invariants: Vec<TargetRegistrationInvariant>) -> Self {
        Self { invariants }
    }

    /// C# `Checked`。
    pub fn checked(&self) -> usize {
        self.invariants.len()
    }

    /// C# `Passed`。
    pub fn passed(&self) -> usize {
        self.invariants.iter().filter(|item| item.passed).count()
    }

    /// C# `Accepted`：全部不变量成立才算目标侧验收通过；任何一条不成立都不得升格。
    pub fn accepted(&self) -> bool {
        !self.invariants.is_empty() && self.invariants.iter().all(|item| item.passed)
    }

    /// C# `Failures`。
    pub fn failures(&self) -> Vec<String> {
        self.invariants
            .iter()
            .filter(|item| !item.passed)
            .map(|item| item.detail.clone())
            .collect()
    }
}

/// Mirrors `TargetRegistrationAcceptance`（C# 静态类）。
pub struct TargetRegistrationAcceptance;

impl TargetRegistrationAcceptance {
    pub fn evaluate(
        metadata: &GlobalMetadata,
        code: &CodeRegistration,
        registration: &MetadataRegistration,
        pointer_graph_valid: bool,
        type_definition_count: i32,
        image_count: i32,
    ) -> TargetRegistrationAcceptanceResult {
        let images = first_positive(table_count(metadata, "images"), image_count);
        let type_definitions = first_positive(
            table_count(metadata, "typeDefinitions"),
            type_definition_count,
        );
        let mut invariants: Vec<TargetRegistrationInvariant> = Vec::new();
        invariants.push(TargetRegistrationInvariant::new(
            "pointer-graph",
            pointer_graph_valid,
            "registration 指针图逐表落在已映射段内",
        ));
        invariants.push(modules_match_images(
            code.code_gen_modules.map(|table| table.count),
            images,
        ));
        invariants.push(match_invariant(
            "field-offsets-match-type-definitions",
            registration.field_offsets.map(|table| table.count),
            type_definitions,
            "fieldOffsets 表长等于 typeDefinitions 数量",
        ));
        invariants.push(match_invariant(
            "type-definition-sizes-match-type-definitions",
            registration.type_definition_sizes.map(|table| table.count),
            type_definitions,
            "typeDefinitionSizes 表长等于 typeDefinitions 数量",
        ));
        invariants.push(non_empty_invariant(
            "types-present",
            registration.types.map(|table| table.count),
            "types",
        ));
        let meta_method_specs = table_count(metadata, "methodSpecs").max(0)
            + table_count(metadata, "methodSpecsOnGenericType").max(0)
            + table_count(metadata, "genericMethodSpecsOnType").max(0);
        let method_spec_count = registration
            .method_specs
            .map(|table| table.count)
            .or_else(|| {
                if meta_method_specs > 0 {
                    Some(meta_method_specs as u64)
                } else {
                    None
                }
            });
        invariants.push(non_empty_invariant(
            "method-specs-present",
            method_spec_count,
            "methodSpecs",
        ));
        TargetRegistrationAcceptanceResult::new(invariants)
    }

    /// C# `Promote<T>`：通过验收就用纯目标侧证据重建事实；否则原样返回
    ///（先验痕迹与 Candidate 置信度保留）。C# 直接搬运 `fact.Value`，
    /// Rust 版克隆 `value`（`T: Clone`）。
    pub fn promote<T: Clone>(
        fact: &ProvenFact<T>,
        acceptance: &TargetRegistrationAcceptanceResult,
        prior_description: &str,
    ) -> ProvenFact<T> {
        if !acceptance.accepted() || fact.can_rewrite() {
            return fact.clone();
        }

        let mut items: Vec<EvidenceRef> = acceptance
            .invariants
            .iter()
            .map(|item| {
                EvidenceRef::new(
                    EvidenceSourceKind::Derived,
                    EvidenceConfidence::Fact,
                    format!("registration.target-invariant.{}", item.id),
                    item.detail.clone(),
                )
            })
            .collect();
        items.push(EvidenceRef::new(
            EvidenceSourceKind::Derived,
            EvidenceConfidence::Fact,
            "registration.target-invariant.unique",
            format!(
                "{}/{} 条目标不变量全部成立，registration 由目标唯一确定；先验（{}）只用于定位候选",
                acceptance.passed(),
                acceptance.checked(),
                prior_description
            ),
        ));
        ProvenFact::new(
            fact.value.clone(),
            EvidenceConfidence::Fact,
            EvidenceSet::new(items),
        )
    }
}

fn modules_match_images(actual: Option<u64>, images: i32) -> TargetRegistrationInvariant {
    if images <= 0 {
        return TargetRegistrationInvariant::new(
            "codegen-modules-present",
            actual.is_some_and(|value| value >= 5),
            format!(
                "CodeGenModule 表非空（两字段目录给不出 images 计数）：{}",
                actual
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "缺失".to_owned())
            ),
        );
    }

    let passed = actual.is_some_and(|value| value == images as u64 || value == (images + 1) as u64);
    TargetRegistrationInvariant::new(
        "codegen-modules-match-images",
        passed,
        match actual {
            None => {
                "CodeGenModule 数量等于 images 或 images+1（__Generated）：registration 缺少该表"
                    .to_owned()
            }
            Some(value) => format!(
                "CodeGenModule 数量等于 images 或 images+1（__Generated）：{value} vs {images}"
            ),
        },
    )
}

fn first_positive(left: i32, right: i32) -> i32 {
    if left > 0 { left } else { right }
}

fn match_invariant(
    id: &str,
    actual: Option<u64>,
    expected: i32,
    description: &str,
) -> TargetRegistrationInvariant {
    let passed = expected > 0 && actual == Some(expected as u64);
    TargetRegistrationInvariant::new(
        id,
        passed,
        match actual {
            None => format!("{description}：registration 缺少该表"),
            Some(value) => format!("{description}：{value} vs {expected}"),
        },
    )
}

fn non_empty_invariant(id: &str, actual: Option<u64>, table: &str) -> TargetRegistrationInvariant {
    TargetRegistrationInvariant::new(
        id,
        actual.is_some_and(|value| value > 0),
        format!(
            "{table} 表非空：{}",
            actual
                .map(|value| value.to_string())
                .unwrap_or_else(|| "缺失".to_owned())
        ),
    )
}

/// metadata 目录里的表元素个数。三字段目录（v39）直接给出计数，并用
/// `size % count == 0` 复核它确实是定宽表的计数。
fn table_count(metadata: &GlobalMetadata, name: &str) -> i32 {
    let Some(table) = metadata.try_get_table(name) else {
        return 0;
    };
    if table.size <= 0
        || table.extra_fields.is_empty()
        || table.extra_fields[0] <= 0
        || table.size % table.extra_fields[0] != 0
    {
        return 0;
    }
    table.extra_fields[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promote_rewrites_evidence_only_when_accepted() {
        let acceptance = TargetRegistrationAcceptanceResult::new(vec![
            TargetRegistrationInvariant::new("pointer-graph", true, "ok"),
            TargetRegistrationInvariant::new("types-present", true, "ok"),
        ]);
        assert!(acceptance.accepted());
        assert_eq!(acceptance.checked(), 2);
        assert_eq!(acceptance.passed(), 2);

        let prior = EvidenceSet::new([EvidenceRef::new(
            EvidenceSourceKind::SourceProfile,
            EvidenceConfidence::Candidate,
            "prior",
            "prior",
        )]);
        let fact = ProvenFact::new(42i32, EvidenceConfidence::Candidate, prior);
        let promoted = TargetRegistrationAcceptance::promote(&fact, &acceptance, "画像 2022.3.62");
        assert_eq!(promoted.value, 42);
        assert_eq!(promoted.confidence, EvidenceConfidence::Fact);
        assert_eq!(promoted.evidence.confidence(), EvidenceConfidence::Fact);
        assert!(
            promoted
                .evidence
                .items()
                .iter()
                .any(|item| &*item.rule_id == "registration.target-invariant.unique")
        );

        let rejected = TargetRegistrationAcceptance::promote(
            &fact,
            &TargetRegistrationAcceptanceResult::empty(),
            "画像",
        );
        assert_eq!(rejected.confidence, EvidenceConfidence::Candidate);
    }
}
