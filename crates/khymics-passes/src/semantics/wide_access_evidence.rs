//! Port of `Khymics.Decompiler/Semantics/WideAccessEvidence.cs`.
//!
//! 一次比字段宽的读（`ldr d` / `ldr q` 落在 4 / 8 字节字段上，clang 把相邻字段的读并成一次）。
//! 降级时字段已经按起点解出来了，读的宽度和起点记在证据里；后面那次同宽的写据此把相邻字段一起拷过去，
//! 不会只写第一个字段、把后面的丢掉。

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};

const RULE: &str = "lowering.wide-read";

pub struct WideAccessEvidence;

impl WideAccessEvidence {
    pub fn tag(evidence: &EvidenceSet, width: i32, offset: i64) -> EvidenceSet {
        evidence.union(&EvidenceSet::new([EvidenceRef::new(
            EvidenceSourceKind::Derived,
            EvidenceConfidence::Fact,
            RULE,
            format!("{width}@{offset}"),
        )]))
    }

    pub fn read(evidence: &EvidenceSet) -> Option<(i32, i64)> {
        for item in evidence.items() {
            if item.rule_id.as_ref() != RULE {
                continue;
            }
            let Some(at) = item.note.find('@') else {
                continue;
            };
            if at <= 0 {
                continue;
            }
            if let (Ok(width), Ok(offset)) = (
                item.note[..at].trim().parse::<i32>(),
                item.note[at + 1..].trim().parse::<i64>(),
            ) {
                return Some((width, offset));
            }
        }
        None
    }
}

/// 读比值类型字段窄：`ldr d11, [x0, #gravity]` 只读 Vector3 的 x、y（z 另读一次）。这次读的结果是那几条 lane，不是整颗值。
pub struct PartialReadEvidence;

const PARTIAL_RULE: &str = "lowering.partial-read";

impl PartialReadEvidence {
    pub fn tag(evidence: &EvidenceSet, width: i32) -> EvidenceSet {
        evidence.union(&EvidenceSet::new([EvidenceRef::new(
            EvidenceSourceKind::Derived,
            EvidenceConfidence::Fact,
            PARTIAL_RULE,
            width.to_string(),
        )]))
    }

    pub fn read(evidence: &EvidenceSet) -> Option<i32> {
        for item in evidence.items() {
            if item.rule_id.as_ref() == PARTIAL_RULE
                && let Ok(width) = item.note.trim().parse::<i32>()
            {
                return Some(width);
            }
        }
        None
    }
}
