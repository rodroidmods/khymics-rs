//! Port of `Khymics.Decompiler/Evidence/Evidence.cs`.

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EvidenceSourceKind {
    Instruction,
    Metadata,
    Registration,
    SourceProfile,
    Dynamic,
    Derived,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EvidenceConfidence {
    Unknown,
    Candidate,
    Fact,
}

/// One piece of evidence backing a fact.
///
/// C# is a `sealed record`; equality and hashing are the generated value
/// semantics over every positional member.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EvidenceRef {
    pub source_kind: EvidenceSourceKind,
    pub confidence: EvidenceConfidence,
    pub rule_id: Arc<str>,
    pub note: Arc<str>,
    pub address_start: Option<u64>,
    pub address_end: Option<u64>,
    pub metadata_token: Option<u32>,
    pub image_hash: Option<Arc<str>>,
    pub unity_profile: Option<Arc<str>>,
}

impl EvidenceRef {
    pub fn new(
        source_kind: EvidenceSourceKind,
        confidence: EvidenceConfidence,
        rule_id: impl Into<Arc<str>>,
        note: impl Into<Arc<str>>,
    ) -> Self {
        Self {
            source_kind,
            confidence,
            rule_id: rule_id.into(),
            note: note.into(),
            address_start: None,
            address_end: None,
            metadata_token: None,
            image_hash: None,
            unity_profile: None,
        }
    }

    pub fn instruction(
        address: u64,
        size: i32,
        rule_id: impl Into<Arc<str>>,
        note: impl Into<Arc<str>>,
    ) -> Self {
        // C# uses `checked(address + (ulong)size)`; an overflow here is a
        // caller-contract violation, so mirror the throw with a panic.
        let size = u64::try_from(size).expect("instruction size must be non-negative");
        let end = address
            .checked_add(size)
            .expect("instruction address range overflow");
        Self {
            source_kind: EvidenceSourceKind::Instruction,
            confidence: EvidenceConfidence::Fact,
            rule_id: rule_id.into(),
            note: note.into(),
            address_start: Some(address),
            address_end: Some(end),
            metadata_token: None,
            image_hash: None,
            unity_profile: None,
        }
    }
}

pub(crate) static C_EV_EMPTY: crate::prof::Counter = crate::prof::Counter::new("ev.empty");
pub(crate) static C_EV_NEW: crate::prof::Counter = crate::prof::Counter::new("ev.new");
pub(crate) static C_EV_UNION: crate::prof::Counter = crate::prof::Counter::new("ev.union");
pub(crate) static C_EV_ADD: crate::prof::Counter = crate::prof::Counter::new("ev.add");

/// Deduplicated, totally ordered set of evidence.
#[derive(Clone, Debug)]
pub struct EvidenceSet {
    items: Arc<[EvidenceRef]>,
    confidence: EvidenceConfidence,
}

fn empty_items() -> Arc<[EvidenceRef]> {
    static EMPTY: std::sync::OnceLock<Arc<[EvidenceRef]>> = std::sync::OnceLock::new();
    EMPTY
        .get_or_init(|| Arc::from(Vec::<EvidenceRef>::new()))
        .clone()
}

impl EvidenceSet {
    pub fn new(items: impl IntoIterator<Item = EvidenceRef>) -> Self {
        C_EV_NEW.time(|| Self::new_inner(items))
    }

    fn new_inner(items: impl IntoIterator<Item = EvidenceRef>) -> Self {
        let mut items: Vec<EvidenceRef> = items.into_iter().collect();
        // `Distinct()` then `OrderBy(...).ThenBy(...)`: sorting first and
        // dropping adjacent duplicates yields the same final sequence.
        if items.len() > 1 {
            items.sort_unstable_by(Self::compare);
            items.dedup();
        }
        Self::from_sorted(items)
    }

    fn from_sorted(items: Vec<EvidenceRef>) -> Self {
        let confidence = if items.is_empty() {
            EvidenceConfidence::Unknown
        } else {
            let mut confidence = EvidenceConfidence::Fact;
            for item in &items {
                if item.confidence < confidence {
                    confidence = item.confidence;
                }
            }
            confidence
        };

        Self {
            items: if items.is_empty() {
                empty_items()
            } else {
                Arc::from(items)
            },
            confidence,
        }
    }

    pub fn empty() -> Self {
        C_EV_EMPTY.count();
        Self {
            items: empty_items(),
            confidence: EvidenceConfidence::Unknown,
        }
    }

    pub fn items(&self) -> &[EvidenceRef] {
        &self.items
    }

    /// 指针相等的浅比较：同一份证据（未改写时共享同一个 Arc）。
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.confidence == other.confidence && Arc::ptr_eq(&self.items, &other.items)
    }

    pub fn confidence(&self) -> EvidenceConfidence {
        self.confidence
    }

    pub fn add(&self, item: EvidenceRef) -> Self {
        C_EV_ADD.count();
        Self::new(self.items.iter().cloned().chain(std::iter::once(item)))
    }

    pub fn union(&self, other: &EvidenceSet) -> Self {
        C_EV_UNION.count();
        if other.items.is_empty() {
            return self.clone();
        }
        if self.items.is_empty() {
            return other.clone();
        }
        let mut merged: Vec<EvidenceRef> =
            Vec::with_capacity(self.items.len() + other.items.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.items.len() && j < other.items.len() {
            match Self::compare(&self.items[i], &other.items[j]) {
                Ordering::Less => {
                    merged.push(self.items[i].clone());
                    i += 1;
                }
                Ordering::Greater => {
                    merged.push(other.items[j].clone());
                    j += 1;
                }
                Ordering::Equal => {
                    merged.push(self.items[i].clone());
                    i += 1;
                    j += 1;
                }
            }
        }
        merged.extend(self.items[i..].iter().cloned());
        merged.extend(other.items[j..].iter().cloned());
        Self::from_sorted(merged)
    }

    fn compare(a: &EvidenceRef, b: &EvidenceRef) -> Ordering {
        a.address_start
            .unwrap_or(u64::MAX)
            .cmp(&b.address_start.unwrap_or(u64::MAX))
            .then_with(|| cmp_ordinal(&a.rule_id, &b.rule_id))
            .then_with(|| a.source_kind.cmp(&b.source_kind))
            .then_with(|| a.confidence.cmp(&b.confidence))
            .then_with(|| {
                a.address_end
                    .unwrap_or(u64::MAX)
                    .cmp(&b.address_end.unwrap_or(u64::MAX))
            })
            .then_with(|| {
                a.metadata_token
                    .unwrap_or(u32::MAX)
                    .cmp(&b.metadata_token.unwrap_or(u32::MAX))
            })
            .then_with(|| cmp_ordinal_option(a.image_hash.as_deref(), b.image_hash.as_deref()))
            .then_with(|| {
                cmp_ordinal_option(a.unity_profile.as_deref(), b.unity_profile.as_deref())
            })
            .then_with(|| cmp_ordinal(&a.note, &b.note))
    }
}

/// C# `StringComparer.Ordinal`: lexicographic over UTF-16 code units.
/// Rust `str` ordering is UTF-8 byte order, which disagrees for characters
/// outside the BMP (surrogate pairs sort below U+E000..U+FFFF under ordinal).
fn cmp_ordinal(a: &str, b: &str) -> Ordering {
    if a.is_ascii() && b.is_ascii() {
        return a.as_bytes().cmp(b.as_bytes());
    }
    a.encode_utf16().cmp(b.encode_utf16())
}

fn cmp_ordinal_option(a: Option<&str>, b: Option<&str>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(a), Some(b)) => cmp_ordinal(a, b),
    }
}

impl Default for EvidenceSet {
    fn default() -> Self {
        Self::empty()
    }
}

impl PartialEq for EvidenceSet {
    fn eq(&self, other: &Self) -> bool {
        self.confidence == other.confidence
            && (Arc::ptr_eq(&self.items, &other.items) || self.items == other.items)
    }
}

impl Eq for EvidenceSet {}

impl Hash for EvidenceSet {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.confidence.hash(state);
        self.items.len().hash(state);
        for item in self.items.iter() {
            item.hash(state);
        }
    }
}

/// A value together with the evidence that establishes it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProvenFact<T> {
    pub value: T,
    pub confidence: EvidenceConfidence,
    pub evidence: EvidenceSet,
}

impl<T> ProvenFact<T> {
    pub fn new(value: T, confidence: EvidenceConfidence, evidence: EvidenceSet) -> Self {
        Self {
            value,
            confidence,
            evidence,
        }
    }

    pub fn can_rewrite(&self) -> bool {
        self.confidence == EvidenceConfidence::Fact
            && self.evidence.confidence() == EvidenceConfidence::Fact
    }
}
