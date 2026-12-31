//! Port of `Khymics.Decompiler/Model/Diagnostics.cs`.

use std::sync::{Arc, Mutex};

use crate::evidence::EvidenceSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiagnosticSeverity {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DecompilerDiagnostic {
    pub code: Arc<str>,
    pub severity: DiagnosticSeverity,
    pub message: Arc<str>,
    pub address: Option<u64>,
    pub evidence: Option<EvidenceSet>,
}

impl DecompilerDiagnostic {
    pub fn new(
        code: impl Into<Arc<str>>,
        severity: DiagnosticSeverity,
        message: impl Into<Arc<str>>,
    ) -> Self {
        Self {
            code: code.into(),
            severity,
            message: message.into(),
            address: None,
            evidence: None,
        }
    }

    pub fn with_address(mut self, address: u64) -> Self {
        self.address = Some(address);
        self
    }

    pub fn with_evidence(mut self, evidence: EvidenceSet) -> Self {
        self.evidence = Some(evidence);
        self
    }
}

/// Thread-safe diagnostic collection preserving insertion order.
#[derive(Debug, Default)]
pub struct DiagnosticBag {
    items: Mutex<Arc<Vec<DecompilerDiagnostic>>>,
}

impl Clone for DiagnosticBag {
    fn clone(&self) -> Self {
        Self {
            items: Mutex::new(self.lock().clone()),
        }
    }
}

impl DiagnosticBag {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Arc<Vec<DecompilerDiagnostic>>> {
        self.items
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn items(&self) -> Vec<DecompilerDiagnostic> {
        (**self.lock()).clone()
    }

    pub fn has_errors(&self) -> bool {
        self.lock()
            .iter()
            .any(|item| item.severity == DiagnosticSeverity::Error)
    }

    pub fn add(&self, item: DecompilerDiagnostic) {
        let mut items = self.lock();
        Arc::make_mut(&mut items).push(item);
    }

    /// 一次锁住两边把 `other` 的全部诊断追加进来（逐条 `add` 每条都要锁一次）。
    pub fn extend_from(&self, other: &Self) {
        let source = other.lock().clone();
        if source.is_empty() {
            return;
        }
        let mut items = self.lock();
        Arc::make_mut(&mut items).extend(source.iter().cloned());
    }

    pub fn count(&self) -> usize {
        self.lock().len()
    }

    /// Drops diagnostics added after `count`, undoing a failed attempt.
    pub fn roll_back_to(&self, count: usize) {
        let mut items = self.lock();
        if count < items.len() {
            Arc::make_mut(&mut items).truncate(count);
        }
    }

    pub fn info(
        &self,
        code: impl Into<Arc<str>>,
        message: impl Into<Arc<str>>,
        address: Option<u64>,
    ) {
        let mut diagnostic = DecompilerDiagnostic::new(code, DiagnosticSeverity::Info, message);
        diagnostic.address = address;
        self.add(diagnostic);
    }

    pub fn warn(
        &self,
        code: impl Into<Arc<str>>,
        message: impl Into<Arc<str>>,
        address: Option<u64>,
    ) {
        let mut diagnostic = DecompilerDiagnostic::new(code, DiagnosticSeverity::Warning, message);
        diagnostic.address = address;
        self.add(diagnostic);
    }

    pub fn error(
        &self,
        code: impl Into<Arc<str>>,
        message: impl Into<Arc<str>>,
        address: Option<u64>,
    ) {
        let mut diagnostic = DecompilerDiagnostic::new(code, DiagnosticSeverity::Error, message);
        diagnostic.address = address;
        self.add(diagnostic);
    }
}
