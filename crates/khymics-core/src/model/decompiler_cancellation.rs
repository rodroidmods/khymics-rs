//! Port of `Khymics.Decompiler/Model/DecompilerCancellation.cs`.
//!
//! The C# original propagates a `CancellationToken` through an
//! `AsyncLocal<T>` and restores the previous value with an `IDisposable`
//! scope. The Rust port makes the state explicit: a cheaply cloneable
//! [`CancellationToken`] backed by an atomic flag plus an optional reason, and
//! a [`CancellationScope`] guard that restores the previous token on drop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CancellationError {
    #[error("operation cancelled")]
    Cancelled,
    #[error("operation cancelled: {0}")]
    CancelledWithReason(Arc<str>),
}

#[derive(Debug, Default)]
struct CancellationTokenInner {
    cancelled: AtomicBool,
    reason: Mutex<Option<Arc<str>>>,
}

/// Cooperative cancellation handle. Clones share the same underlying state,
/// matching `System.Threading.CancellationToken`'s handle semantics.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken(Arc<CancellationTokenInner>);

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn cancel_with_reason(&self, reason: impl Into<Arc<str>>) {
        *self
            .0
            .reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(reason.into());
        self.0.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn is_cancellation_requested(&self) -> bool {
        self.0.cancelled.load(Ordering::SeqCst)
    }

    pub fn reason(&self) -> Option<Arc<str>> {
        self.0
            .reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn throw_if_cancellation_requested(&self) -> Result<(), CancellationError> {
        if self.is_cancellation_requested() {
            match self.reason() {
                Some(reason) => Err(CancellationError::CancelledWithReason(reason)),
                None => Err(CancellationError::Cancelled),
            }
        } else {
            Ok(())
        }
    }
}

/// Explicit holder for the cancellation token of the current analysis scope.
///
/// This replaces the `AsyncLocal<T>` ambient slot: callers own the object and
/// pass it (or a clone of its current token) explicitly.
#[derive(Debug, Default)]
pub struct DecompilerCancellation {
    current: RwLock<CancellationToken>,
}

impl DecompilerCancellation {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_token(token: CancellationToken) -> Self {
        Self {
            current: RwLock::new(token),
        }
    }

    pub fn current(&self) -> CancellationToken {
        self.current
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn throw_if_cancellation_requested(&self) -> Result<(), CancellationError> {
        self.current().throw_if_cancellation_requested()
    }

    pub fn enter(&self, token: CancellationToken) -> CancellationScope<'_> {
        let previous = {
            let mut current = self
                .current
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            std::mem::replace(&mut *current, token)
        };
        CancellationScope {
            owner: self,
            previous: Some(previous),
        }
    }
}

/// Restores the previous token when dropped.
#[must_use = "the previous cancellation token is restored when the scope is dropped"]
pub struct CancellationScope<'a> {
    owner: &'a DecompilerCancellation,
    previous: Option<CancellationToken>,
}

impl Drop for CancellationScope<'_> {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            *self
                .owner
                .current
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = previous;
        }
    }
}
