//! Port of `Khymics.Decompiler/Ir/PhiWeb.cs`.

use std::cell::RefCell;
use std::collections::HashSet;

use super::machine_ir::MachineOpcode;
use super::ssa_ir::{SsaOperation, SsaValueId};

/// One step taken per value while asking something along a value web.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PhiWebStepKind {
    /// This value cannot be recognized: the whole web fails.
    Unknown,
    /// This value is `PhiWebStep::value`.
    Known,
    /// This value equals `PhiWebStep::same` (a copy, or a call returning its
    /// argument unchanged); follow that one.
    Same,
}

#[derive(Clone, Debug)]
pub struct PhiWebStep<T> {
    pub kind: PhiWebStepKind,
    pub value: Option<T>,
    pub same: SsaValueId,
}

impl<T> PhiWebStep<T> {
    pub fn unknown() -> Self {
        Self {
            kind: PhiWebStepKind::Unknown,
            value: None,
            same: SsaValueId(0),
        }
    }

    pub fn known(value: T) -> Self {
        Self {
            kind: PhiWebStepKind::Known,
            value: Some(value),
            same: SsaValueId(0),
        }
    }

    pub fn same_as(other: SsaValueId) -> Self {
        Self {
            kind: PhiWebStepKind::Same,
            value: None,
            same: other,
        }
    }
}

/// A value's equality web: from a value, follow φ inputs and `Same` steps
/// (copies, calls returning their argument unchanged) to every reachable value.
/// Every value in the web equals the most recent definition of some source (a
/// value that is neither a φ nor equal to another value). So "is this value
/// some X" is decided over the web: if every source is the same X, every value
/// in the web is.
pub struct PhiWeb;

impl PhiWeb {
    /// At most this many values in a web: a pathological-input guard.
    pub const MAXIMUM_VALUES: usize = 512;

    /// The web's values: every source is recognized by `step` and all agree by
    /// `agree`; `combine` merges two agreeing values (e.g. evidence), defaulting
    /// to the first. A web with only cycles and no sources fails.
    pub fn try_agree<T, P, S, A, C>(
        value: SsaValueId,
        producer: P,
        step: S,
        agree: A,
        combine: Option<C>,
    ) -> Option<T>
    where
        P: Fn(SsaValueId) -> Option<SsaOperation>,
        S: Fn(SsaValueId, Option<&SsaOperation>) -> PhiWebStep<T>,
        A: Fn(&T, &T) -> bool,
        C: Fn(&T, &T) -> T,
    {
        let mut result: Option<T> = None;
        let mut seen: Option<HashSet<SsaValueId>> = None;
        let mut pending: Option<Vec<SsaValueId>> = None;
        let mut current = value;
        loop {
            let definition = producer(current);
            let is_phi = definition
                .as_ref()
                .map(|operation| operation.opcode == MachineOpcode::Phi)
                .unwrap_or(false);
            if is_phi {
                let phi = definition.as_ref().expect("phi definition present");
                let inputs = Self::inputs(phi);
                if inputs.is_empty() {
                    return None;
                }

                seen.get_or_insert_with(|| {
                    let mut set = HashSet::new();
                    set.insert(current);
                    set
                });
                let pending = pending.get_or_insert_with(Vec::new);
                for input in inputs {
                    pending.push(input);
                }
            } else {
                let next = step(current, definition.as_ref());
                match next.kind {
                    PhiWebStepKind::Known => {
                        let value = next.value.expect("Known step has a value");
                        if let Some(existing) = result.as_ref() {
                            if !agree(existing, &value) {
                                return None;
                            }
                        }

                        result = Some(match (result.take(), combine.as_ref()) {
                            (Some(existing), Some(combine)) => combine(&existing, &value),
                            (Some(existing), None) => existing,
                            (None, _) => value,
                        });
                    }
                    PhiWebStepKind::Same => {
                        seen.get_or_insert_with(|| {
                            let mut set = HashSet::new();
                            set.insert(current);
                            set
                        });
                        pending.get_or_insert_with(Vec::new).push(next.same);
                    }
                    PhiWebStepKind::Unknown => return None,
                }
            }

            let next_value = match (&mut seen, &mut pending) {
                (Some(seen), Some(pending)) => {
                    let mut found = None;
                    while let Some(candidate) = pending.pop() {
                        if seen.insert(candidate) {
                            found = Some(candidate);
                            break;
                        }
                    }
                    found
                }
                _ => None,
            };

            let Some(next_value) = next_value else {
                return result;
            };
            current = next_value;

            if seen.as_ref().map(|set| set.len()).unwrap_or(0) > Self::MAXIMUM_VALUES {
                return None;
            }
        }
    }

    /// Every source in the web satisfies `holds` (`Same` steps are supplied by
    /// `same`).
    pub fn all<P, H, S>(value: SsaValueId, producer: P, holds: H, same: Option<S>) -> bool
    where
        P: Fn(SsaValueId) -> Option<SsaOperation>,
        H: Fn(SsaValueId, Option<&SsaOperation>) -> bool,
        S: Fn(SsaValueId, Option<&SsaOperation>) -> Option<SsaValueId>,
    {
        Self::try_agree::<bool, P, _, _, fn(&bool, &bool) -> bool>(
            value,
            producer,
            |current, definition| match same.as_ref().and_then(|same| same(current, definition)) {
                Some(other) => PhiWebStep::same_as(other),
                None => {
                    if holds(current, definition) {
                        PhiWebStep::known(true)
                    } else {
                        PhiWebStep::unknown()
                    }
                }
            },
            |_, _| true,
            None,
        )
        .is_some()
    }

    /// The web's sources (values that are not φs); `None` when the web is too
    /// large.
    pub fn sources<P>(value: SsaValueId, producer: P) -> Option<Vec<SsaValueId>>
    where
        P: Fn(SsaValueId) -> Option<SsaOperation>,
    {
        let sources = RefCell::new(Vec::new());
        let succeeded = Self::try_agree::<bool, P, _, _, fn(&bool, &bool) -> bool>(
            value,
            producer,
            |current, _| {
                sources.borrow_mut().push(current);
                PhiWebStep::known(true)
            },
            |_, _| true,
            None,
        )
        .is_some();

        if succeeded {
            Some(sources.into_inner())
        } else {
            None
        }
    }

    fn inputs(phi: &SsaOperation) -> Vec<SsaValueId> {
        if phi.phi_inputs.is_empty() {
            phi.inputs.to_vec()
        } else {
            phi.phi_inputs.iter().map(|input| input.value).collect()
        }
    }
}
