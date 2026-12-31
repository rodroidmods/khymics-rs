//! Port of `Khymics.Decompiler/Dynamic/DifferentialProbeRunner.cs` (141 lines).
//!
//! Sibling faces are the landed Dynamic ports, called at their landed
//! signatures:
//! - `crate::dynamic::probe_models::IProbeExecutor::execute(&self,
//!   request: &ProbeRequest, config: &ProbeConfig,
//!   cancellation_token: &CancellationToken) -> RawTrace` (infallible: the
//!   executor encodes failures in `RawTrace.StopReason`;
//!   `CancellationToken` is `khymics_core::model::CancellationToken`).
//! - `crate::dynamic::machine_ir_interpreter::MachineIrInterpreter::execute(
//!   &self, method: &MachineMethod, request: &ProbeRequest,
//!   config: &ProbeConfig, cancellation_token: CancellationToken) ->
//!   RawTrace` (token by value — it is a cheap cloneable handle); `new()` is
//!   the C# implicit parameterless constructor.
//! - `crate::dynamic::behavior_digest::BehaviorDigestBuilder::build(
//!   request, config, trace, sha256) -> Result<BehaviorDigest, String>`
//!   (extra `sha256` per the module-level SHA-256 seam of that port, same
//!   as `verification::benchmark_artifacts`); `StopReason::name()` /
//!   `MemoryAccessKind::name()` / `CallKind::name()` give the C# enum names.
//! - `MachineMethod` is the finished face
//!   `khymics_core::ir::machine_ir::MachineMethod`.
//!
//! NOTE(port) — sync conversion: C# `ValueTask<DifferentialProbeResult>
//! RunAsync` becomes infallible-except-digest-building `run` returning
//! `Result<_, String>`; C# performs no cancellation check of its own in
//! `RunAsync` (the executor/interpreter own theirs), and neither does this
//! port. C# `string.Join("\n", values)` over the `Normalized*` records
//! calls record `ToString()`, so [`join_accesses`]/[`join_calls`] reproduce
//! the C# record text `TypeName { Field = value, ... }` (strings
//! unquoted, enum kinds by name) field-by-field; both sides are formatted
//! identically, so the equality decision is unchanged either way and the
//! text matches C#. C# `$"{bool}"` prints `True`/`False`; see
//! [`csharp_bool`].

use std::sync::Arc;

use khymics_core::ir::machine_ir::MachineMethod;
use khymics_core::model::CancellationToken;

use crate::dynamic::behavior_digest::{
    BehaviorDigest, BehaviorDigestBuilder, NormalizedCall, NormalizedMemoryAccess,
};
use crate::dynamic::machine_ir_interpreter::MachineIrInterpreter;
use crate::dynamic::probe_models::{IProbeExecutor, ProbeConfig, ProbeRequest, RawTrace};
use crate::verification::cutover_gate::Sha256Provider;

/// C# `public sealed record DifferentialMismatch(string Component,
/// string Expected, string Actual)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DifferentialMismatch {
    pub component: String,
    pub expected: String,
    pub actual: String,
}

impl DifferentialMismatch {
    pub fn new(
        component: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
    ) -> Self {
        Self {
            component: component.into(),
            expected: expected.into(),
            actual: actual.into(),
        }
    }
}

/// C# `public sealed record DifferentialProbeResult(BehaviorDigest Native,
/// BehaviorDigest Interpreted, ImmutableArray<DifferentialMismatch>
/// Mismatches)` with the computed `IsEquivalent` property.
#[derive(Clone, Debug)]
pub struct DifferentialProbeResult {
    pub native: BehaviorDigest,
    pub interpreted: BehaviorDigest,
    pub mismatches: Vec<DifferentialMismatch>,
}

impl DifferentialProbeResult {
    pub fn new(
        native: BehaviorDigest,
        interpreted: BehaviorDigest,
        mismatches: Vec<DifferentialMismatch>,
    ) -> Self {
        Self {
            native,
            interpreted,
            mismatches,
        }
    }

    /// C# `IsEquivalent => Mismatches.Length == 0`.
    pub fn is_equivalent(&self) -> bool {
        self.mismatches.is_empty()
    }
}

/// C# `public sealed class DifferentialProbeRunner(IProbeExecutor
/// nativeExecutor, MachineIrInterpreter? interpreter = null)`.
pub struct DifferentialProbeRunner {
    native_executor: Arc<dyn IProbeExecutor>,
    interpreter: MachineIrInterpreter,
}

impl DifferentialProbeRunner {
    /// C# primary-constructor form with the default `interpreter ?? new()`.
    pub fn new(native_executor: Arc<dyn IProbeExecutor>) -> Self {
        Self {
            native_executor,
            interpreter: MachineIrInterpreter::new(),
        }
    }

    /// C# constructor with an explicit `interpreter`.
    pub fn with_interpreter(
        native_executor: Arc<dyn IProbeExecutor>,
        interpreter: MachineIrInterpreter,
    ) -> Self {
        Self {
            native_executor,
            interpreter,
        }
    }

    /// C# `RunAsync(MachineMethod method, ProbeRequest request,
    /// ProbeConfig config, CancellationToken cancellationToken = default)`.
    ///
    /// NOTE(port): extra `sha256` parameter — see the module head. The
    /// reconciled native trace (native values with interpreted expressions
    /// grafted on where the observations agree) is compared against the
    /// interpreted trace.
    pub fn run(
        &self,
        method: &MachineMethod,
        request: &ProbeRequest,
        config: &ProbeConfig,
        cancellation_token: &CancellationToken,
        sha256: &dyn Sha256Provider,
    ) -> Result<DifferentialProbeResult, String> {
        let native_trace = self
            .native_executor
            .execute(request, config, cancellation_token);
        let interpreted_trace =
            self.interpreter
                .execute(method, request, config, cancellation_token.clone());
        let reconciled = reconcile_expressions(&native_trace, &interpreted_trace);
        Ok(Self::compare(
            BehaviorDigestBuilder::build(request, config, &reconciled, sha256)?,
            BehaviorDigestBuilder::build(request, config, &interpreted_trace, sha256)?,
        ))
    }

    /// C# `static Compare(BehaviorDigest native, BehaviorDigest interpreted)`.
    pub fn compare(native: BehaviorDigest, interpreted: BehaviorDigest) -> DifferentialProbeResult {
        let mut mismatches: Vec<DifferentialMismatch> = Vec::new();
        if !(native.stop_reason.is_successful() && interpreted.stop_reason.is_successful()) {
            mismatches.push(DifferentialMismatch::new(
                "stop",
                format!("successful:{}", native.stop_reason.name()),
                format!("successful:{}", interpreted.stop_reason.name()),
            ));
        }
        add_if_different(
            &mut mismatches,
            "reads",
            join_accesses(&native.reads),
            join_accesses(&interpreted.reads),
        );
        add_if_different(
            &mut mismatches,
            "writes",
            join_accesses(&native.writes),
            join_accesses(&interpreted.writes),
        );
        add_if_different(
            &mut mismatches,
            "return",
            native.return_expression.clone(),
            interpreted.return_expression.clone(),
        );
        add_if_different(
            &mut mismatches,
            "direct-calls",
            join_calls(&native.direct_calls),
            join_calls(&interpreted.direct_calls),
        );
        add_if_different(
            &mut mismatches,
            "indirect-calls",
            join_calls(&native.indirect_calls),
            join_calls(&interpreted.indirect_calls),
        );
        add_if_different(
            &mut mismatches,
            "path",
            native.path_hash.clone(),
            interpreted.path_hash.clone(),
        );
        add_if_different(
            &mut mismatches,
            "safety",
            format!(
                "{}/{}/{}",
                csharp_bool(native.used_synthetic_zero_page),
                csharp_bool(native.hit_plt_return_stub),
                csharp_bool(native.budget_exceeded)
            ),
            format!(
                "{}/{}/{}",
                csharp_bool(interpreted.used_synthetic_zero_page),
                csharp_bool(interpreted.hit_plt_return_stub),
                csharp_bool(interpreted.budget_exceeded)
            ),
        );
        DifferentialProbeResult::new(native, interpreted, mismatches)
    }
}

/// C# private `ReconcileExpressions(RawTrace native, RawTrace interpreted)`:
/// the interpreted return expression wins only when both traces return the
/// same value and the interpreted expression is non-blank; memory accesses
/// take the interpreted `ValueExpression`s only when every access agrees on
/// address/size/kind/value.
fn reconcile_expressions(native: &RawTrace, interpreted: &RawTrace) -> RawTrace {
    let return_expression = if native.return_value == interpreted.return_value
        && interpreted
            .return_expression
            .as_ref()
            .is_some_and(|text| !text.trim().is_empty())
    {
        interpreted.return_expression.clone()
    } else {
        native.return_expression.clone()
    };
    let mut accesses = native.memory_accesses.clone();
    if native.memory_accesses.len() == interpreted.memory_accesses.len()
        && native
            .memory_accesses
            .iter()
            .zip(interpreted.memory_accesses.iter())
            .all(|(observed, expected)| {
                observed.address == expected.address
                    && observed.size == expected.size
                    && observed.kind == expected.kind
                    && observed.value == expected.value
            })
    {
        for (access, expected) in accesses.iter_mut().zip(interpreted.memory_accesses.iter()) {
            access.value_expression = expected.value_expression.clone();
        }
    }

    let mut reconciled = native.clone();
    reconciled.return_expression = return_expression;
    reconciled.memory_accesses = accesses;
    reconciled
}

fn add_if_different(
    mismatches: &mut Vec<DifferentialMismatch>,
    component: &str,
    expected: String,
    actual: String,
) {
    // C# StringComparison.Ordinal.
    if expected != actual {
        mismatches.push(DifferentialMismatch::new(component, expected, actual));
    }
}

/// C# `Join<T>(IEnumerable<T>) => string.Join("\n", values)` over
/// `NormalizedMemoryAccess` records (record `ToString()` form).
fn join_accesses(values: &[NormalizedMemoryAccess]) -> String {
    values
        .iter()
        .map(|value| {
            format!(
                "NormalizedMemoryAccess {{ Instruction = {}, Location = {}, Size = {}, ValueExpression = {}, Kind = {} }}",
                value.instruction,
                value.location,
                value.size,
                value.value_expression,
                value.kind.name(),
            )
        })
        .collect::<Vec<String>>()
        .join("\n")
}

/// C# `Join<T>(IEnumerable<T>) => string.Join("\n", values)` over
/// `NormalizedCall` records (record `ToString()` form).
fn join_calls(values: &[NormalizedCall]) -> String {
    values
        .iter()
        .map(|value| {
            format!(
                "NormalizedCall {{ Instruction = {}, Target = {}, Kind = {}, Depth = {} }}",
                value.instruction,
                value.target,
                value.kind.name(),
                value.depth,
            )
        })
        .collect::<Vec<String>>()
        .join("\n")
}

/// C# `$"{bool}"` interpolation prints `True` / `False`.
fn csharp_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}
