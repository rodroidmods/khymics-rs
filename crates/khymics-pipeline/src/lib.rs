//! Session orchestration, verification, benchmarking, and compatibility.
//!
//! Mirrors `Khymics.Decompiler/Pipeline`, `Verification`, `Benchmarking`,
//! `Compatibility`, and `Dynamic` — one submodule folder per C# layer.

pub use khymics_core::prof;

pub mod benchmarking;
pub mod compatibility;
pub mod dynamic;
pub mod mem_trace;
pub mod pipeline;
pub mod verification;

/// Prints the `KHYMICS_PROF=1` counters collected across crates.
pub fn report_prof() {
    khymics_core::prof::report(khymics_core::prof::CORE_COUNTERS);
    khymics_passes::report_prof();
    khymics_core::prof::report(&PIPELINE_COUNTERS);
    pipeline::decompiler_pipeline::report_phase_totals();
    pipeline::default_semantic_analysis_stage::report_pass_totals();
    khymics_core::prof::report_activity();
}

static PIPELINE_COUNTERS: &[&khymics_core::prof::Counter] = &[
    &pipeline::semantic_phase_runner::C_PIPE_EQ,
    &pipeline::semantic_phase_runner::C_PIPE_FIXPOINT,
    &pipeline::semantic_phase_runner::C_PIPE_VERIFIED,
    &pipeline::semantic_phase_runner::C_PIPE_SYNC,
    &pipeline::default_semantic_analysis_stage::C_PIPE_ORIGIN_TYPES,
    &pipeline::default_semantic_analysis_stage::C_PIPE_ENTER_ORIGINS,
    &pipeline::default_semantic_analysis_stage::C_PIPE_SPEC_PLAN,
    &benchmarking::script_signature_type_model::C_DESCRIBE_INDEX,
    &benchmarking::script_signature_type_model::C_DESCRIBE_SIGNATURE,
    &benchmarking::script_signature_type_model::C_DESCRIBE_METADATA,
    &benchmarking::script_signature_type_model::C_DESCRIBE_REST,
    &benchmarking::script_signature_type_model::C_DESCRIBE_NONE,
    &pipeline::callee_template_resolver::C_LIFT_CALLS,
    &pipeline::callee_template_resolver::C_LIFT_HIT,
    &pipeline::callee_template_resolver::C_LIFT_TIME,
    &pipeline::callee_template_resolver::C_LIFT_FULL,
    &pipeline::callee_template_resolver::C_LIFT_WAIT,
    &pipeline::callee_template_resolver::C_STRUCT_TIME,
    &pipeline::callee_template_resolver::C_STRUCT_FULL,
    &pipeline::callee_template_resolver::C_LIFT_ENTRIES,
    &pipeline::callee_template_resolver::C_SEED_INSERT,
    &pipeline::callee_template_resolver::C_SEED_REJECT,
];
