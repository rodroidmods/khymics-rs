//! Machine analysis, semantic lowering, and control-flow structuring.
//!
//! Mirrors `Khymics.Decompiler/Analysis`, `Semantics`, and `Structuring` as one
//! crate: the three folders are mutually recursive in C# (Semantics imports
//! Structuring in 12 files, Structuring imports Semantics in 134, and Analysis
//! and Semantics are cyclic too), so Cargo cannot split them.

pub use khymics_core::prof;

pub mod analysis;
pub mod semantics;
pub mod structuring;

/// Cached `IL2CPP_*` environment read.
///
/// Trace/debug switches are queried inside per-block and per-expression loops.
/// `std::env::var` is not free on Windows (environment lookup + allocation), so
/// read it once per process instead. The environment does not change during a
/// run, so caching is semantically identical.
#[macro_export]
macro_rules! cached_env {
    ($name:literal) => {{
        static VALUE: ::std::sync::OnceLock<Option<String>> = ::std::sync::OnceLock::new();
        VALUE.get_or_init(|| ::std::env::var($name).ok()).as_deref()
    }};
}

pub static PASS_COUNTERS: &[&khymics_core::prof::Counter] = &[
    &semantics::semantic_definitions::C_DEFS_COLLECT,
    &semantics::semantic_definitions::C_DEFS_REACHING,
    &semantics::semantic_reachability::C_REACH_KEEP,
    &semantics::semantic_reachability::C_REACH_SUCCESSORS,
    &semantics::semantic_lowering_session::C_LOWER_BLOCK,
    &semantics::semantic_lowering_session::C_LOWER_OP,
    &semantics::semantic_lowering_session::C_LOWER_OP_CALL,
    &semantics::semantic_lowering_session::C_LOWER_OP_LOAD,
    &semantics::semantic_lowering_session::C_LOWER_OP_STORE,
    &semantics::semantic_lowering_session::C_LOWER_OP_BRANCH,
    &semantics::semantic_lowering_session::C_LOWER_OP_RETURN,
    &semantics::semantic_lowering_session::C_LOWER_OP_PHI,
    &semantics::semantic_lowering_session::C_LOWER_OP_COPY,
    &semantics::semantic_lowering_session::C_LOWER_OP_ARITH,
    &semantics::semantic_lowering_session::C_LOWER_OP_OTHER,
    &semantics::fact_db_semantic_adapters::C_RF_STATIC,
    &structuring::control_flow_structurer::C_ST_BUILD_GRAPH,
    &structuring::control_flow_structurer::C_RC_CLONE,
    &semantics::dead_local_elimination::C_DCE_READ,
    &semantics::dead_local_elimination::C_DCE_OBSERVED,
    &semantics::dead_local_elimination::C_DCE_ASSIGNED,
    &semantics::dead_local_elimination::C_DCE_EPHEMERAL,
    &semantics::dead_local_elimination::C_DCE_STACKUSE,
    &semantics::dead_local_elimination::C_DCE_NORMALLY,
    &semantics::dead_local_elimination::C_DCE_LIVECALLS,
    &semantics::dead_local_elimination::C_DCE_SELFONLY,
    &semantics::dead_local_elimination::C_DCE_DEADSTORES,
    &semantics::dead_local_elimination::C_DCE_DISCARDED,
    &semantics::dead_local_elimination::C_DCE_LOSTFRAMES,
    &semantics::dead_local_elimination::C_DCE_FRAMESKEPT,
    &semantics::dead_local_elimination::C_DCE_MANAGED,
    &semantics::dead_local_elimination::C_DCE_LOOP,
    &structuring::control_flow_structurer::C_RC_EQ,
    &structuring::control_flow_structurer::C_RC_EFFECTS,
    &structuring::control_flow_structurer::C_RC_LOST_DEF,
    &structuring::control_flow_structurer::C_RC_GOTO,
    &structuring::control_flow_structurer::C_RC_CHECK,
    &structuring::control_flow_structurer::C_RC_MODEL_CMP,
    &structuring::control_flow_structurer::C_RC_FLOW_MODEL,
    &structuring::control_flow_structurer::C_RC_FLOW_CMP,
    &structuring::control_flow_structurer::C_RC_REWRITE,
    &structuring::control_flow_structurer::C_ST_SPLIT_WEBS,
    &structuring::control_flow_structurer::C_ST_REDUCIBLE,
    &structuring::control_flow_structurer::C_ST_RESUGAR,
    &structuring::control_flow_structurer::C_ST_TRY_REDUCE,
    &structuring::control_flow_structurer::C_ST_ANALYZE,
    &structuring::control_flow_structurer::C_ST_TAIL_DUP,
    &structuring::control_flow_structurer::C_ST_FLOW_MODEL,
    &semantics::fact_db_semantic_adapters::C_RF_KLASS,
    &semantics::fact_db_semantic_adapters::C_RF_META,
    &semantics::fact_db_semantic_adapters::C_RF_REGISTER,
    &semantics::fact_db_semantic_adapters::C_RF_DECOMPOSE,
    &semantics::fact_db_semantic_adapters::C_RF_INTERIOR,
    &semantics::fact_db_semantic_adapters::C_RF_STACK,
    &semantics::fact_db_semantic_adapters::C_RF_IMAGE,
    &semantics::fact_db_semantic_adapters::C_RF_HEADER,
    &semantics::fact_db_semantic_adapters::C_RF_DECLARING,
    &semantics::fact_db_semantic_adapters::C_RF_ARGDEP,
    &semantics::fact_db_semantic_adapters::C_RF_FIND_FIELD,
    &semantics::fact_db_semantic_adapters::C_RF_DESCENDANT,
    &semantics::fact_db_semantic_adapters::C_RF_CANDIDATES,
    &semantics::fact_db_semantic_adapters::C_RF_CLOSED_ARGS,
    &semantics::fact_db_semantic_adapters::C_RF_TYPEDEF,
    &semantics::semantic_lowering_session::C_LD_USAGE,
    &semantics::semantic_lowering_session::C_LD_FLOATLIT,
    &semantics::semantic_lowering_session::C_LD_RESOLVE_FIELD,
    &semantics::semantic_lowering_session::C_LD_CREATE_FIELD,
    &semantics::semantic_lowering_session::C_LD_ARRAY_LENGTH,
    &semantics::semantic_lowering_session::C_LD_ARRAY_ELEM_ADDR,
    &semantics::semantic_lowering_session::C_LD_ARRAY_ELEM_SCALED,
    &semantics::semantic_lowering_session::C_LD_ARRAY_ALLOC_SLOT,
    &semantics::semantic_lowering_session::C_LD_TYPED_ARRAY_ELEM,
    &semantics::semantic_lowering_session::C_LD_NESTED_VALUE,
    &semantics::semantic_lowering_session_expressions::C_LOWER_VALUE,
    &semantics::semantic_lowering_session_expressions::C_LOWER_KILLED,
    &semantics::semantic_lowering_session_arrays::C_LOWER_DEFINITION,
    &analysis::origins::origin_analysis::C_ORIGINS_RUN,
    &analysis::origins::origin_analysis::C_ORIGINS_NEW,
    &analysis::origins::origin_analysis::C_ORIGINS_AGREE,
    &analysis::origins::origin_analysis::C_ORIGINS_INDEXES,
    &analysis::origins::origin_types::C_ORIGIN_TYPES_NEW,
    &semantics::semantic_lowerer::C_LOWER_DESCRIBE,
    &semantics::semantic_lowerer::C_SESSION_NEW,
    &analysis::origins::origin_types::C_BUILD_FRAME,
    &analysis::origins::frame_contents::C_FRAME_RUN,
    &analysis::origins::frame_contents::C_FRAME_PREPARE,
    &analysis::origins::frame_contents::C_FRAME_CLOSE_EXACT,
    &analysis::origins::frame_contents::C_FRAME_CLOSE_TARGETS,
    &analysis::origins::frame_contents::C_FRAME_MISSING,
    &analysis::origins::frame_contents::C_FRAME_EFFECTS,
    &analysis::origins::frame_contents::C_FRAME_SOLVE,
    &analysis::origins::frame_contents::C_FRAME_RETAINED,
    &analysis::origins::frame_contents::C_FRAME_FINALIZE,
    &analysis::origins::frame_contents::C_FRAME_ROUNDS,
    &analysis::origins::frame_contents::C_FRAME_RUNS,
    &analysis::origins::frame_contents::C_PREP_HEAD,
    &analysis::origins::frame_contents::C_PREP_SP,
    &analysis::origins::frame_contents::C_PREP_SITES,
    &analysis::origins::frame_contents::C_PREP_OPS,
    &analysis::origins::frame_contents::C_PREP_STACK,
    &analysis::origins::frame_contents::C_PREP_WINDOWS,
    &analysis::origins::frame_contents::C_CLOSE_TARGET_ITERS,
    &structuring::structured_dead_argument_pass::C_DA_PAIRS,
    &structuring::structured_dead_argument_pass::C_DA_WITH_ARG,
    &structuring::structured_dead_argument_pass::C_DA_READ,
    &structuring::structured_dead_argument_pass::C_DA_READ_NONE,
];

/// Prints the `KHYMICS_PROF=1` counters collected by the passes crate.
pub fn report_prof() {
    khymics_core::prof::report(PASS_COUNTERS);
}
