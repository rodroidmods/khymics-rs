//! ARM64 disassembly and lifting. Mirrors `Khymics.Decompiler/Disassembly`.

pub use crate::binary::error::BinaryImageError;

pub mod aapcs64_abi;
pub mod aarch32;
pub mod aapcs64_call_argument_map;
pub mod aapcs64_models;
pub mod arm64_control_flow_graph;
pub mod arm64_instruction_classifier;
pub mod arm64_jump_table_resolver;
pub mod arm64_lift_context;
pub mod arm64_lift_semantics;
pub mod arm64_lifter;
// NOTE(port): faithful port of C# helpers whose callers have not been wired yet
// (frontend-internal classify entry); kept for the pipeline wave.
#[allow(dead_code)]
pub mod arm64_memory_operand;
pub mod arm64_operand_parser;
// NOTE(port): see arm64_memory_operand note.
#[allow(dead_code)]
pub mod arm64_register_access;
pub mod call_abi;
pub mod call_clone_resolver;
pub mod control_flow_graph_builder;
pub mod decided_branches;
pub mod exarmo;
pub mod exception_region_provider;
pub mod instruction_model;
pub mod instruction_substitution;
pub mod method_boundaries;
pub mod native_body_resolver;
pub mod no_return_analysis;
pub mod outlined_thunk_resolver;
pub mod raw_arm64_decoder;
pub mod tail_unmerging;
pub mod x64;
