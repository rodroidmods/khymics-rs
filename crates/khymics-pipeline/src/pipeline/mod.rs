//! Pipeline layer — port of `Khymics.Decompiler/Pipeline/*.cs`.

pub mod arm32_machine_analysis_stage;
pub mod arm64_machine_analysis_stage;
pub mod callee_template_resolver;
pub mod closure_method_resolver;
pub mod declared_argument_objects;
pub mod decompiler_pipeline;
pub mod default_semantic_analysis_stage;
pub mod default_ssa_analysis_stage;
pub mod default_structuring_stage;
pub mod elf_constant_memory_reader;
pub mod elf_entry_register_use;
pub mod elf_entry_stack_argument_use;
pub mod elf_pointer_extent;
pub mod managed_entry_register_bound;
pub mod method_artifact_store;
pub mod native_decompiler_session;
pub mod pipeline_contracts;
pub mod plt_imported_symbol_resolver;
pub mod residue_probe;
pub mod runner_wiring;
pub mod script_delegate_signatures;
pub mod script_method_names;
pub mod semantic_phase_runner;
pub mod stage_hits;
pub mod x64_machine_analysis_stage;
