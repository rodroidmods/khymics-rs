//! Benchmarking layer — port of `Khymics.Decompiler/Benchmarking/*.cs`.

pub mod benchmark_report_writer;
pub mod elf_plt_math_call_resolver;
pub mod generic_method_pointer_catalog;
pub mod layered_benchmark_runner;
pub mod libm_math_bindings;
pub mod native_method_catalog;
pub mod registration_method_binder;
pub mod script_branch_thunks;
pub mod script_call_target_resolver;
pub mod script_method_catalog;
pub mod script_method_clones;
pub mod script_signature_type_model;
pub mod source_recall_oracle;
