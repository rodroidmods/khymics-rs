//! C# emission decisions: naming, typing, coercion, statement shaping.
//!
//! Mirrors the non-Roslyn part of `Khymics.Decompiler/Emit`. Output is a
//! `khymics-cst` tree; formatting is the sidecar's job.

pub mod compiler_generated_members;
pub mod csharp_body_sugar;
pub mod csharp_coercion;
pub mod csharp_compilation_audit;
pub mod csharp_constants;
pub mod csharp_emitter;
pub mod csharp_expression_emitter;
pub mod csharp_expression_primitives;
pub mod csharp_initializer_spacing;
pub mod csharp_literal_suffix;
pub mod csharp_literal_typing;
pub mod csharp_local_naming;
pub mod csharp_name_shortener;
pub mod csharp_names;
pub mod csharp_null_conditional;
pub mod csharp_operators;
pub mod csharp_rank_spacing;
pub mod csharp_raw_byte_arrays;
pub mod csharp_reachability;
pub mod csharp_residue_probe;
pub mod csharp_shell_usings;
pub mod host_library_types;
pub mod csharp_statement_emitter;
pub mod csharp_symbol_names;
pub mod csharp_syntax_audit;
pub mod csharp_this_qualifier;
pub mod csharp_type_argument_elision;
pub mod csharp_type_renderer;
pub mod csharp_type_shell_emitter;
pub mod csharp_unsafe_contexts;
pub mod declared_member_collector;
pub mod enum_member_namer;
pub mod evidence_walker;
pub mod export_access_widening;
pub mod export_compile_fixes;
pub mod export_project_writer;
pub mod export_stub_references;
pub mod hir;
pub mod intrinsic_support_source;
pub mod method_signature_lookup;
pub mod parameter_default_lookup;
pub mod semantic_name_simplifier;
pub mod shell_attribute_catalog_adapter;
pub mod target_symbol_catalog;
