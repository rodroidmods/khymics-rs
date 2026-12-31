//! `global-metadata.dat` parsing and binding. Mirrors `Khymics.Decompiler/Metadata`.

pub use crate::binary::error::BinaryImageError;
pub use metadata_members::DefinitionRange;

pub mod adaptive_metadata_codec;
pub mod custom_attribute_reader;
pub mod fact_db;
pub mod fact_db_virtual_dispatch_resolver;
pub mod fact_models;
pub mod field_rva_table;
pub mod flags_enums;
pub mod friend_assemblies;
pub mod generic_inst_binder;
pub mod global_metadata;
pub mod global_metadata_literals;
pub mod global_metadata_models;
pub mod i_method_symbol_catalog;
pub mod il2cpp_field_offsets;
pub mod il2cpp_type_bitfield;
pub mod il2cpp_type_graph;
pub mod instance_field_layout_binder;
pub mod metadata_blob_reader;
pub mod metadata_codec;
pub mod metadata_fact_providers;
pub mod metadata_member_reader;
pub mod metadata_members;
pub mod metadata_type_naming;
pub mod metadata_usage;
pub mod metadata_usage_slot_scanner;
pub mod method_spec_binder;
pub mod parity_providers;
pub mod registration_discovery;
pub mod registration_metadata_usage_binder;
pub mod registration_reader;
pub mod rgctx_binder;
pub mod type_model_binder;
pub mod value_type_abi_layout;
