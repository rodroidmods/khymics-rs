//! Port of `Khymics.Decompiler/Analysis`.
//!
//! Ported so far:
//! - Batch 1 (foundations): `PointerExtent`, `FloatConversionDirection`,
//!   `ControlFlowGraph`, `PostDominanceAnalysis`, `DominanceAnalysis`,
//!   `MemorySsaModels`, `SsaLivenessAnalysis`.
//! - Batch 2: `MemoryEffectClassifier`, `MemorySsaRenamer`,
//!   `RegisterOperandModifier`.
//! - Batch 3: `InvariantVerifier` + `CfgAndMemoryVerifier` (partial-class
//!   pair), `SsaBuilder::place_phis`.
//! - Batch 4: StackSlot family (`StackSlotAnalysis`, `StackSlotInference`,
//!   `StackSlotAnalysis.Indexed`, `Mem2RegPromoter`) + `StackReloadAnalysis`.
//! - Batch 5: `SsaAnalysisModels`, `MemorySsaBuilder`.
//! - Batches 6+: `SsaPassInfrastructure` + pass family, SSA construction
//!   chain (`SsaBuilder::build`), `StackReloadForwarding`,
//!   `BytePartitionedMemorySsa`, `HelperMemoryEffectProvider`,
//!   `Origins/*` (12 files), `Specialization/*` (3 files).
//!
//! Complete: all 52 C# files under `Analysis/` have Rust counterparts.
//! See `port-manifest-analysis.json` next to this crate's `src/`.

pub mod algebraic_simplification;
pub mod byte_partitioned_memory_ssa;
pub mod cfg_and_memory_verifier;
pub mod constant_folding;
pub mod control_flow_graph;
pub mod copy_propagation;
pub mod cse_and_dead_code_passes;
pub mod dominance_analysis;
pub mod edge_zero_phi_input;
pub mod float_conversion_direction;
pub mod helper_memory_effect_provider;
pub mod invariant_verifier;
pub mod memory_effect_classifier;
pub mod memory_ssa_builder;
pub mod memory_ssa_models;
pub mod memory_ssa_renamer;
pub mod metadata_type_constraints;
pub mod optimistic_phi_constant;
pub mod origins;
pub mod piece_and_type_passes;
pub mod pointer_extent;
pub mod post_dominance_analysis;
pub mod register_operand_modifier;
pub mod specialization;
pub mod ssa_analysis_models;
pub mod ssa_builder;
pub mod ssa_construction_planner;
pub mod ssa_liveness_analysis;
pub mod ssa_pass_infrastructure;
pub mod ssa_rename_output;
pub mod ssa_rename_traversal;
pub mod ssa_renamer;
pub mod stack_reload_analysis;
pub mod stack_reload_forwarding;
pub mod stack_slot_analysis;
pub mod stack_slot_analysis_indexed;
pub mod stack_slot_inference;
pub mod type_constraint_propagation;

pub use algebraic_simplification::AlgebraicSimplificationPass;
pub use byte_partitioned_memory_ssa::{
    ByteInterval, BytePartitionedMemorySsa, DynamicAllocaSite, MemoryPartitionKey,
    MemoryPartitionKind, PartitionAccessKind, PartitionMemoryAccess, PartitionMemoryPhi,
    PartitionedAddress, ReachingStoreQueryResult, ReachingStoreStatus,
};
pub use constant_folding::ConstantFoldingPass;
pub use control_flow_graph::ControlFlowGraph;
pub use copy_propagation::CopyPropagationPass;
pub use cse_and_dead_code_passes::{CommonSubexpressionEliminationPass, DeadCodeEliminationPass};
pub use dominance_analysis::{DominanceAnalysis, DominanceInfo};
pub use edge_zero_phi_input::EdgeZeroPhiInputPass;
pub use float_conversion_direction::FloatConversionDirection;
pub use helper_memory_effect_provider::HelperMemoryEffectProvider;
pub use invariant_verifier::{InvariantVerifier, InvariantViolation, VerificationResult};
pub use memory_effect_classifier::MemoryEffectClassifier;
pub use memory_ssa_builder::MemorySsaBuilder;
pub use memory_ssa_models::{
    CallMemoryEffect, MemoryAccess, MemoryAccessKind, MemoryPhi, MemoryPhiInput,
    MemorySsaDefinitionKind, MemorySsaResult, MemorySsaValue, OperationMemoryEffect,
};
pub use metadata_type_constraints::MetadataTypeConstraints;
pub use optimistic_phi_constant::OptimisticPhiConstantPass;
pub use piece_and_type_passes::PieceSubpieceSimplificationPass;
pub use pointer_extent::PointerExtent;
pub use register_operand_modifier::RegisterOperandModifier;
pub use ssa_analysis_models::{SsaBuildResult, SsaDefinition, SsaDefinitionKind, SsaUse};
pub use ssa_builder::SsaBuilder;
pub use ssa_liveness_analysis::{LiveSet, SsaLivenessAnalysis, SsaLivenessResult};
pub use ssa_pass_infrastructure::{SsaPass, SsaPassContext, SsaPassManager, SsaPassRunReport};
pub use stack_reload_forwarding::StackReloadForwarding;
pub use stack_slot_analysis::{
    Mem2RegPromoter, Mem2RegResult, StackAccess, StackAccessKind, StackSlot,
    StackSlotAnalysisResult, StackSlotAnalyzer, StackSlotInfo,
};
pub use stack_slot_analysis_indexed::{IndexedStackAccess, IndexedStackExtents};
pub use type_constraint_propagation::TypeConstraintPropagationPass;
