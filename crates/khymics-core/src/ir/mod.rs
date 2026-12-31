//! Port of `Khymics.Decompiler/Ir`.

pub mod inlined_accessor_kind;
pub mod machine_ir;
pub mod managed_array_type;
pub mod phi_web;
pub mod runtime_operations;
pub mod semantic_abi;
pub mod semantic_conversions;
pub mod semantic_expression_map;
pub mod semantic_expression_rewrite;
pub mod semantic_expression_walk;
pub mod semantic_intrinsic_kind;
pub mod semantic_invariant_verifier;
pub mod semantic_ir;
pub mod semantic_local_table;
pub mod ssa_ir;
pub mod structured_ast;
pub mod structured_expression_map;
pub mod structured_expression_walk;
pub mod synthetic_noreturn;
pub mod type_constraints;
pub mod typeof_name;

pub use inlined_accessor_kind::InlinedAccessorKind;
pub use machine_ir::{
    BlockId, ControlFlowEdge, ControlFlowEdgeKind, MachineBasicBlock, MachineMethod, MachineOpcode,
    MachineOperation, MachineValue, MachineValueKind, MemoryId, MemoryRegion, OperandModifier,
    OperandShiftKind, OperationId, ValueId,
};
pub use managed_array_type::ManagedArrayType;
pub use phi_web::{PhiWeb, PhiWebStep, PhiWebStepKind};
pub use semantic_abi::SemanticAbi;
pub use semantic_conversions::SemanticConversions;
pub use semantic_expression_map::{SemanticExpressionMap, SemanticLocalRenumbering};
pub use semantic_expression_rewrite::SemanticExpressionRewrite;
pub use semantic_expression_walk::SemanticExpressionWalk;
pub use semantic_intrinsic_kind::{
    SemanticIntrinsicClassifier, SemanticIntrinsicKind, SemanticOperators,
};
pub use semantic_invariant_verifier::{
    SemanticInvariantIssue, SemanticInvariantReport, SemanticInvariantVerifier,
};
pub use semantic_ir::{
    CallDispatch, CollectionInitializerItem, ConstValue, LandingPadMetadata, MemoryFenceKind,
    ResolvedAccess, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind,
};
pub use semantic_local_table::{SemanticLocalSymbol, SemanticLocalTable};
pub use ssa_ir::{PhiInput, SsaBlock, SsaMethod, SsaOperation, SsaValue, SsaValueId};
pub use structured_ast::{CatchClause, StructuredStatement, StructuringFallback};
pub use structured_expression_map::StructuredExpressionMap;
pub use structured_expression_walk::StructuredExpressionWalk;
pub use synthetic_noreturn::SyntheticNoreturn;
pub use type_constraints::{
    ByRefDirection, Signedness, TypeConstraint, TypeConstraintMerger, TypeConstraintShape,
};
pub use typeof_name::TypeofName;
