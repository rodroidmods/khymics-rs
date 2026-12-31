//! Port of `Khymics.Decompiler/Pipeline/DefaultSemanticAnalysisStage.cs`
//! (2,821 lines): the semantic-analysis stage — SSA lowering plus the full
//! cascade of semantic folding passes ([`DefaultSemanticAnalysisStage::lower`]),
//! the tail-unmerge planner ([`DefaultSemanticAnalysisStage::plan_unmerge`])
//! and the runtime-class specialization planner
//! ([`DefaultSemanticAnalysisStage::plan_specialization`]) consumed by
//! `DecompilerPipeline`.
//!
//! # Assumed sibling shapes (in-flight pipeline siblings)
//!
//! - `crate::pipeline::pipeline_contracts`: `MethodAnalysisRequest` with
//!   fields `method: MethodKey`, `entry_address: u64`, `bytes: Arc<[u8]>`,
//!   `abi: TargetAbi`, `fact_context: Option<Arc<dyn Any + Send + Sync>>`,
//!   `export: bool`, `origins: Option<MethodOriginState>`; trait
//!   `ISemanticAnalysisStage` with
//!   `fn lower(&self, method: &SsaMethod, request: &mut MethodAnalysisRequest,
//!   cancellation_token: &CancellationToken) -> SemanticMethod`.
//!   (`&mut` because `request.Origins` is a shared mutable cache the stage
//!   fills via `MethodOriginState::for_method`.)
//! - `crate::pipeline::semantic_phase_runner::SemanticPhaseRunner` (landed):
//!   `sync_and_audit(SemanticMethod) -> SemanticMethod`,
//!   `run_fixpoint<F: FnMut(SemanticMethod) -> SemanticMethod>(method,
//!   max_rounds: i32, round_body: F, dce_on_change: bool,
//!   cancellation_token: &CancellationToken, stage_name: Option<&str>,
//!   max_expression_depth: i32) -> PipelineResult<SemanticMethod>`
//!   (call sites `.expect(...)` the cancellation error, the C# throw analogue),
//!   `dce_if_changed(before: &SemanticMethod, after: SemanticMethod)
//!   -> SemanticMethod`,
//!   `has_unresolved_memory_ops(&SemanticMethod, bool, bool) -> bool`,
//!   `has_unresolved_loads(&SemanticMethod) -> bool`,
//!   `has_unresolved_stores(&SemanticMethod) -> bool`.
//! - `crate::pipeline::stage_hits::StageHits`: `enabled() -> bool`,
//!   `note(stage: &str, changed: bool)` (C# `StageHits.cs`, sibling port).
//!
//! # NOTE(port) seams
//!
//! - C# casts `_fieldLookup` to a dozen sibling interfaces
//!   (`_fieldLookup as IStaticFieldLookup`, `as IMethodDeclarationLookup`, …).
//!   Rust trait objects cannot be downcast, so those views arrive through
//!   [`SemanticFieldLookupViews`] (same pattern as the slots on
//!   `SemanticResolverSet`); each call site falls back to the matching
//!   `SemanticResolverSet` slot where one exists.
//! - `OriginTypes::new` 的 `helper_of` 闭包已接线：捕获 owned
//!   `Arc<SsaMethod>` 克隆 + 已克隆的 bindings/addresses/got Arc（`SsaMethod`
//!   现 derive `Clone`，`DiagnosticBag` 手写 `Clone`）。
//! - `SpecializationModel::field_offset` 已接线：捕获 owned `Arc<SsaMethod>`
//!   克隆 + lookup/runtime-facts Arc（自由形 `field_offset_of_with`）。
//! - 分区记忆 SSA 经 contracts 形参传递（`SsaPipelineResult::partitioned_memory`
//!   → `ISemanticAnalysisStage::lower` 的形参 → 联立求解），不挂 `SsaMethod`
//!   （core 无此载体，类型在 passes analysis 层）。
//! - `ShapeOf`'s FactDb casts: `is_by_ref_like` is a trait method on
//!   `IInstanceFieldLookup` (used directly); `IsEnumValue` /
//!   `HasInlineArray` have no trait-object face in khymics-passes yet
//!   (`FactDbSemanticAdapters::is_enum_value(&self, &TypeConstraint)
//!   -> Option<bool>` and `has_inline_array(&self, &TypeKey) ->
//!   Option<bool>` are inherent-only / missing), so those two `ClassShape`
//!   fields are `None` here.
//! - C# `ThrowIfCancellationRequested` throws; the Rust `CancellationToken`
//!   returns `Result`, swallowed with `let _ =` following the passes-code
//!   convention. `GuardExpressionDepth` panics with the C# message (the
//!   Rust port of the `InvalidOperationException`).
//! - `PhiAddressLoadSplitting::apply_result` has no
//!   `allow_selector_demotion` parameter (the struct `apply` does); split
//!   counts are read through `apply_result`, methods through `apply`.
//! - `OriginFacts::clone_for_frame` 已提升为 `pub`（passes 面），
//!   `origin_types_for`/`enter_origins` 直接克隆缓存事实。
//! - passes 双同名 `ISwitchStructureProvider` 已统一为结构化层一份
//!   （Arc 形，async 图 re-export 同一类型）；旧 `SemanticsSwitchAdapter` 已删。

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use khymics_core::{FxIndexMap as IndexMap, FxIndexSet as IndexSet};
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatementKind,
    SsaMethod, SsaOperation, TypeConstraint,
};
use khymics_core::model::{CancellationToken, MethodKey, TypeKey};
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;
use khymics_frontend::disasm::instruction_model::DecodedInstruction;
use khymics_frontend::disasm::instruction_substitution::{InstructionSubstitution, RegisterPiece};
use khymics_frontend::disasm::native_body_resolver::NativeFlow;
use khymics_frontend::disasm::tail_unmerging::TailUnmergePlan;
use khymics_passes::analysis::byte_partitioned_memory_ssa::BytePartitionedMemorySsa;
use khymics_passes::analysis::origins::call_slots::CallSlots;
use khymics_passes::analysis::origins::method_origin_state::MethodOriginState;
use khymics_passes::analysis::origins::origin_analysis::OriginFacts;
use khymics_passes::analysis::origins::origin_scope::{OriginScope, OriginScopeExit};
use khymics_passes::analysis::origins::origin_trace::OriginTrace;
use khymics_passes::analysis::origins::origin_types::OriginTypes;
use khymics_passes::analysis::origins::static_join_planner::StaticJoinPlanner;
use khymics_passes::analysis::specialization::runtime_class_image::{
    ClassShape, RuntimeClassImage,
};
use khymics_passes::analysis::specialization::runtime_specializer::{
    ReturnBufferPlan, RuntimeSpecializer, SpecializationModel,
};
use khymics_passes::semantics::abi_placeholder_pruning::AbiPlaceholderPruning;
use khymics_passes::semantics::access_path_folding::AccessPathFolding;
use khymics_passes::semantics::address_phi_element_factoring::AddressPhiElementFactoring;
use khymics_passes::semantics::address_phi_load_folding::AddressPhiLoadFolding;
use khymics_passes::semantics::adjacent_field_lane_folding::AdjacentFieldLaneFolding;
use khymics_passes::semantics::aligned_frame_or_folding::AlignedFrameOrFolding;
use khymics_passes::semantics::allocation_ctor_folding::AllocationCtorFolding;
use khymics_passes::semantics::arm64_ieee_float_folding::Arm64IeeeFloatFolding;
use khymics_passes::semantics::array_abi_witness_folding::ArrayAbiWitnessFolding;
use khymics_passes::semantics::array_cursor_folding::ArrayCursorFolding;
use khymics_passes::semantics::array_data_pointer_folding::ArrayDataPointerFolding;
use khymics_passes::semantics::array_element_type_check_folding::ArrayElementTypeCheckFolding;
use khymics_passes::semantics::array_empty_folding::ArrayEmptyFolding;
use khymics_passes::semantics::array_local_retyping::ArrayLocalRetyping;
use khymics_passes::semantics::array_set_call_folding::ArraySetCallFolding;
use khymics_passes::semantics::array_subscript_normalization::ArraySubscriptNormalization;
use khymics_passes::semantics::async_catch_all_stripping::AsyncCatchAllStripping;
use khymics_passes::semantics::async_state_machine_folding::AsyncStateMachineFolding;
use khymics_passes::semantics::available_expression_cse::AvailableExpressionCse;
use khymics_passes::semantics::base_constructor_folding::BaseConstructorFolding;
use khymics_passes::semantics::base_instance_call_folding::BaseInstanceCallFolding;
use khymics_passes::semantics::bit_rotation_folding::BitRotationFolding;
use khymics_passes::semantics::boolean_return_flag_folding::BooleanReturnFlagFolding;
use khymics_passes::semantics::bound_helper_folding::BoundHelperFolding;
use khymics_passes::semantics::boxed_instance_call_folding::BoxedInstanceCallFolding;
use khymics_passes::semantics::by_ref_field_address_folding::ByRefFieldAddressFolding;
use khymics_passes::semantics::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use khymics_passes::semantics::byte_order_folding::ByteOrderFolding;
use khymics_passes::semantics::call_result_clobber_folding::CallResultClobberFolding;
use khymics_passes::semantics::call_result_register_binding::CallResultRegisterBinding;
use khymics_passes::semantics::callee_outlining::CalleeOutliningFolding;
use khymics_passes::semantics::callee_outlining_facts::ICalleeOutliningFacts;
use khymics_passes::semantics::castclass_check_folding::CastclassCheckFolding;
use khymics_passes::semantics::caught_exception_load_folding::CaughtExceptionLoadFolding;
use khymics_passes::semantics::class_init_guard_folding::ClassInitGuardFolding;
use khymics_passes::semantics::collection_add_folding::CollectionAddFolding;
use khymics_passes::semantics::collection_count_folding::CollectionCountFolding;
use khymics_passes::semantics::comparison_constant_signedness::ComparisonConstantSignedness;
use khymics_passes::semantics::concurrency_and_pinvoke_folding::ConcurrencyAndPInvokeFolding;
use khymics_passes::semantics::condition_code_folding::ConditionCodeFolding;
use khymics_passes::semantics::conditional_address_load_folding::ConditionalAddressLoadFolding;
use khymics_passes::semantics::constant_lookup_folding::ConstantLookupFolding;
use khymics_passes::semantics::constant_pool_folding::ConstantPoolFolding;
use khymics_passes::semantics::constant_reference_retyping::ConstantReferenceRetyping;
use khymics_passes::semantics::copy_value_propagation::CopyValuePropagation;
use khymics_passes::semantics::correlated_branch_threading::CorrelatedBranchThreading;
use khymics_passes::semantics::cxx_landing_pad_folding::CxxLandingPadFolding;
use khymics_passes::semantics::dead_frame_store_elimination::DeadFrameStoreElimination;
use khymics_passes::semantics::dead_local_elimination::DeadLocalElimination;
use khymics_passes::semantics::dead_receiver_folding::DeadReceiverFolding;
use khymics_passes::semantics::delegate_invoke_folding::DelegateInvokeFolding;
use khymics_passes::semantics::delegate_method_choice_splitting::DelegateMethodChoiceSplitting;
use khymics_passes::semantics::delegate_types::IDelegateTypeLookup;
use khymics_passes::semantics::discarded_conversion_store_folding::DiscardedConversionStoreFolding;
use khymics_passes::semantics::display_class_lambda_folding::DisplayClassLambdaFolding;
use khymics_passes::semantics::divisibility_test_folding::DivisibilityTestFolding;
use khymics_passes::semantics::edge_constant_return_splitting::EdgeConstantReturnSplitting;
use khymics_passes::semantics::edge_equality_copy_folding::EdgeEqualityCopyFolding;
use khymics_passes::semantics::empty_branch_collapse::EmptyBranchCollapse;
use khymics_passes::semantics::enumerator_use_folding::EnumeratorUseFolding;
use khymics_passes::semantics::fact_db_semantic_adapters::FactDbSemanticAdapters;
use khymics_passes::semantics::field_copy_propagation::FieldCopyPropagation;
use khymics_passes::semantics::fieldwise_value_construction::FieldwiseValueConstruction;
use khymics_passes::semantics::fieldwise_value_copy_folding::FieldwiseValueCopyFolding;
use khymics_passes::semantics::finally_handler_folding::FinallyHandlerFolding;
use khymics_passes::semantics::first_field_projection_folding::FirstFieldProjectionFolding;
use khymics_passes::semantics::float_bit_pattern_folding::FloatBitPatternFolding;
use khymics_passes::semantics::float_bit_pattern_folding::IMethodDeclarationLookup as FloatMethodDeclarationLookup;
use khymics_passes::semantics::float_bit_view_folding::FloatBitViewFolding;
use khymics_passes::semantics::float_clamp_folding::FloatClampFolding;
use khymics_passes::semantics::float_context_constant_typing::FloatContextConstantTyping;
use khymics_passes::semantics::frame_address_slot_folding::FrameAddressSlotFolding;
use khymics_passes::semantics::frame_copy_propagation::FrameCopyPropagation;
use khymics_passes::semantics::frame_operand_canonicalization::FrameOperandCanonicalization;
use khymics_passes::semantics::frame_pointer_address_folding::FramePointerAddressFolding;
use khymics_passes::semantics::frame_scratch_dead_store::FrameScratchDeadStore;
use khymics_passes::semantics::frame_slot_promotion::FrameSlotPromotion;
use khymics_passes::semantics::frame_value_layout_folding::FrameValueLayoutFolding;
use khymics_passes::semantics::frame_variable_recovery::FrameVariableRecovery;
use khymics_passes::semantics::fully_shared_caller_folding::{
    FullySharedCallerFolding, FullySharedCallerFoldingResult,
};
use khymics_passes::semantics::fully_shared_generic_abi::{
    FullySharedGenericAbi, STRUCT_TYPE_NAME, STRUCT_TYPEDEF_NAME,
};
use khymics_passes::semantics::fully_shared_value_folding::FullySharedValueFolding;
use khymics_passes::semantics::generic_receiver_signature_typing::GenericReceiverSignatureTyping;
use khymics_passes::semantics::generic_typeof_call_folding::GenericTypeofCallFolding;
use khymics_passes::semantics::generic_virtual_lookup_normalization::GenericVirtualLookupNormalization;
use khymics_passes::semantics::guarded_select_folding::GuardedSelectFolding;
use khymics_passes::semantics::hfa_carrier_phi_splitting::HfaCarrierPhiSplitting;
use khymics_passes::semantics::hfa_return_use_folding::HfaReturnUseFolding;
use khymics_passes::semantics::hfa_value_packing::HfaValuePacking;
use khymics_passes::semantics::identity_copy_folding::IdentityCopyFolding;
use khymics_passes::semantics::primitive_hash_code_folding::PrimitiveHashCodeFolding;
use khymics_passes::semantics::implicit_check_folding::ImplicitCheckFolding;
use khymics_passes::semantics::incoming_stack_argument::IncomingStackArgumentFolding;
use khymics_passes::semantics::inlined_accessors::IInlinedAccessorPolicy;
use khymics_passes::semantics::inlined_forwarder_folding::InlinedForwarderFolding;
use khymics_passes::semantics::inlined_getter_folding::InlinedGetterFolding;
use khymics_passes::semantics::inlined_setter_folding::InlinedSetterFolding;
use khymics_passes::semantics::integer_bits_folding::IntegerBitsFolding;
use khymics_passes::semantics::integer_stack_temporary_folding::IntegerStackTemporaryFolding;
use khymics_passes::semantics::integer_strength_folding::IntegerStrengthFolding;
use khymics_passes::semantics::integer_width_mask_folding::IntegerWidthMaskFolding;
use khymics_passes::semantics::interface_slot_phi_splitting::InterfaceSlotPhiSplitting;
use khymics_passes::semantics::iterator_state_machine_folding::IteratorStateMachineFolding;
use khymics_passes::semantics::joined_register_lane_folding::JoinedRegisterLaneFolding;
use khymics_passes::semantics::joined_wide_read_folding::JoinedWideReadFolding;
use khymics_passes::semantics::lambda_cache_cell_folding::LambdaCacheCellFolding;
use khymics_passes::semantics::lane_broadcast_folding::LaneBroadcastFolding;
use khymics_passes::semantics::lane_inserted_value_folding::{
    BooleanMaskFolding, BooleanShiftTyping, LaneBeyondValueFolding, LaneInsertedValueFolding,
};
use khymics_passes::semantics::lane_reversal_folding::LaneReversalFolding;
use khymics_passes::semantics::lane_splat_construction::LaneSplatConstruction;
use khymics_passes::semantics::lane_zero_local_narrowing::LaneZeroLocalNarrowing;
use khymics_passes::semantics::late_hfa_return_element_folding::LateHfaReturnElementFolding;
use khymics_passes::semantics::late_receiver_typing::LateReceiverTyping;
use khymics_passes::semantics::late_second_return_lane_folding::LateSecondReturnLaneFolding;
use khymics_passes::semantics::leftover_allocation_folding::LeftoverAllocationFolding;
use khymics_passes::semantics::leftover_site_choice::LeftoverSiteChoice;
use khymics_passes::semantics::local_type_solver::LocalTypeSolver;
use khymics_passes::semantics::local_type_unification::LocalTypeUnification;
use khymics_passes::semantics::loop_counter_sinking::LoopCounterSinking;
use khymics_passes::semantics::math_f_to_mathf_folding::MathFToMathfFolding;
use khymics_passes::semantics::mathf_approximately_folding::MathfApproximatelyFolding;
use khymics_passes::semantics::memory_access_hoisting::MemoryAccessHoisting;
use khymics_passes::semantics::metadata_slot_deref_folding::MetadataSlotDerefFolding;
use khymics_passes::semantics::method_info_call_folding::MethodInfoCallFolding;
use khymics_passes::semantics::mixed_width_lane_insert_splitting::MixedWidthLaneInsertSplitting;
use khymics_passes::semantics::modf_folding::ModfFolding;
use khymics_passes::semantics::moved_read_audit::MovedReadAudit;
use khymics_passes::semantics::native_array_element_folding::NativeArrayElementFolding;
use khymics_passes::semantics::native_callee_inlining::NativeCalleeInlining;
use khymics_passes::semantics::nested_value_field_folding::NestedValueFieldFolding;
use khymics_passes::semantics::null_guarded_copy_folding::NullGuardedCopyFolding;
use khymics_passes::semantics::origin_frame_read_landing::OriginFrameReadLanding;
use khymics_passes::semantics::origin_materialization::OriginMaterialization;
use khymics_passes::semantics::origin_outgoing_argument_landing::OriginOutgoingArgumentLanding;
use khymics_passes::semantics::origin_register_piece_landing::OriginRegisterPieceLanding;
use khymics_passes::semantics::origin_result_buffer_promotion::OriginResultBufferPromotion;
use khymics_passes::semantics::origin_spill_reload_landing::OriginSpillReloadLanding;
use khymics_passes::semantics::origin_stack_argument_landing::OriginStackArgumentLanding;
use khymics_passes::semantics::outlined_cleanup_folding::OutlinedCleanupFolding;
use khymics_passes::semantics::overwritten_init_sinking::OverwrittenInitSinking;
use khymics_passes::semantics::packed_constructor_argument_view::PackedConstructorArgumentView;
use khymics_passes::semantics::packed_lane_scalarization::PackedLaneScalarization;
use khymics_passes::semantics::padding_store_elimination::PaddingStoreElimination;
use khymics_passes::semantics::per_field_phi_reassembly::PerFieldPhiReassembly;
use khymics_passes::semantics::phi_address_load_splitting::PhiAddressLoadSplitting;
use khymics_passes::semantics::phi_address_use_splitting::PhiAddressUseSplitting;
use khymics_passes::semantics::piecewise_copy_folding::PiecewiseCopyFolding;
use khymics_passes::semantics::precise_access_folding::PreciseAccessFolding;
use khymics_passes::semantics::primitive_value_field_folding::PrimitiveValueFieldFolding;
use khymics_passes::semantics::pure_getter_cse_folding::PureGetterCseFolding;
use khymics_passes::semantics::quaternion_euler_folding::QuaternionEulerFolding;
use khymics_passes::semantics::quaternion_multiply_folding::QuaternionMultiplyFolding;
use khymics_passes::semantics::raw_value_reinterpretation_folding::RawValueReinterpretationFolding;
use khymics_passes::semantics::ray_get_point_folding::RayGetPointFolding;
use khymics_passes::semantics::reaching_call_return_typing::ReachingCallReturnTyping;
use khymics_passes::semantics::receiver_downcast_folding::ReceiverDowncastFolding;
use khymics_passes::semantics::redundant_field_copy_folding::RedundantFieldCopyFolding;
use khymics_passes::semantics::reference_local_retyping::ReferenceLocalRetyping;
use khymics_passes::semantics::register_halves_merging::RegisterHalvesMerging;
use khymics_passes::semantics::register_lane_return_field_folding::RegisterLaneReturnFieldFolding;
use khymics_passes::semantics::register_lane_store_folding::{
    RegisterLaneArgumentFolding, RegisterLaneStoreFolding,
};
use khymics_passes::semantics::register_lanes::RegisterLanes;
use khymics_passes::semantics::register_pair_phi_merging::RegisterPairPhiMerging;
use khymics_passes::semantics::register_value_construction_folding::RegisterValueConstructionFolding;
use khymics_passes::semantics::register_value_field_shift_folding::RegisterValueFieldShiftFolding;
use khymics_passes::semantics::register_value_local_typing::RegisterValueLocalTyping;
use khymics_passes::semantics::register_value_phi_typing::RegisterValuePhiTyping;
use khymics_passes::semantics::register_word_field_folding::RegisterWordFieldFolding;
use khymics_passes::semantics::residue_census::ResidueCensus;
use khymics_passes::semantics::resolved_call_web_splitting::ResolvedCallWebSplitting;
use khymics_passes::semantics::return_join_folding::ReturnJoinFolding;
use khymics_passes::semantics::rgctx_type_folding::RgctxTypeFolding;
use khymics_passes::semantics::runtime_helper_call_folding::RuntimeHelperCallFolding;
use khymics_passes::semantics::runtime_operations::{HelperAddressBindingTable, HelperIdentity};
use khymics_passes::semantics::runtime_structure_facts::IRuntimeStructureFacts;
use khymics_passes::semantics::runtime_structure_folding::RuntimeStructureFolding;
use khymics_passes::semantics::scalar_address_slot_folding::ScalarAddressSlotFolding;
use khymics_passes::semantics::scalar_slot_wide_spill_folding::ScalarSlotWideSpillFolding;
use khymics_passes::semantics::scalar_view_of_whole_value_folding::ScalarViewOfWholeValueFolding;
use khymics_passes::semantics::select_address_splitting::SelectAddressSplitting;
use khymics_passes::semantics::semantic_cfg::SemanticCfg;
use khymics_passes::semantics::semantic_def_use::SemanticDefUse;
use khymics_passes::semantics::semantic_dump;
use khymics_passes::semantics::semantic_lowerer::SemanticLowerer;
use khymics_passes::semantics::semantic_reachability::SemanticReachability;
use khymics_passes::semantics::semantic_resolvers::{
    AbiLayoutClassifier, IClosureMethodResolver, IConstantMemoryReader,
    IConstructorSignatureLookup, IDelegateSignatureLookup, IFieldInitializerData, IGotResolver,
    IInitOnlyFieldLookup, IInlinedGetterLookup, IInstanceFieldLookup, IInvokedCallPlanner,
    IMethodReturnTypeLookup, IOperationAddressResolver, ISemanticTypeModel, IStaticFieldLookup,
    ITrivialConstructorLookup, IUsageAddressLookup, IValueTypePartLookup, IVirtualDispatchResolver,
    InterfaceDispatchFacts, SemanticMethodModel, SemanticResolverSet,
};
use khymics_passes::semantics::semantic_value_stability::use_init_only_fields;
use khymics_passes::semantics::shadowed_store_narrowing::ShadowedStoreNarrowing;
use khymics_passes::semantics::shared_enum_placeholder_locals::SharedEnumPlaceholderLocals;
use khymics_passes::semantics::shared_generic_field_folding::SharedGenericFieldFolding;
use khymics_passes::semantics::shared_generic_return_folding::SharedGenericReturnFolding;
use khymics_passes::semantics::shared_generic_slot_folding::SharedGenericSlotFolding;
use khymics_passes::semantics::shared_generic_use_folding::SharedGenericUseFolding;
use khymics_passes::semantics::shifted_field_receiver_folding::ShiftedFieldReceiverFolding;
use khymics_passes::semantics::simd_byte_shuffle_folding::SimdByteShuffleFolding;
use khymics_passes::semantics::simd_ext_lane_folding::SimdExtLaneFolding;
use khymics_passes::semantics::simd_mask_test_folding::SimdMaskTestFolding;
use khymics_passes::semantics::sin_cos_folding::SinCosFolding;
use khymics_passes::semantics::sin_cos_out_pointer_lowering::SinCosOutPointerLowering;
use khymics_passes::semantics::single_lane_hfa_folding::SingleLaneHfaFolding;
use khymics_passes::semantics::single_use_field_forwarding::SingleUseFieldForwarding;
use khymics_passes::semantics::single_use_forward_substitution::SingleUseForwardSubstitution;
use khymics_passes::semantics::size_of_type_folding::SizeOfTypeFolding;
use khymics_passes::semantics::sole_lane_load_narrowing::SoleLaneLoadNarrowing;
use khymics_passes::semantics::spilled_this_forwarding::SpilledThisForwarding;
use khymics_passes::semantics::split_web_typing::SplitWebTyping;
use khymics_passes::semantics::stack_allocated_return_folding::StackAllocatedReturnFolding;
use khymics_passes::semantics::stack_argument_binding::StackArgumentBinding;
use khymics_passes::semantics::stack_by_ref_folding::StackByRefFolding;
use khymics_passes::semantics::stack_slot_forwarding::StackSlotForwarding;
use khymics_passes::semantics::stack_slot_interior_forwarding::StackSlotInteriorForwarding;
use khymics_passes::semantics::stack_value_type_ctor_folding::StackValueTypeCtorFolding;
use khymics_passes::semantics::store_demanded_bytes_folding::StoreDemandedBytesFolding;
use khymics_passes::semantics::straight_line_merge::StraightLineMerge;
use khymics_passes::semantics::string_constructor_folding::StringConstructorFolding;
use khymics_passes::semantics::subtype_load_narrowing::SubtypeLoadNarrowing;
use khymics_passes::semantics::sunk_call_splitting::SunkCallSplitting;
use khymics_passes::semantics::throw_free_block_edges::ThrowFreeBlockEdges;
use khymics_passes::semantics::type_handle_folding::TypeHandleFolding;
use khymics_passes::semantics::type_tested_tail_splitting::TypeTestedTailSplitting;
use khymics_passes::semantics::typed_tail_duplication::TypedTailDuplication;
use khymics_passes::semantics::unassigned_enclosing_this_folding::UnassignedEnclosingThisFolding;
use khymics_passes::semantics::unassigned_state_machine_field_folding::UnassignedStateMachineFieldFolding;
use khymics_passes::semantics::undefined_read_folding::UndefinedReadFolding;
use khymics_passes::semantics::unified_joint_solver::UnifiedJointSolver;
use khymics_passes::semantics::uniform_constant_locals::UniformConstantLocals;
use khymics_passes::semantics::unknown_load_folding::UnknownLoadFolding;
use khymics_passes::semantics::unknown_store_folding::UnknownStoreFolding;
use khymics_passes::semantics::unmanaged_pointer_typing::UnmanagedPointerTyping;
use khymics_passes::semantics::unread_value_local_stores::{
    FrameRootCopies, UnreadValueLocalStores,
};
use khymics_passes::semantics::upper_half_index_folding::UpperHalfIndexFolding;
use khymics_passes::semantics::value_box_folding::ValueBoxFolding;
use khymics_passes::semantics::value_context_constant_typing::ValueContextConstantTyping;
use khymics_passes::semantics::value_reinterpret_folding::ValueReinterpretFolding;
use khymics_passes::semantics::value_slot_web_splitting::ValueSlotWebSplitting;
use khymics_passes::semantics::value_type_address_receiver_folding::ValueTypeAddressReceiverFolding;
use khymics_passes::semantics::value_type_copy_folding::ValueTypeCopyFolding;
use khymics_passes::semantics::value_type_reconstruct_folding::ValueTypeReconstructFolding;
use khymics_passes::semantics::value_type_reinterpretation::ValueTypeReinterpretation;
use khymics_passes::semantics::vector_pair_load_splitting::VectorPairLoadSplitting;
use khymics_passes::semantics::vector3_arithmetic_folding::Vector3ArithmeticFolding;
use khymics_passes::semantics::vector3_dot_folding::Vector3DotFolding;
use khymics_passes::semantics::vector3_magnitude_folding::IMethodDeclarationLookup as MagnitudeMethodDeclarationLookup;
use khymics_passes::semantics::vector3_magnitude_folding::Vector3MagnitudeFolding;
use khymics_passes::semantics::vector3_normalized_folding::Vector3NormalizedFolding;
use khymics_passes::semantics::virtual_dispatch_folding::VirtualDispatchFolding;
use khymics_passes::semantics::void_call_result_folding::VoidCallResultFolding;
use khymics_passes::semantics::whole_value_read_retyping::WholeValueReadRetyping;
use khymics_passes::semantics::whole_value_zeroing::WholeValueZeroing;
use khymics_passes::semantics::wide_read_snapshot::WideReadSnapshot;
use khymics_passes::semantics::writeback_folding::{
    WritebackFolding, rebase_accesses as writeback_rebase_accesses,
};
use khymics_passes::structuring::control_flow_graph::ControlFlowGraph;
use khymics_passes::structuring::jump_table_switch_provider::JumpTableSwitchProvider;
use khymics_passes::structuring::local_web_splitting::LocalWebSplitting;
use khymics_passes::structuring::structuring_options::ISwitchStructureProvider;

use crate::pipeline::pipeline_contracts::{
    ISemanticAnalysisStage, MethodAnalysisRequest, PipelineError, PipelineResult,
};
use crate::pipeline::semantic_phase_runner::SemanticPhaseRunner;
use crate::pipeline::stage_hits::StageHits;

/// C# 的 `_fieldLookup as X` 视图集合（见模块头 NOTE(port)）。
#[derive(Clone, Default)]
pub struct SemanticFieldLookupViews {
    /// `_fieldLookup as IInlinedGetterLookup`
    pub getters: Option<Arc<dyn IInlinedGetterLookup>>,
    /// `_getters as IInlinedAccessorPolicy`（不可内联访问器策略面）
    pub accessor_policy: Option<Arc<dyn IInlinedAccessorPolicy>>,
    /// `_fieldLookup as IDelegateTypeLookup`（`DelegateFacts`）
    pub delegate_facts: Option<Arc<dyn IDelegateTypeLookup>>,
    /// `_fieldLookup as IInitOnlyFieldLookup`
    pub init_only: Option<Arc<dyn IInitOnlyFieldLookup>>,
    /// `_fieldLookup as IStaticFieldLookup`
    pub statics: Option<Arc<dyn IStaticFieldLookup>>,
    /// `_fieldLookup as IMethodReturnTypeLookup`
    pub method_returns: Option<Arc<dyn IMethodReturnTypeLookup>>,
    /// `_fieldLookup as IRuntimeStructureFacts`
    pub runtime_structure_facts: Option<Arc<dyn IRuntimeStructureFacts>>,
    /// `_fieldLookup as float_bit_pattern_folding::IMethodDeclarationLookup`
    pub method_declarations: Option<Arc<dyn FloatMethodDeclarationLookup + Send + Sync>>,
    /// `_fieldLookup as vector3_magnitude_folding::IMethodDeclarationLookup`
    pub magnitude_method_declarations: Option<Arc<dyn MagnitudeMethodDeclarationLookup>>,
    /// `_fieldLookup as IValueTypePartLookup`
    pub value_type_parts: Option<Arc<dyn IValueTypePartLookup>>,
    /// `_fieldLookup as IConstructorSignatureLookup`
    pub constructor_signatures: Option<Arc<dyn IConstructorSignatureLookup>>,
    /// `_fieldLookup as IUsageAddressLookup`
    pub usage_addresses: Option<Arc<dyn IUsageAddressLookup>>,
    /// `_fieldLookup as IFieldInitializerData`
    pub field_initializer_data: Option<Arc<dyn IFieldInitializerData>>,
    /// `_fieldLookup as ITrivialConstructorLookup`
    pub trivial_constructors: Option<Arc<dyn ITrivialConstructorLookup>>,
    /// `_fieldLookup as IInvokedCallPlanner`
    pub invoked_planner: Option<Arc<dyn IInvokedCallPlanner>>,
}

/// 源码里的表达式嵌套不会超过几十层（C# `MaxExpressionDepth`）。
const MAX_EXPRESSION_DEPTH: i32 = 1024;

/// `run_fixpoint` 的取消在 C# 是 `OperationCanceledException`（逐方法被兜住、
/// 记成「超过单方法时间预算」）。Rust 侧保持同一负载类型：取消时重新以
/// `CancellationError` 抛出，外层 `panic_pipeline_error` 收成 `PipelineError::Cancelled`。
trait UnwrapFixpoint {
    fn or_cancel_panic(self, stage: &str) -> SemanticMethod;
}

impl UnwrapFixpoint for PipelineResult<SemanticMethod> {
    fn or_cancel_panic(self, stage: &str) -> SemanticMethod {
        match self {
            Ok(method) => method,
            Err(PipelineError::Cancelled(reason)) => {
                std::panic::panic_any(match reason {
                    Some(reason) => {
                        khymics_core::model::CancellationError::CancelledWithReason(reason)
                    }
                    None => khymics_core::model::CancellationError::Cancelled,
                })
            }
            Err(error) => panic!("SemanticPhaseRunner::run_fixpoint failed ({stage}): {error}"),
        }
    }
}

/// `IL2CPP_TRACE_SPECIALIZE=1`（C# `SpecializeTraced`）。
fn specialize_traced() -> bool {
    khymics_passes::cached_env!("IL2CPP_TRACE_SPECIALIZE") == Some("1")
}

/// 评估用开关：`IL2CPP_ENGINES=off` 时跳过通用引擎（C# `EnginesEnabled`）。
fn engines_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("IL2CPP_ENGINES").ok().as_deref(),
            Some(v) if v.eq_ignore_ascii_case("off")
        )
    })
}

/// 二分用：`IL2CPP_ENGINE_SKIP=slot,solver,unify,access,frame`（C# `SkippedEngines`）。
fn skipped_engines() -> &'static HashSet<String> {
    static SKIPPED: OnceLock<HashSet<String>> = OnceLock::new();
    SKIPPED.get_or_init(|| {
        std::env::var("IL2CPP_ENGINE_SKIP")
            .unwrap_or_default()
            .split(',')
            .map(|part| part.trim().to_lowercase())
            .filter(|part| !part.is_empty())
            .collect()
    })
}

fn engine(name: &str) -> bool {
    engines_enabled() && !skipped_engines().contains(name)
}

fn env_var(name: &'static str) -> Option<String> {
    thread_local! {
        static CACHE: std::cell::RefCell<std::collections::HashMap<&'static str, Option<String>>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    CACHE.with(|cache| {
        if let Some(value) = cache.borrow().get(name) {
            return value.clone();
        }
        let value = std::env::var(name).ok().filter(|v| !v.is_empty());
        cache.borrow_mut().insert(name, value.clone());
        value
    })
}

fn env_flag(name: &'static str) -> bool {
    env_var(name).as_deref() == Some("1")
}

/// 趟间量一次表达式嵌套深度，超限抛错（C# `GuardExpressionDepth`）。
fn guard_expression_depth(stage: &str, method: &SemanticMethod) {
    let depth = SemanticExpressionWalk::max_depth(method);
    if depth > MAX_EXPRESSION_DEPTH {
        panic!("表达式嵌套深度失控：{stage} 之后最深 {depth} 层（上限 {MAX_EXPRESSION_DEPTH}）");
    }
}

/// 与 `LowerCore` 里 `Trace` 同格式的阶段 dump（C# `TraceStage`）。
fn trace_method_matches(label: &str) -> bool {
    match env_var("IL2CPP_TRACE_METHOD") {
        Some(only) => only
            .split(',')
            .any(|part| !part.is_empty() && label.contains(part)),
        None => true,
    }
}

fn trace_stage(name: &str, method: &SemanticMethod) {
    let Some(filter) = env_var("IL2CPP_TRACE_SEMANTIC") else {
        return;
    };
    let names: Vec<&str> = filter.split(',').filter(|part| !part.is_empty()).collect();
    if !names.contains(&"all") && !names.contains(&name) {
        return;
    }
    let label = format!(
        "{}::{}",
        method.method.declaring_type.name, method.method.name
    );
    if !trace_method_matches(&label) {
        return;
    }
    eprintln!("[semantic-dump {name} {label}]\n{}", semantic_dump::render(method));
}

/// 默认语义分析阶段（C# `DefaultSemanticAnalysisStage`）。
pub struct DefaultSemanticAnalysisStage {
    lowerer: SemanticLowerer,
    resolvers: SemanticResolverSet,
    helper_bindings: Option<HelperAddressBindingTable>,
    abi: Option<Arc<dyn AbiLayoutClassifier>>,
    constants: Option<Arc<dyn IConstantMemoryReader>>,
    dispatch_resolver: Option<Arc<dyn IVirtualDispatchResolver>>,
    field_lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    views: SemanticFieldLookupViews,
    closures: Option<Arc<dyn IClosureMethodResolver>>,
    delegate_signatures: Option<Arc<dyn IDelegateSignatureLookup>>,
    jump_tables: Option<JumpTableRegistry>,
    callees: Option<Arc<dyn ICalleeOutliningFacts>>,
    /// 某个地址上的小原生函数的直线体（C# `NativeBodies`，init 面）。
    pub native_bodies: Option<Arc<dyn Fn(u64) -> Option<Vec<DecodedInstruction>> + Send + Sync>>,
    /// 某个地址上的原生函数带控制流的体（C# `NativeFlows`，init 面）。
    pub native_flows: Option<Arc<dyn Fn(u64) -> Option<NativeFlow> + Send + Sync>>,
    /// 类形状镜像的懒构建（C# `_classImage` + `_classImageLock` 双重检查锁）。
    /// 锁只护住建表/取 Arc，规划期间不持锁（并行 worker 不再串行、也不会在重入时自锁）。
    class_image: Mutex<Option<Option<Arc<RuntimeClassImage>>>>,
}

/// 接口派发布局位移的静态字段视图（C# 同一个 `FactDbSemanticAdapters` 对象上的
/// `InterfaceOffsetsCountDisplacement` / `InterfaceOffsetsDisplacement` /
/// `VtableDisplacement`，取自 `_runtimeLayout.InterfaceDispatch`）。
/// Rust 适配器的 `IStaticFieldLookup` 实现没有这三个 getter（走 trait 默认 `None`），
/// `InterfaceLookupFastPathFolding` 读不到位移就整趟不做、快路径搜索留成原始
/// `load.unknown` 循环。会话装配的同一份画像布局经派发解析器的 `dispatch_layout()`
/// 到这里补齐，与 `VirtualDispatchFolding` 用的事实同源。
struct InterfaceLayoutStatics {
    inner: Option<Arc<dyn IStaticFieldLookup>>,
    layout: Option<InterfaceDispatchFacts>,
}

impl InterfaceLayoutStatics {
    fn new(
        inner: Option<Arc<dyn IStaticFieldLookup>>,
        layout: Option<InterfaceDispatchFacts>,
    ) -> Self {
        Self { inner, layout }
    }
}

impl IStaticFieldLookup for InterfaceLayoutStatics {
    fn find_static_field(
        &self,
        owner: &TypeKey,
        offset: i64,
    ) -> Option<khymics_passes::semantics::semantic_resolvers::InstanceFieldBinding> {
        self.inner
            .as_ref()
            .and_then(|statics| statics.find_static_field(owner, offset))
    }

    fn static_fields_displacement(&self) -> Option<i64> {
        self.inner
            .as_ref()
            .and_then(|statics| statics.static_fields_displacement())
    }

    fn interface_offsets_count_displacement(&self) -> Option<i64> {
        self.layout
            .map(|layout| layout.interface_offsets_count)
            .or_else(|| {
                self.inner
                    .as_ref()
                    .and_then(|statics| statics.interface_offsets_count_displacement())
            })
    }

    fn interface_offsets_displacement(&self) -> Option<i64> {
        self.layout
            .map(|layout| layout.interface_offsets)
            .or_else(|| {
                self.inner
                    .as_ref()
                    .and_then(|statics| statics.interface_offsets_displacement())
            })
    }

    fn vtable_displacement(&self) -> Option<i64> {
        self.layout.map(|layout| layout.vtable).or_else(|| {
            self.inner
                .as_ref()
                .and_then(|statics| statics.vtable_displacement())
        })
    }
}

pub(crate) static C_PIPE_ORIGIN_TYPES: khymics_core::prof::Counter = khymics_core::prof::Counter::new("pipe.origin_types_for");
pub(crate) static C_PIPE_ENTER_ORIGINS: khymics_core::prof::Counter = khymics_core::prof::Counter::new("pipe.enter_origins");
pub(crate) static C_PIPE_SPEC_PLAN: khymics_core::prof::Counter = khymics_core::prof::Counter::new("pipe.spec_plan");
static C_PIPE_LOWER_STAGE: khymics_core::prof::Counter = khymics_core::prof::Counter::new("pipe.lower_stage");

impl DefaultSemanticAnalysisStage {
    /// C# 主构造函数（primary constructor）：`typeModel` 必填，其余可空。
    /// `views` 收 C# 里对 `_fieldLookup` 的各路 cast 视图（见模块头）。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        type_model: Arc<dyn ISemanticTypeModel>,
        resolvers: Option<SemanticResolverSet>,
        helper_bindings: Option<HelperAddressBindingTable>,
        dispatch_resolver: Option<Arc<dyn IVirtualDispatchResolver>>,
        field_lookup: Option<Arc<dyn IInstanceFieldLookup>>,
        closures: Option<Arc<dyn IClosureMethodResolver>>,
        delegate_signatures: Option<Arc<dyn IDelegateSignatureLookup>>,
        jump_tables: Option<JumpTableRegistry>,
        callees: Option<Arc<dyn ICalleeOutliningFacts>>,
        views: SemanticFieldLookupViews,
    ) -> Self {
        let resolvers = resolvers.unwrap_or_default();
        // C#: `_abi = resolvers?.Abi ?? fieldLookup as IAbiLayoutClassifier`；
        // `IInstanceFieldLookup: AbiLayoutClassifier` 是 Rust 超 trait，视图即同对象。
        let abi = resolvers.abi.clone().or_else(|| {
            field_lookup
                .clone()
                .map(|lookup| lookup as Arc<dyn AbiLayoutClassifier>)
        });
        let constants = resolvers.constants.clone();
        let lowerer = SemanticLowerer::new(
            type_model,
            Some(resolvers.clone()),
            helper_bindings.clone(),
            jump_tables.clone(),
        );
        Self {
            lowerer,
            resolvers,
            helper_bindings,
            abi,
            constants,
            dispatch_resolver,
            field_lookup,
            views,
            closures,
            delegate_signatures,
            jump_tables,
            callees,
            native_bodies: None,
            native_flows: None,
            class_image: Mutex::new(None),
        }
    }

    /// 只带 C# 运行点常用的三件套（`new DefaultSemanticAnalysisStage(
    /// typeModel, resolvers, helperBindings)`，见 LayeredBenchmarkRunner.cs:258）。
    pub fn with_primary(
        type_model: Arc<dyn ISemanticTypeModel>,
        resolvers: Option<SemanticResolverSet>,
        helper_bindings: Option<HelperAddressBindingTable>,
    ) -> Self {
        Self::new(
            type_model,
            resolvers,
            helper_bindings,
            None,
            None,
            None,
            None,
            None,
            None,
            SemanticFieldLookupViews::default(),
        )
    }

    /// 委托类型的元数据事实（C# `DelegateFacts`）。
    pub fn delegate_facts(&self) -> Option<Arc<dyn IDelegateTypeLookup>> {
        self.views.delegate_facts.clone()
    }

    fn fields(&self) -> Option<&dyn IInstanceFieldLookup> {
        self.field_lookup.as_deref()
    }

    fn fields_arc(&self) -> Option<Arc<dyn IInstanceFieldLookup>> {
        self.field_lookup.clone()
    }

    fn statics(&self) -> Option<&dyn IStaticFieldLookup> {
        if let Some(statics) = &self.views.statics {
            return Some(statics.as_ref());
        }
        self.resolvers
            .static_fields
            .as_ref()
            .map(|arc| arc.as_ref())
    }

    fn statics_arc(&self) -> Option<Arc<dyn IStaticFieldLookup>> {
        self.views
            .statics
            .clone()
            .or_else(|| self.resolvers.static_fields.clone())
    }

    fn static_fields_displacement(&self) -> Option<i64> {
        self.statics()
            .and_then(|statics| statics.static_fields_displacement())
    }

    fn method_returns(&self) -> Option<&dyn IMethodReturnTypeLookup> {
        if let Some(returns) = &self.views.method_returns {
            return Some(returns.as_ref());
        }
        self.resolvers
            .method_returns
            .as_ref()
            .map(|arc| arc.as_ref())
    }

    fn runtime_facts(&self) -> Option<&dyn IRuntimeStructureFacts> {
        if let Some(facts) = &self.views.runtime_structure_facts {
            return Some(facts.as_ref());
        }
        self.resolvers
            .runtime_structure_facts
            .as_ref()
            .map(|arc| arc.as_ref())
    }

    fn runtime_facts_arc(&self) -> Option<Arc<dyn IRuntimeStructureFacts>> {
        self.views
            .runtime_structure_facts
            .clone()
            .or_else(|| self.resolvers.runtime_structure_facts.clone())
    }

    fn abi_ref(&self) -> Option<&dyn AbiLayoutClassifier> {
        self.abi.as_deref()
    }

    fn constants_ref(&self) -> Option<&dyn IConstantMemoryReader> {
        self.constants.as_deref()
    }

    fn constants_arc(&self) -> Option<Arc<dyn IConstantMemoryReader>> {
        self.constants.clone()
    }

    fn named(
        &self,
    ) -> Option<&dyn khymics_passes::semantics::semantic_resolvers::INamedMethodResolver> {
        self.dispatch_resolver
            .as_ref()
            .and_then(|resolver| resolver.named_resolver())
    }

    fn dispatch_ref(&self) -> Option<&dyn IVirtualDispatchResolver> {
        self.dispatch_resolver.as_deref()
    }

    fn closures_ref(&self) -> Option<&dyn IClosureMethodResolver> {
        self.closures.as_deref()
    }

    fn delegate_signatures_ref(&self) -> Option<&dyn IDelegateSignatureLookup> {
        self.delegate_signatures.as_deref()
    }

    fn callees_ref(&self) -> Option<&dyn ICalleeOutliningFacts> {
        self.callees.as_deref()
    }

    fn getters_ref(&self) -> Option<&dyn IInlinedGetterLookup> {
        self.views.getters.as_deref()
    }

    fn accessor_policy_ref(&self) -> Option<&dyn IInlinedAccessorPolicy> {
        self.views.accessor_policy.as_deref()
    }

    fn method_declarations_ref(&self) -> Option<&dyn FloatMethodDeclarationLookup> {
        self.views
            .method_declarations
            .as_ref()
            .map(|arc| arc.as_ref() as &dyn FloatMethodDeclarationLookup)
    }

    fn method_declarations_send(
        &self,
    ) -> Option<&(dyn FloatMethodDeclarationLookup + Send + Sync)> {
        self.views
            .method_declarations
            .as_ref()
            .map(|arc| arc.as_ref())
    }

    fn magnitude_declarations_ref(&self) -> Option<&dyn MagnitudeMethodDeclarationLookup> {
        self.views
            .magnitude_method_declarations
            .as_ref()
            .map(|arc| arc.as_ref())
    }

    fn value_type_parts_ref(&self) -> Option<&dyn IValueTypePartLookup> {
        self.views.value_type_parts.as_deref()
    }

    fn constructor_signatures_ref(&self) -> Option<&dyn IConstructorSignatureLookup> {
        self.views.constructor_signatures.as_deref()
    }

    fn usage_addresses_ref(&self) -> Option<&dyn IUsageAddressLookup> {
        self.views.usage_addresses.as_deref()
    }

    fn field_initializer_data_ref(&self) -> Option<&dyn IFieldInitializerData> {
        self.views.field_initializer_data.as_deref()
    }

    fn trivial_constructors_ref(&self) -> Option<&dyn ITrivialConstructorLookup> {
        self.views.trivial_constructors.as_deref()
    }

    /// C# `ThrowIfCancellationRequested`（见模块头取消注）：取消以
    /// `CancellationError` 抛出，外层按方法收成 `PipelineError::Cancelled`。
    fn check_cancelled(cancellation_token: &CancellationToken) {
        if let Err(error) = cancellation_token.throw_if_cancellation_requested() {
            std::panic::panic_any(error);
        }
    }

    /// 这次调用的被调方是按地址认定的运行时 helper 时的身份（C# `HelperOf`）；
    /// 自由形（own 捕获件）供 `OriginTypes` 的 `'static` 闭包装配（见 `origin_types_for`）。
    fn helper_of_with(
        bindings: &HelperAddressBindingTable,
        addresses: Option<&Arc<dyn IOperationAddressResolver>>,
        got: Option<&Arc<dyn IGotResolver>>,
        ssa: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<HelperIdentity> {
        if let Some(address) = addresses
            .and_then(|resolver| resolver.resolve_address(ssa, operation))
            .filter(|fact| fact.can_rewrite())
            && let Some((direct, _)) = bindings.try_get_fact(address.value)
        {
            return Some(direct);
        }
        let target = got
            .and_then(|resolver| resolver.resolve_got(ssa, operation))
            .filter(|fact| fact.can_rewrite())
            .and_then(|fact| fact.value.target_address)?;
        bindings.try_get_fact(target).map(|(imported, _)| imported)
    }

    /// 方法的签名模型（C# `Describe`）。
    fn describe(&self, ssa: &SsaMethod) -> SemanticMethodModel {
        FullySharedGenericAbi::with_private_return_buffer(ssa, self.lowerer.describe(ssa))
    }

    /// 根的定性（C# `OriginTypesFor`）。没有布局查询时为空。
    fn origin_types_for(&self, ssa: &SsaMethod, facts: &OriginFacts) -> Option<OriginTypes> {
        C_PIPE_ORIGIN_TYPES.time(|| self.origin_types_for_inner(ssa, facts))
    }

    fn origin_types_for_inner(&self, ssa: &SsaMethod, facts: &OriginFacts) -> Option<OriginTypes> {
        let lookup = self.field_lookup.clone()?;
        let imported_symbols = self.resolvers.imported_symbols.clone();
        let import_of = imported_symbols.map(|imported| {
            Arc::new(move |operation: &SsaOperation| {
                CallSlots::direct_target(operation).and_then(|target| imported.try_get_name(target))
            }) as Arc<dyn Fn(&SsaOperation) -> Option<Arc<str>>>
        });
        let storage_lookup = lookup.clone();
        let storage_pointer_size = self.pointer_size();
        let storage_size_of = Arc::new(move |ty: &TypeKey| {
            shape_of_with_lookup(storage_lookup.as_ref(), ty, storage_pointer_size).and_then(
                |shape| {
                    if shape.is_array || !shape.is_value_type {
                        Some(8)
                    } else if let Some(size) = shape.value_size {
                        Some(size)
                    } else {
                        None
                    }
                },
            )
        }) as Arc<dyn Fn(&TypeKey) -> Option<i32>>;
        let dispatch_for_virtual = self.dispatch_resolver.clone();
        let planner_for_virtual = self.views.invoked_planner.clone();
        let virtual_method_at = dispatch_for_virtual.map(|dispatch| {
            Arc::new(move |ty: &TypeKey, slot: i32| {
                let slotted = dispatch
                    .resolve_virtual_method_along_chain(ty, slot)?
                    .method;
                Some(match &planner_for_virtual {
                    Some(planner) => planner.instantiate_on(ty, &slotted),
                    None => slotted,
                })
            }) as Arc<dyn Fn(&TypeKey, i32) -> Option<MethodKey>>
        });
        let dispatch_for_interface = self.dispatch_resolver.clone();
        let interface_method_at = dispatch_for_interface.map(|dispatch| {
            Arc::new(move |ty: &TypeKey, slot: i32| {
                let declared = dispatch
                    .resolve_interface_method_typed(ty, slot)
                    .or_else(|| dispatch.resolve_interface_method(&ty.full_name(), slot))?
                    .method;
                if declared.declaring_type.generic_arguments.is_empty()
                    && !ty.generic_arguments.is_empty()
                {
                    let mut rebound = declared.clone();
                    rebound.declaring_type = ty.clone();
                    Some(rebound)
                } else {
                    Some(declared)
                }
            }) as Arc<dyn Fn(&TypeKey, i32) -> Option<MethodKey>>
        });
        let reference_lookup = lookup.clone();
        let reference_pointer_size = self.pointer_size();
        let reference_shape_of = Arc::new(move |ty: &TypeKey| {
            shape_of_with_lookup(reference_lookup.as_ref(), ty, reference_pointer_size)
                .map(|shape| !shape.is_value_type)
        }) as Arc<dyn Fn(&TypeKey) -> Option<bool>>;
        let helper_of = self.helper_bindings.clone().map(|bindings| {
            let addresses = self.resolvers.addresses.clone();
            let got = self.resolvers.got.clone();
            let ssa_owned = facts.method_arc();
            Arc::new(move |operation: &SsaOperation| {
                Self::helper_of_with(
                    &bindings,
                    addresses.as_ref(),
                    got.as_ref(),
                    &ssa_owned,
                    operation,
                )
            }) as Arc<dyn Fn(&SsaOperation) -> Option<HelperIdentity>>
        });
        Some(OriginTypes::new(
            facts.clone_for_frame(),
            self.describe(ssa),
            lookup,
            self.resolvers.calls.clone(),
            self.resolvers.metadata_usages.clone(),
            self.runtime_facts_arc(),
            self.abi.clone(),
            self.resolvers.entry_uses.clone(),
            helper_of,
            import_of,
            Some(storage_size_of),
            virtual_method_at,
            self.resolvers.entry_stack_arguments.clone(),
            interface_method_at,
            Some(reference_shape_of),
        ))
    }

    /// 进入这份 SSA 的来源环境（C# `EnterOrigins`）。
    fn enter_origins<'a>(
        &self,
        ssa: &'a SsaMethod,
        state: Option<&'a mut MethodOriginState>,
    ) -> OriginScopeExit {
        C_PIPE_ENTER_ORIGINS.time(|| self.enter_origins_inner(ssa, state))
    }

    fn enter_origins_inner<'a>(
        &self,
        ssa: &'a SsaMethod,
        state: Option<&'a mut MethodOriginState>,
    ) -> OriginScopeExit {
        match state {
            None => OriginScope::enter_method_with(ssa, |facts| self.origin_types_for(ssa, facts)),
            Some(state) => {
                let (facts, types) = {
                    let (facts, types) =
                        state.for_method(ssa, |facts| self.origin_types_for(ssa, facts));
                    (facts.clone_for_frame(), types.cloned())
                };
                OriginScope::enter_facts(facts, types)
            }
        }
    }

    /// 这份 SSA 里有没有被编译器合并掉的尾巴要拆（C# `PlanUnmerge`）。
    pub fn plan_unmerge(
        &self,
        ssa: &SsaMethod,
        instruction_budget: i32,
        block_budget: i32,
        state: Option<&mut MethodOriginState>,
    ) -> Option<TailUnmergePlan> {
        let _origins = self.enter_origins(ssa, state);
        match (OriginScope::current(), OriginScope::current_types()) {
            (Some(facts), Some(types)) => {
                StaticJoinPlanner::plan(&facts, &types, instruction_budget, block_budget)
            }
            _ => None,
        }
    }

    /// 类 `owner` 第 `index` 个字段在这份方法体实例化里的位移（C# `FieldOffsetOf`）。
    // 自由形（own 捕获件）供 `SpecializationModel::field_offset` 的 `'static` 闭包装配。
    fn field_offset_of_with(
        lookup: &dyn IInstanceFieldLookup,
        runtime_facts: Option<&dyn IRuntimeStructureFacts>,
        pointer_size: i64,
        declaring_type: &TypeKey,
        owner: &TypeKey,
        index: i32,
    ) -> Option<i64> {
        let context = Some(declaring_type);
        if let Some(shape) = shape_of_with_lookup(lookup, owner, pointer_size)
            && shape.is_value_type
        {
            let member = lookup.find_class_field_by_index(owner, index, context)?;
            let header = runtime_facts
                .and_then(|facts| facts.runtime_layout())
                .and_then(|layout| layout.object_header_size)
                .filter(|header| *header > 0)?;
            let fields = lookup.value_type_instance_fields(owner, context)?;
            if fields.is_empty() {
                return None;
            }
            let only = fields
                .iter()
                .filter(|candidate| candidate.key.name == member.key.name)
                .collect::<Vec<_>>();
            if only.len() != 1 {
                return None;
            }
            let found = lookup.find_instance_field(owner, only[0].offset as i64, context)?;
            return if found.key.name == member.key.name {
                Some(only[0].offset as i64 + header)
            } else {
                None
            };
        }
        if !matches!(shape_of_with_lookup(lookup, owner, pointer_size), Some(shape) if !shape.is_value_type)
        {
            return None;
        }
        let binding = lookup.find_class_field_by_index(owner, index, context)?;
        let offset = lookup.instance_field_offset_for(owner, &binding.key, context)?;
        if offset <= 0 {
            return None;
        }
        let back = lookup.find_instance_field(owner, offset, context)?;
        if back.key.name != binding.key.name {
            return None;
        }
        Some(offset)
    }

    /// 方法经隐藏缓冲返回、而返回类型按标准约定是寄存器指针时的方案（C# `ReturnBufferPlanOf`）。
    fn return_buffer_plan_of(&self, ssa: &SsaMethod) -> Option<ReturnBufferPlan> {
        let entry = ssa.entry_address?;
        let model = self.describe(ssa);
        let buffer = model.shared_generic_return_value?;
        if model.shared_generic_return_stack_offset.is_some() {
            return None;
        }
        let value = ssa.values.get(&buffer)?;
        let bytes = value.variable.as_bytes();
        if bytes.len() != 2 || bytes[0] != b'x' || !(b'0'..=b'7').contains(&bytes[1]) {
            return None;
        }
        let returned = match &model.return_type {
            TypeConstraint::ManagedReference { ty: Some(ty), .. } => Some(ty.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        }?;
        match self.shape_of(&returned) {
            Some(shape) if !shape.is_value_type => Some(ReturnBufferPlan {
                entry,
                register: (bytes[1] - b'0') as i32,
                pieces: vec![RegisterPiece::new(0, 0, 8)],
            }),
            _ => None,
        }
    }

    /// 运行时结构的指针宽（C# 数组元素宽回退：`PointerSize ?? 8`）。
    fn pointer_size(&self) -> i64 {
        self.runtime_facts()
            .and_then(|facts| facts.runtime_layout())
            .map(|layout| layout.pointer_size)
            .unwrap_or(8)
    }

    /// 一个类型在这份方法体里的形状（C# `ShapeOf`）。
    fn shape_of(&self, ty: &TypeKey) -> Option<ClassShape> {
        let lookup = self.fields()?;
        shape_of_with_lookup(lookup, ty, self.pointer_size())
    }

    /// 这份 SSA 里按运行时类形状能定下来的指令（C# `PlanSpecialization`）。
    pub fn plan_specialization(
        &self,
        ssa: &SsaMethod,
        address_of: &dyn Fn(&SsaOperation) -> Option<u64>,
        specialized: bool,
        state: Option<&mut MethodOriginState>,
        cell_register: i32,
        unsettled: Option<&mut IndexSet<u64>>,
        kept_in_memory: Option<&IndexSet<u64>>,
    ) -> IndexMap<u64, InstructionSubstitution> {
        let image = {
            let mut image_guard = self
                .class_image
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if image_guard.is_none() {
                let layout = self
                    .runtime_facts()
                    .and_then(|facts| facts.runtime_layout());
                *image_guard = Some(
                    RuntimeClassImage::create(layout.as_deref()).map(Arc::new),
                );
            }
            image_guard.as_ref().and_then(|image| image.clone())
        };
        let Some(image) = image else {
            return IndexMap::default();
        };
        let profile_spec = khymics_passes::cached_env!("IL2CPP_SPEC_TIME") == Some("1");
        let spec_started = std::time::Instant::now();
        let _origins = self.enter_origins(ssa, state);
        let origins_ms = spec_started.elapsed().as_millis();
        if profile_spec {
            eprintln!(
                "[spec-origins] {}::{} {}ms",
                ssa.method.declaring_type.name, ssa.method.name, origins_ms
            );
        }
        let (Some(facts), Some(types)) = (OriginScope::current(), OriginScope::current_types())
        else {
            return IndexMap::default();
        };
        let trace: Option<&dyn Fn(&str)> = if specialize_traced() {
            Some(&|line: &str| {
                eprintln!("[specialize] {}: {line}", ssa.method.name);
            })
        } else {
            None
        };
        let native_flow = self.native_flows.clone().map(|flows| {
            let bindings = self.helper_bindings.clone();
            Arc::new(move |target: u64| {
                if bindings
                    .as_ref()
                    .is_some_and(|table| !table.get_bindings(target).is_empty())
                {
                    None
                } else {
                    flows(target)
                }
            }) as Arc<dyn Fn(u64) -> Option<NativeFlow>>
        });
        let model = SpecializationModel {
            field_offset: self.fields_arc().map(|lookup| {
                let runtime_facts = self.runtime_facts_arc();
                let pointer_size = self.pointer_size();
                let declaring_type = ssa.method.declaring_type.clone();
                Arc::new(move |owner: &TypeKey, index: i32| {
                    Self::field_offset_of_with(
                        lookup.as_ref(),
                        runtime_facts.as_deref(),
                        pointer_size,
                        &declaring_type,
                        owner,
                        index,
                    )
                }) as Arc<dyn Fn(&TypeKey, i32) -> Option<i64>>
            }),
            native_body: self
                .native_bodies
                .clone()
                .map(|body| body as Arc<dyn Fn(u64) -> Option<Vec<DecodedInstruction>>>),
            returns: self.return_buffer_plan_of(ssa),
            invoked_call: self.views.invoked_planner.clone().map(|planner| {
                Arc::new(move |method: &MethodKey, via_virtual_slot: bool| {
                    planner.plan_invoked_call(method, via_virtual_slot)
                })
                    as Arc<
                        dyn Fn(
                            &MethodKey,
                            bool,
                        ) -> Option<
                            khymics_frontend::disasm::instruction_substitution::InvokedCallLayout,
                        >,
                    >
            }),
            native_flow,
        };
        let plan_started = std::time::Instant::now();
        // 形状只取决于类型：一轮规划里每个类型只查一次（原先每个访存点都重查
        // `is_value_type` / `unboxed_instance_size`，是 seeds 阶段的主要开销）。
        let shape_cache: std::cell::RefCell<HashMap<TypeKey, Option<ClassShape>>> =
            std::cell::RefCell::new(HashMap::new());
        let shape_misses = std::cell::Cell::new(0u64);
        let shape_ms = std::cell::Cell::new(0u128);
        let shape_of_cached = |ty: &TypeKey| -> Option<ClassShape> {
            if let Some(cached) = shape_cache.borrow().get(ty) {
                return *cached;
            }
            let started = std::time::Instant::now();
            let shape = self.shape_of(ty);
            shape_misses.set(shape_misses.get() + 1);
            shape_ms.set(shape_ms.get() + started.elapsed().as_millis());
            shape_cache.borrow_mut().insert(ty.clone(), shape);
            shape
        };
        let result = C_PIPE_SPEC_PLAN.time(|| {
            RuntimeSpecializer::plan(
                &facts,
                &types,
                image.as_ref(),
                &shape_of_cached,
                address_of,
                specialized,
                trace,
                Some(&model),
                cell_register,
                unsettled,
                kept_in_memory,
            )
        });
        if profile_spec {
            eprintln!(
                "[spec-time] {}::{} origins={}ms plan={}ms shapes={}/{}ms",
                ssa.method.declaring_type.name,
                ssa.method.name,
                origins_ms,
                plan_started.elapsed().as_millis(),
                shape_misses.get(),
                shape_ms.get()
            );
        }
        result
    }
}

/// C# `ShapeOf` 的无状态面：只依赖字段查询（`storage_size_of` /
/// `reference_shape_of` 闭包需要它跨出 `&self` 生命周期）。
fn shape_of_with_lookup(
    lookup: &dyn IInstanceFieldLookup,
    ty: &TypeKey,
    pointer_size: i64,
) -> Option<ClassShape> {
    let rank = ManagedArrayType::rank_of_name(&ty.name);
    if rank >= 1 {
        let suffix = ManagedArrayType::rank_suffix(rank);
        let element_name = ty.name.strip_suffix(&suffix)?;
        let mut element = ty.clone();
        element.name = Arc::from(element_name);
        return Some(match shape_of_with_lookup(lookup, &element, pointer_size) {
            Some(shape) if !shape.is_value_type => ClassShape {
                is_value_type: false,
                value_size: None,
                is_array: true,
                element_size: Some(pointer_size as i32),
                array_rank: Some(rank),
                is_enum: Some(false),
                is_nullable: Some(false),
                is_by_ref_like: Some(false),
                is_generic_definition: Some(false),
                has_inline_array: None,
            },
            Some(shape) if shape.is_value_type => ClassShape {
                is_value_type: false,
                value_size: None,
                is_array: true,
                element_size: shape.value_size,
                array_rank: Some(rank),
                is_enum: Some(false),
                is_nullable: Some(false),
                is_by_ref_like: Some(false),
                is_generic_definition: Some(false),
                has_inline_array: None,
            },
            _ => ClassShape {
                is_value_type: false,
                value_size: None,
                is_array: true,
                element_size: None,
                array_rank: Some(rank),
                is_enum: Some(false),
                is_nullable: Some(false),
                is_by_ref_like: Some(false),
                is_generic_definition: Some(false),
                has_inline_array: None,
            },
        });
    }
    if ty.name.contains(STRUCT_TYPE_NAME) || ty.name.contains(STRUCT_TYPEDEF_NAME) {
        return None;
    }
    if FullySharedGenericAbi::contains_marker(Some(&ty.name)) && ty.generic_arguments.is_empty() {
        return Some(ClassShape {
            is_value_type: false,
            value_size: None,
            is_array: false,
            element_size: None,
            array_rank: None,
            is_enum: Some(false),
            is_nullable: Some(false),
            is_by_ref_like: Some(false),
            is_generic_definition: Some(false),
            has_inline_array: None,
        });
    }
    // 具体类型（含这份实例体的实参、布局随 T 变的泛型值类型大小按引用实例化量）。
    if let Some(is_value) = lookup.is_value_type(ty, None) {
        let is_generic_definition = ty.name.contains('`') && ty.generic_arguments.is_empty();
        if !is_value {
            return Some(ClassShape {
                is_value_type: false,
                value_size: None,
                is_array: false,
                element_size: None,
                array_rank: None,
                is_enum: None,
                is_nullable: None,
                is_by_ref_like: None,
                is_generic_definition: Some(is_generic_definition),
                has_inline_array: None,
            });
        }
        let is_nullable = ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Nullable`1";
        // NOTE(port): C# 这里对 FactDbSemanticAdapters 做 `is` 降级取
        // IsEnumValue / IsByRefLike / HasInlineArray。IsByRefLike 有 trait 面；
        // 另两者见模块头 seam（恒 None）。
        let is_by_ref_like = lookup.is_by_ref_like(ty);
        return Some(ClassShape {
            is_value_type: true,
            value_size: lookup.unboxed_instance_size(ty, None),
            is_array: false,
            element_size: None,
            array_rank: None,
            is_enum: None,
            is_nullable: Some(is_nullable),
            is_by_ref_like,
            is_generic_definition: Some(is_generic_definition),
            has_inline_array: None,
        });
    }
    if FactDbSemanticAdapters::is_bare_type_parameter(ty) && !lookup.has_value_type_constraint(ty) {
        return Some(ClassShape {
            is_value_type: false,
            value_size: None,
            is_array: false,
            element_size: None,
            array_rank: None,
            is_enum: Some(false),
            is_nullable: Some(false),
            is_by_ref_like: Some(false),
            is_generic_definition: Some(false),
            has_inline_array: None,
        });
    }
    None
}

/// `LowerCore` 里局部 `Trace` 的状态（C# 本地函数捕获的那些变量）。
struct LowerTrace {
    address: u64,
    clock: Instant,
    trace: bool,
    traced_local: Option<i32>,
    dump_stages: Option<HashSet<String>>,
    trace_def_use: bool,
    moved_reads: Option<MovedReadAudit>,
    call_signature: Option<String>,
    last_signatures: HashMap<String, String>,
    undefined_before: Option<indexmap::IndexSet<i32>>,
    rendered_before: Option<String>,
    latest: Option<SemanticMethod>,
}

impl LowerTrace {
    /// C# `Trace(name, current = null)` 的本地函数本体。
    fn trace(
        &mut self,
        name: &str,
        current: Option<&SemanticMethod>,
        cancellation_token: &CancellationToken,
    ) {
        khymics_core::model::activity::update("semantic", name);
        // 每趟之后看一眼取消令牌：导出给单个方法设了时间预算，几千语句的病态
        // 方法要在趟间停下来。取消以 `CancellationError` 抛出（C# 的
        // `OperationCanceledException`），外层 `panic_pipeline_error` 收成
        // `PipelineError::Cancelled`，否则预算形同虚设（只查不抛）。
        if let Err(error) = cancellation_token.throw_if_cancellation_requested() {
            std::panic::panic_any(error);
        }
        if let (Some(filter), Some(current)) = (&self.call_signature, current) {
            let mut index = 0usize;
            for node in current
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .flat_map(SemanticExpressionWalk::all_statement)
            {
                let parameter_types: &[TypeConstraint] = match &node.kind {
                    SemanticExpressionKind::Call {
                        parameter_types, ..
                    } => parameter_types,
                    SemanticExpressionKind::NewObject {
                        parameter_types, ..
                    } => parameter_types,
                    _ => continue,
                };
                let text = semantic_dump::expression(&node);
                if !text.contains(filter.as_str()) {
                    continue;
                }
                let signature = if parameter_types.is_empty() {
                    //（无形参类型）
                    "\u{FF08}\u{65E0}\u{5F62}\u{53C2}\u{7C7B}\u{578B}\u{FF09}".to_string()
                } else {
                    parameter_types
                        .iter()
                        .map(semantic_dump::type_name)
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let key = format!("#{index}");
                index += 1;
                if self.last_signatures.get(&key) != Some(&signature) {
                    self.last_signatures.insert(key.clone(), signature.clone());
                    let shown: String = text.chars().take(200).collect();
                    eprintln!("[callsig {name}] {key} ({signature}) :: {shown}");
                }
            }
        }
        if StageHits::enabled()
            && let Some(current) = current
        {
            let rendered = semantic_dump::render(current);
            let changed = self
                .rendered_before
                .as_ref()
                .is_some_and(|before| *before != rendered);
            StageHits::note(name, changed);
            self.rendered_before = Some(rendered);
        }
        if current.is_some() && (self.dump_stages.is_some() || self.traced_local.is_some()) {
            self.latest = current.cloned();
        }
        let latest: Option<&SemanticMethod> = current.or(self.latest.as_ref());
        if self.trace_def_use
            && let Some(current) = current
        {
            let undefined = SemanticDefUse::undefined_reads(current);
            if let Some(before) = &self.undefined_before {
                let mut introduced: Vec<i32> = undefined
                    .iter()
                    .filter(|id| !before.contains(*id))
                    .copied()
                    .collect();
                introduced.sort_unstable();
                if !introduced.is_empty() {
                    let shown = introduced
                        .iter()
                        .take(8)
                        .map(|id| id.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    eprintln!(
                        "[defuse] {} stage={name} introduced=[{shown}]",
                        current.method
                    );
                }
            }
            self.undefined_before = Some(undefined);
        }
        if let (Some(audit), Some(current)) = (&mut self.moved_reads, current) {
            for finding in audit.check(name, current) {
                eprintln!("{finding}");
            }
        }
        if let (Some(stages), Some(latest)) = (&self.dump_stages, latest)
            && (stages.contains("all") || stages.contains(name))
        {
            let label = format!(
                "{}::{}",
                latest.method.declaring_type.name, latest.method.name
            );
            if trace_method_matches(&label) {
                eprintln!("[semantic-dump {name} {label}]\n{}", semantic_dump::render(latest));
            }
        }
        if let Some(current) = current {
            guard_expression_depth(name, current);
        }
        if let (Some(id), Some(latest)) = (self.traced_local, latest) {
            let statements: Vec<&khymics_core::ir::SemanticStatement> = latest
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .collect();
            let ty = statements
                .iter()
                .copied()
                .flat_map(SemanticExpressionWalk::all_statement)
                .find_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id => {
                        Some(node.ty.clone())
                    }
                    _ => None,
                });
            let definitions: Vec<String> = statements
                .iter()
                .copied()
                .filter_map(|statement| match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id) =>
                    {
                        Some(
                            SemanticExpressionWalk::all(Some(value))
                                .iter()
                                .map(|item| match &item.kind {
                                    SemanticExpressionKind::Field { key, .. } => {
                                        format!("Field:{}", key.name)
                                    }
                                    SemanticExpressionKind::Call { display_name, .. } => {
                                        format!("Call:{display_name}")
                                    }
                                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                                        format!("Intrinsic:{name}")
                                    }
                                    SemanticExpressionKind::Local { id: local_id, .. } => {
                                        format!("Local#{local_id}")
                                    }
                                    SemanticExpressionKind::Constant { value, .. } => {
                                        format!("Const={}", const_value_text(value))
                                    }
                                    _ => kind_name(&item.kind).to_string(),
                                })
                                .collect::<Vec<_>>()
                                .join(" "),
                        )
                    }
                    _ => None,
                })
                .collect();
            let ty_text = match &ty {
                Some(ty) => semantic_dump::type_name(ty),
                None => "-".to_string(),
            };
            eprintln!(
                "[semantic {name}] local#{id} : {ty_text} = {}",
                definitions.join(" | ")
            );
        }
        if !self.trace {
            return;
        }
        eprintln!(
            "[semantic {name} 0x{:X}] {}ms",
            self.address,
            self.clock.elapsed().as_millis()
        );
        self.clock = Instant::now();
    }
}

/// `IL2CPP_TRACE_PASSES=1`：逐趟计时。`lower_core` 的 `[semantic <stage>]` 只覆盖
/// 有 Trace 点的阶段；`analyse` / `lower_stage` 尾段与一次 trace 覆盖多趟的区间
/// 用 `lap` 细分到单趟，定位热点。
struct PassClock {
    enabled: bool,
    last: Instant,
    mem: bool,
    last_live: isize,
}

impl PassClock {
    fn new() -> Self {
        let mem = crate::mem_trace::enabled();
        Self {
            enabled: env_flag("IL2CPP_TRACE_PASSES"),
            last: Instant::now(),
            mem,
            last_live: if mem { crate::mem_trace::live() } else { 0 },
        }
    }

    #[inline]
    fn lap(&mut self, name: &str) {
        let elapsed = self.last.elapsed();
        self.last = Instant::now();
        if let Some(totals) = PASS_TOTALS
            .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
            .lock()
            .ok()
            .as_mut()
        {
            let entry = totals.entry(name.to_string()).or_insert((0, 0));
            entry.0 += elapsed.as_nanos() as u64;
            entry.1 += 1;
        }
        khymics_core::model::activity::update("semantic", name);
        if self.mem {
            let live = crate::mem_trace::live();
            let delta = live - self.last_live;
            if delta.abs() > 64 * 1024 {
                eprintln!(
                    "[mem-pass {name}] {:+}KB live={}MB",
                    delta / 1024,
                    live / 1_048_576
                );
            }
            self.last_live = live;
        }
        if !self.enabled {
            return;
        }
        eprintln!("[pass {name}] {}ms", elapsed.as_millis());
    }
}

static PASS_TOTALS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<String, (u64, u64)>>,
> = std::sync::OnceLock::new();

pub fn report_pass_totals() {
    let Some(totals) = PASS_TOTALS.get() else {
        return;
    };
    let Ok(totals) = totals.lock() else {
        return;
    };
    let mut rows: Vec<(&String, u64, u64)> = totals
        .iter()
        .map(|(name, (nanos, calls))| (name, *nanos, *calls))
        .collect();
    rows.sort_by_key(|(_, nanos, _)| std::cmp::Reverse(*nanos));
    let mut sum: u64 = 0;
    for (_, nanos, _) in &rows {
        sum += *nanos;
    }
    eprintln!("[pass-total] ALL {} ms", sum / 1_000_000);
    for (name, nanos, calls) in rows.iter().take(400) {
        eprintln!(
            "[pass-total {:>36}] {:>9.1} ms {:>8} calls",
            name,
            *nanos as f64 / 1e6,
            calls
        );
    }
    drop(totals);
    khymics_passes::structuring::control_flow_structurer::report_resugar_pass_totals();
}

/// 诊断用常量文本（C# `"Const=" + constant.Value` 的 `ToString` 面）。
fn const_value_text(value: &ConstValue) -> String {
    match value {
        ConstValue::Null | ConstValue::Undef => String::new(),
        ConstValue::Bool(v) => v.to_string(),
        ConstValue::Char(v) => v.to_string(),
        ConstValue::I8(v) => v.to_string(),
        ConstValue::I16(v) => v.to_string(),
        ConstValue::I32(v) => v.to_string(),
        ConstValue::I64(v) => v.to_string(),
        ConstValue::U8(v) => v.to_string(),
        ConstValue::U16(v) => v.to_string(),
        ConstValue::U32(v) => v.to_string(),
        ConstValue::U64(v) => v.to_string(),
        ConstValue::F32(v) => v.to_string(),
        ConstValue::F64(v) => v.to_string(),
        ConstValue::Str(v) => v.to_string(),
        ConstValue::Type(v) => v.full_name(),
        ConstValue::Other(v) => v.clone(),
    }
}

/// 诊断用表达式种类名（C# `item.GetType().Name` 的近似面）。
fn kind_name(kind: &SemanticExpressionKind) -> &'static str {
    match kind {
        SemanticExpressionKind::Constant { .. } => "Constant",
        SemanticExpressionKind::Parameter { .. } => "Parameter",
        SemanticExpressionKind::Local { .. } => "Local",
        SemanticExpressionKind::Binary { .. } => "Binary",
        SemanticExpressionKind::Unary { .. } => "Unary",
        SemanticExpressionKind::Call { .. } => "Call",
        SemanticExpressionKind::Field { .. } => "Field",
        SemanticExpressionKind::ArrayElement { .. } => "ArrayElement",
        SemanticExpressionKind::StackAlloc { .. } => "StackAlloc",
        SemanticExpressionKind::Dereference { .. } => "Dereference",
        SemanticExpressionKind::AddressOf { .. } => "AddressOf",
        SemanticExpressionKind::NewObject { .. } => "NewObject",
        SemanticExpressionKind::NewArray { .. } => "NewArray",
        SemanticExpressionKind::Lambda { .. } => "Lambda",
        SemanticExpressionKind::Await { .. } => "Await",
        SemanticExpressionKind::RuntimeIntrinsic { .. } => "RuntimeIntrinsic",
        SemanticExpressionKind::Unknown { .. } => "Unknown",
    }
}

impl DefaultSemanticAnalysisStage {
    /// C# `Lower`（`ISemanticAnalysisStage` 面经 trait 转发到这里）。
    /// `Origins` 是共享缓存：contracts 形态为 `Arc<Mutex<…>>`，经
    /// `lock_origins` 取守卫喂给 `enter_origins`。
    pub fn lower_stage(
        &self,
        ssa: &SsaMethod,
        request: &MethodAnalysisRequest,
        partitioned_memory: Option<&Arc<BytePartitionedMemorySsa>>,
        cancellation_token: &CancellationToken,
    ) -> SemanticMethod {
        // 语义阶段里删不可达块要知道跳转表的目标（见 SemanticReachability.KeepReachable）。
        let _tables = SemanticReachability::use_jump_tables(self.jump_tables.clone());
        // 把读定义抄到使用点要判两点之间读的东西有没有被写过；readonly 字段在
        // 构造函数以外不会被写（见 SemanticValueStability）。
        let _init_only = use_init_only_fields(self.views.init_only.clone(), self.fields_arc());
        // 这个方法的来源事实（SSA 上一次算出、只读）：整个语义阶段都可以问
        // 「这颗值 / 这个地址是什么」，答案与问的时刻无关。
        let mut origins_guard = request.lock_origins();
        let _origins = self.enter_origins(ssa, origins_guard.as_deref_mut());
        if let Some(facts) = OriginScope::current() {
            let types = OriginScope::current_types();
            OriginTrace::dump_frame(&facts, types.as_ref());
        }
        let lowered = self.lower_core(ssa, request, cancellation_token);
        Self::check_cancelled(cancellation_token);
        let mut passes = PassClock::new();
        // 泛型实例上的调用按接收者的静态类型重新代换签名（共享实例化擦掉了 TKey/TValue）。
        let lowered = GenericReceiverSignatureTyping::apply(lowered, self.method_returns());
        passes.lap("genericReceiverSignatureTyping");
        // 编译器按字段拆开的 φ（每条来路一组叶子标量、汇合后逐叶子写满一颗
        // 值类型局部）并回整颗值。
        let lowered = PerFieldPhiReassembly::apply(lowered, self.fields()).method;
        passes.lap("perFieldPhiReassembly");
        // 反内联放在最后：访问路径已解析完、字段与调用都具名，结构化与发射
        // （CSharpNames 改名、WellKnownBclMembers 属性映射）都还没发生。
        if self.callees.is_none() {
            let folded = PrimitiveValueFieldFolding::apply(lowered);
            let demoted =
                PrimitiveValueFieldFolding::demote_value_only_enum_locals(folded, self.fields());
            let normalized = PrimitiveValueFieldFolding::normalize_types(demoted);
            return Self::audited(self.analyse(normalized, partitioned_memory, cancellation_token));
        }
        // 晚趟字段折叠可能又按 0 偏移造出基元的 m_value；先收掉，反内联才不会
        // 把这次读认成 GetHashCode。
        let pre_outline = PrimitiveValueFieldFolding::demote_value_only_enum_locals(
            PrimitiveValueFieldFolding::apply(lowered),
            self.fields(),
        );
        passes.lap("primitiveValueFieldFolding");
        let outlined = CalleeOutliningFolding::apply(pre_outline, self.callees.clone());
        trace_stage("o01_outlined", &outlined.method);
        passes.lap("calleeOutlining");
        let mut after_outline = outlined.method;
        if outlined.folded > 0 {
            // 反内联可能把先前展开的辅助表达式（如 Vector3.Normalize）收成了具名
            // 调用，此时纯变换 setter 模板才得以合一。
            let outlined_setters = InlinedSetterFolding::apply(
                after_outline,
                self.getters_ref(),
                self.accessor_policy_ref(),
                self.fields(),
            );
            let setters_folded = outlined_setters.folded;
            after_outline = outlined_setters.method;
            if setters_folded > 0 {
                after_outline = DeadLocalElimination::apply(after_outline);
            }
        }
        passes.lap("outlinedInlinedSetters");
        let leftover = LeftoverAllocationFolding::apply(
            after_outline,
            self.fields(),
            self.constructor_signatures_ref(),
        );
        let normalized = PrimitiveValueFieldFolding::normalize_types(leftover);
        passes.lap("leftoverAllocation");
        Self::audited(self.analyse(normalized, partitioned_memory, cancellation_token))
    }

    /// C# `Audited`：同步局部表并审计（`SemanticPhaseRunner.SyncAndAudit`）。
    fn audited(method: SemanticMethod) -> SemanticMethod {
        let method = SemanticPhaseRunner::sync_and_audit(method);
        if env_flag("IL2CPP_TRACE_UNDEF") {
            SemanticDefUse::report_reads_before_definition(&method);
        }
        if env_flag("IL2CPP_TRACE_FIELDKEYS") {
            SemanticDefUse::report_mixed_field_keys(&method);
        }
        method
    }

    /// 语义阶段的统一收口（C# `Analyse`）：finally 折叠、委托绑定、运行时结构、
    /// 帧字节前递、精确访问通路与统一联立不动点引擎。
    fn analyse(
        &self,
        mut method: SemanticMethod,
        partitioned_memory: Option<&Arc<BytePartitionedMemorySsa>>,
        cancellation_token: &CancellationToken,
    ) -> SemanticMethod {
        Self::check_cancelled(cancellation_token);
        let mut passes = PassClock::new();
        // finally（枚举器的 Dispose）折掉之后，try 区出口的选择子才和 return 连上。
        let selected = EdgeConstantReturnSplitting::apply(method);
        let selected_folded = selected.folded;
        method = selected.method;
        if selected_folded > 0 {
            method = DeadLocalElimination::apply(method);
        }
        passes.lap("edgeConstantReturn");
        // 乘逆元再循环右移的一次无符号比较就是「能否被常数整除」。
        method = DivisibilityTestFolding::apply(method).method;
        passes.lap("divisibilityTest");
        if engine("runtime") {
            // C# 按 Folded 计数门控这里的 DCE；Rust 面无计数，以块变化近似。
            let before_runtime_blocks = method.blocks.clone();
            method = RuntimeStructureFolding::apply(
                method,
                self.runtime_facts(),
                self.statics(),
                self.dispatch_ref(),
            );
            if method.blocks != before_runtime_blocks {
                method = DeadLocalElimination::apply(method);
            }
        }
        passes.lap("runtimeStructure");
        // invoker 的 ret 槽这类在降层之后才收成具名调用的写回：再按字节到达
        // 定义把读到的栈槽换成调用结果。
        if engine("framebytes") {
            let forwarded = FrameCopyPropagation::apply(
                method,
                self.fields(),
                true,
                self.jump_tables.as_ref(),
                true,
            );
            let forwarded_folded = forwarded.folded;
            method = forwarded.method;
            if forwarded_folded > 0 {
                method = DeadLocalElimination::apply(method);
                let sliced_forwarded = AccessPathFolding::slice_leftover_stores(
                    method,
                    self.fields_arc(),
                    self.constants_arc(),
                );
                let sliced_folded = sliced_forwarded.folded;
                method = sliced_forwarded.method;
                if sliced_folded > 0 {
                    method = DeadLocalElimination::apply(method);
                }
                // 帧前递把跨字节拼出的标量/位运算代进 `insert.register_lane`
                // （或小结构体槽）后，再做一次按位构造折叠。
                let built = RegisterValueConstructionFolding::apply(method, self.fields());
                let built_folded = built.folded;
                method = built.method;
                if built_folded > 0 {
                    let shifted =
                        RegisterValueFieldShiftFolding::apply(method, self.fields()).method;
                    method = DeadLocalElimination::apply(shifted);
                }
            }
        }
        passes.lap("frameCopyPropagation");
        // 宽读的 lane、写到对象上的宽写，按访存本身的位移与宽度落到字段上。
        Self::check_cancelled(cancellation_token);
        if engine("precise") {
            // 强度削减的指针归纳变量上的读写换回 arr[i + d].f。
            let inductions = khymics_passes::semantics::induction_pointer_folding::apply_result(
                method,
                self.fields(),
            );
            let inductions_folded = inductions.folded;
            method = inductions.method;
            if inductions_folded > 0 {
                // 归纳量写回成元素地址之后，经它的整颗搬运才认得出是哪一格：
                // 这一趟在所有拷贝折叠之后，再收一次。
                method = DeadLocalElimination::apply(
                    ValueTypeCopyFolding::apply(method, self.fields()).method,
                );
                // 认出了格、却一次跨几个字段的宽写换成了规范元素地址：
                // 主流水线末尾那次按叶子切早已跑过，这里再切一次。
                method = AccessPathFolding::slice_leftover_stores(
                    method,
                    self.fields_arc(),
                    self.constants_arc(),
                )
                .method;
            }
            // 地址 φ 拆分与同步指针重基，并回收新暴露出的字段读写。
            passes.lap("inductionPointer");
            let late_phi_loads = khymics_passes::semantics::address_phi_load_folding::apply_result(
                method,
                self.static_fields_displacement(),
                self.fields(),
            );
            if late_phi_loads.folded > 0 {
                let phi_access = AccessPathFolding::apply(
                    late_phi_loads.method,
                    self.fields_arc(),
                    false,
                    None,
                    true,
                    true,
                )
                .method;
                let phi_stores = UnknownStoreFolding::apply(
                    phi_access,
                    self.fields_arc(),
                    None,
                    self.constants_arc(),
                );
                method = DeadLocalElimination::apply(
                    UnknownLoadFolding::apply(phi_stores.method, self.fields_arc(), None, self.usage_addresses_ref()).method,
                );
                method = AccessPathFolding::slice_leftover_stores(
                    method,
                    self.fields_arc(),
                    self.constants_arc(),
                )
                .method;
            } else {
                method = late_phi_loads.method;
            }
            // IL2CPP_TRACE_SEMANTIC=inductions：Analyse 里没有 Trace 点，
            // 归纳折叠之后的 IR 在这里单独打。
            if let Some(stages) = env_var("IL2CPP_TRACE_SEMANTIC")
                && stages.split(',').any(|stage| stage.trim() == "inductions")
            {
                let label = format!(
                    "{}::{}",
                    method.method.declaring_type.name, method.method.name
                );
                if trace_method_matches(&label) {
                    eprintln!(
                        "[semantic-dump inductions {label}]\n{}",
                        semantic_dump::render(&method)
                    );
                }
            }
            // C# 按 Folded 计数门控这里的 DCE；Rust 面无计数，以块变化近似
            // （块未变时多跑一趟 DCE 幂等）。
            passes.lap("latePhiLoads");
            let before_precise_blocks = method.blocks.clone();
            method = PreciseAccessFolding::apply(method, self.fields());
            if method.blocks != before_precise_blocks {
                method = DeadLocalElimination::apply(method);
            }
            passes.lap("preciseAccess");
            // 统一 SSA / 语义联立不动点引擎（Phase 2C）：
            // 分区记忆随详细 SSA 结果经 contracts 形参传入（C# `ssa.PartitionedMemory`）。
            method = UnifiedJointSolver::solve(
                method,
                self.fields_arc(),
                self.abi.clone(),
                partitioned_memory.cloned(),
                true,
                false,
            )
            .method;
            passes.lap("unifiedJointSolverEarly");
        }
        // 两头都已是同一种值类型左值、长度正好是它体积的 memcpy 是赋值。
        method = AccessPathFolding::normalize_value_block_copies(method, self.fields_arc());
        passes.lap("normalizeValueBlockCopies");
        // 入口栈上的读按 AAPCS64 的排布落到栈传形参上。
        let stack_arguments = OriginStackArgumentLanding::apply(method, self.fields_arc());
        method = stack_arguments.0;
        if stack_arguments.1 > 0 {
            method = DeadLocalElimination::apply(method);
        }
        passes.lap("originStackArgumentLanding");
        // 浮点位置上的裸整数常量是 fmov / dup 按位搬进来的位串：按位置定型。
        method = FloatContextConstantTyping::apply(method, self.abi_ref()).method;
        passes.lap("floatContextConstantTyping");
        // 值类型位置上的裸整数常量是那颗值的字节像：按布局解成 new T { … }。
        method = ValueContextConstantTyping::apply(method, self.fields()).method;
        passes.lap("valueContextConstantTyping");
        // 布局相同的两种结构体之间的整颗搬运是被内联的构造：逐字段写回。
        method = ValueReinterpretFolding::apply(
            method,
            self.fields(),
            self.constructor_signatures_ref(),
        );
        passes.lap("valueReinterpret");
        method = GenericReceiverSignatureTyping::restore_declared_object_returns(
            method,
            self.method_returns(),
        );
        passes.lap("restoreDeclaredObjectReturns");
        method = ReceiverDowncastFolding::apply(method, self.fields());
        passes.lap("receiverDowncast");
        // 按字段打包出来的值类型只在 T 有这个元数的构造函数时才能写成位置实参。
        method = FieldwiseValueConstruction::apply(
            method,
            self.fields(),
            self.constructor_signatures_ref(),
        )
        .method;
        passes.lap("fieldwiseValueConstruction");
        // 模板是构造函数走完这一整趟的样子：调用方里内联进来的无参构造体
        // 到这里才写成一样的字段写。
        method = CalleeOutliningFolding::drop_inlined_constructors(method, self.callees_ref());
        passes.lap("dropInlinedConstructors");
        // 终态联立求解收尾（见模块头 partitioned-memory NOTE）。
        method = UnifiedJointSolver::solve(
            method,
            self.fields_arc(),
            self.abi.clone(),
            partitioned_memory.cloned(),
            false,
            true,
        )
        .method;
        passes.lap("unifiedJointSolverFinal");
        // 剩余的非托管位重解释与裸非托管指针访存（不能提前抢走归纳指针等趟的输入）。
        method = RawValueReinterpretationFolding::apply(method, self.fields());
        passes.lap("rawValueReinterpretation");
        let (lowered_alloc, loc_alloc_folded) = ArrayDataPointerFolding::lower_loc_alloc(method);
        method = lowered_alloc;
        if loc_alloc_folded > 0 {
            method = DeadLocalElimination::apply(method);
        }
        method = ArrayDataPointerFolding::apply(method, self.fields());
        passes.lap("arrayDataPointer");
        method = UnmanagedPointerTyping::apply(method, self.fields());
        passes.lap("unmanagedPointerTyping");
        method = ArrayDataPointerFolding::lower_unmanaged_memory_accesses(method, self.fields());
        method = ArrayDataPointerFolding::lower_dynamic_block_memory_calls(method).0;
        passes.lap("lowerUnmanagedMemoryAccesses");
        method = ConcurrencyAndPInvokeFolding::apply(method, self.fields()).0;
        passes.lap("concurrencyAndPInvoke");
        Self::check_cancelled(cancellation_token);
        guard_expression_depth("z1_analysed", &method);
        trace_stage("z1_analysed", &method);
        ResidueCensus::report(method)
    }

    /// 入栈实参收成 `Parameter` 之后，`x = name` 那种抄写交给身份拷贝消掉
    /// （C# `RecoverIncomingStackArguments`）。
    fn recover_incoming_stack_arguments(&self, method: SemanticMethod) -> SemanticMethod {
        let incoming = IncomingStackArgumentFolding::apply(&method, self.abi_ref(), self.fields());
        if incoming.folded == 0 {
            method
        } else {
            IdentityCopyFolding::apply(incoming.method)
        }
    }

    /// 跳转表开关提供者（C# `new JumpTableSwitchProvider(jumpTables)`）。
    fn switch_provider(&self) -> Option<JumpTableSwitchProvider> {
        self.jump_tables.clone().map(JumpTableSwitchProvider::new)
    }

    /// 结构化控制流图（C# `Structuring.ControlFlowGraph.Build`）。
    fn build_graph(&self, method: &SemanticMethod) -> ControlFlowGraph {
        let provider = self.switch_provider();
        ControlFlowGraph::build(
            method,
            provider
                .as_ref()
                .map(|provider| provider as &dyn ISwitchStructureProvider),
        )
    }

    /// web 拆分（C# `Structuring.LocalWebSplitting.Apply(..., dropDeadPureDefinitions: true)`）。
    fn split_local_webs(&self, method: &SemanticMethod) -> SemanticMethod {
        let graph = self.build_graph(method);
        LocalWebSplitting::apply(method, &graph, true)
    }

    /// 帧槽前递（C# `StackSlotForwarding.Apply`）。
    fn stack_slot_forwarding(
        &self,
        method: SemanticMethod,
        bound_handed_out_reads: bool,
        own_read_floors: Option<&IndexMap<i32, i64>>,
    ) -> SemanticMethod {
        StackSlotForwarding::apply(
            method,
            self.fields(),
            bound_handed_out_reads,
            own_read_floors,
        )
        .method
    }

    /// 降层核心（C# `LowerCore`）：SSA 降层 + 两百趟语义折叠瀑布流。
    fn lower_core(
        &self,
        ssa: &SsaMethod,
        request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
    ) -> SemanticMethod {
        Self::check_cancelled(cancellation_token);
        let address = request.entry_address;
        let trace_enabled = env_flag("IL2CPP_TRACE_PHASES");
        // IL2CPP_TRACE_LOCAL=<局部号>：每个阶段之后打印该局部当前的类型。
        let traced_local =
            env_var("IL2CPP_TRACE_LOCAL").and_then(|value| value.parse::<i32>().ok());
        let mut lower_trace = LowerTrace {
            address,
            clock: Instant::now(),
            trace: trace_enabled,
            traced_local,
            dump_stages: env_var("IL2CPP_TRACE_SEMANTIC").map(|value| {
                value
                    .split(',')
                    .map(|part| part.trim().to_string())
                    .filter(|part| !part.is_empty())
                    .collect()
            }),
            trace_def_use: env_flag("IL2CPP_TRACE_DEFUSE"),
            moved_reads: env_flag("IL2CPP_TRACE_MOVEDREADS").then(MovedReadAudit::new),
            call_signature: env_var("IL2CPP_TRACE_CALLSIG"),
            last_signatures: HashMap::new(),
            undefined_before: None,
            rendered_before: None,
            latest: None,
        };
        // 先删死局部：调用破坏 caller-saved 的占位、序言尾声里的 callee-saved
        // 存取，都是 ABI 的账而非程序语义，去掉之后剩下的才值得往表达式里折。
        let mut passes = PassClock::new();
        let raw = self.lowerer.lower(ssa);
        passes.lap("lower");
        if trace_enabled {
            eprintln!(
                "[semantic lower 0x{address:X}] {}ms blocks={}",
                lower_trace.clock.elapsed().as_millis(),
                raw.blocks.len()
            );
            lower_trace.clock = Instant::now();
        }
        // IL2CPP_TRACE_SEMANTIC=lowered：降层刚出来、还没剪 ABI 占位的 IR。
        lower_trace.trace("lowered", Some(&raw), cancellation_token);
        passes.lap("lt.lowered");
        // 由来源引擎驱动的落地：语句与指令还一一对应时，引擎说得清地址的内存写
        // 按字节区间落到存储上（目前是静态存储块上的清零）。
        let mut raw = OriginMaterialization::apply(raw, self.fields_arc());
        passes.lap("og.materialization");
        // 调用时 sp 已经挪到运行期栈块之下的栈传实参：按引擎的事实把占位填上。
        raw = OriginOutgoingArgumentLanding::apply(raw).0;
        passes.lap("og.outgoingArgs");
        // 溢出到帧上再读回的值换成存进去的那颗局部。
        if env_var("IL2CPP_NO_RELOAD_LANDING").as_deref() != Some("1") {
            raw = OriginSpillReloadLanding::apply(raw).0;
        }
        passes.lap("og.spillReload");
        // 拼在一颗寄存器里的几颗标量按存储落在哪几个字段上拆开。
        if env_var("IL2CPP_NO_PIECE_LANDING").as_deref() != Some("1") {
            raw = OriginRegisterPieceLanding::apply(raw, self.fields(), self.constants_ref()).0;
        }
        lower_trace.trace("originLanded", Some(&raw), cancellation_token);
        passes.lap("lt.originLanded");
        passes.lap("originLandedGroup");
        raw = FloatBitViewFolding::apply(raw, self.method_declarations_ref());
        passes.lap("floatBitView");
        raw = LaneReversalFolding::apply(raw, self.fields());
        passes.lap("laneReversal");
        // 泛型实例上的调用先按接收者的静态类型代换签名。
        let mut pruned = AbiPlaceholderPruning::apply(
            GenericReceiverSignatureTyping::correct_recorded_instances(raw, self.method_returns()),
        );
        passes.lap("genericReceiverTyping");
        // 出 SSA 时 φ 合并进同一个局部的几段无关寿命：赶在类型求解之前按到达
        // 定义拆成各自的局部。先删死局部。
        pruned = DeadLocalElimination::apply(pruned);
        passes.lap("dce0");
        pruned = writeback_rebase_accesses(pruned);
        passes.lap("writebackRebase");
        pruned = self.split_local_webs(&pruned);
        passes.lap("splitLocalWebs0");
        // 同一个 v 寄存器在一条路上装整颗 HFA 返回值、另一条路上只装一个分量。
        pruned = HfaCarrierPhiSplitting::apply(pruned, self.abi_ref(), self.fields()).method;
        passes.lap("hfaCarrierPhiSplitting");
        // 下标存在高 32 位：整族搬回下标本身。
        pruned = UpperHalfIndexFolding::apply(pruned);
        passes.lap("upperHalfIndex");
        // x0:x1 两寄存器值经汇合：两条 lane 的汇合并成一颗整值的汇合。
        pruned = RegisterPairPhiMerging::apply(pruned, self.fields()).method;
        passes.lap("registerPairPhi");
        // 拆出来的各段沿用合并时的类型标注：只剩非零整数常量赋值的那段降级。
        pruned = ConstantReferenceRetyping::apply(pruned);
        passes.lap("constantReferenceRetyping0");
        // 循环前和回边上各物化一次的同一个立即数：每次赋值都是它，读就是它。
        pruned = UniformConstantLocals::apply(pruned);
        passes.lap("uniformConstantLocals");
        // 地址算好之后、访存之前排进来的计数器步进：访存提回步进之前。
        pruned = ShadowedStoreNarrowing::apply(MemoryAccessHoisting::apply(pruned));
        passes.lap("memoryAccessHoisting");
        // 帧地址按 16 对齐，clang 拿 `orr x, x, #4` 当加法取帧上的字段地址。
        pruned = AlignedFrameOrFolding::apply(pruned).method;
        passes.lap("alignedFrameOr");
        // 位移装不进一条访存指令时并进位移。
        pruned = FrameOperandCanonicalization::apply(pruned).method;
        passes.lap("frameOperandCanonicalization");
        // 成对读只剩一条 lane 在用：换成那一条的窄读。
        pruned = SoleLaneLoadNarrowing::apply(pruned).method;
        passes.lap("soleLaneLoadNarrowing");
        // 一颗 8 字节值两条路上拆成两半、汇合后拼回去：就是 x。
        pruned = RegisterHalvesMerging::apply(pruned).method;
        passes.lap("registerHalvesMerging");
        lower_trace.trace("webs", Some(&pruned), cancellation_token);
        passes.lap("lt.webs");
        // NEON 并进一条 d / q 寄存器按 lane 算的几个 float：拆成每 lane 一个标量局部。
        if engine("lanes") {
            pruned = SimdByteShuffleFolding::apply(
                VectorPairLoadSplitting::apply(pruned),
                self.fields(),
            );
            // 先把 4 字节与 8 字节插入混着拼的向量统一成 4 字节 lane。
            pruned = MixedWidthLaneInsertSplitting::apply(pruned).0;
            pruned = PackedLaneScalarization::apply(pruned, self.fields()).method;
        }
        lower_trace.trace("lanes", Some(&pruned), cancellation_token);
        passes.lap("lt.lanes");
        // 本方法自己读过的最低帧位移：趁帧读都还在时量。
        let own_frame_reads: IndexMap<i32, i64> =
            StackSlotForwarding::own_frame_read_floors(&pruned)
                .into_iter()
                .collect();
        // out / ref 基元形参经指针的整宽读写就是变量本身，不是 `x.m_value`。
        pruned = PrimitiveValueFieldFolding::apply(pruned);
        // 槽地址上的零偏移读收成槽值。
        if engines_enabled() {
            if engine("slot") {
                pruned = MetadataSlotDerefFolding::apply(pruned).method;
            }
            // 引擎三：运行时结构来源推断（vtable 槽这里不解，见 C# 注）。
            if engine("runtime") {
                pruned = RuntimeStructureFolding::apply(
                    pruned,
                    self.runtime_facts(),
                    self.statics(),
                    None,
                );
            }
            // 引擎四：栈帧逐字节的到达定义。
            if engine("framebytes") {
                // 先选地址再读：读先拆进两臂，帧地址不再经 select「交出去」。
                pruned = ConditionalAddressLoadFolding::apply(
                    PhiAddressLoadSplitting::apply(pruned, true, true),
                    true,
                );
                // 单块内条件地址写：赶在 FrameCopyPropagation 前拆回两臂。
                pruned = SelectAddressSplitting::apply(pruned);
                pruned = FrameCopyPropagation::apply(
                    pruned,
                    self.fields(),
                    false,
                    self.jump_tables.as_ref(),
                    false,
                )
                .method;
                // 栈传实参的占位按调用前写进出参区的值填上。
                pruned = StackArgumentBinding::apply(pruned, self.fields()).method;
                // 运行时结构的指针也会溢出到帧上再读回：再推一遍。
                if engine("runtime") {
                    pruned = RuntimeStructureFolding::apply(
                        pruned,
                        self.runtime_facts(),
                        self.statics(),
                        None,
                    );
                }
            }
            // 隐藏的 MethodInfo* 经栈传的调用：这次调用是哪个实例由出参区那一格定。
            pruned = StackArgumentBinding::bind_stack_passed_instances(pruned, false).method;
            // 引擎二：局部引用类型按定义求解。
            if engine("solver") {
                // 早期不用 catch 异常事实：落地点识别要先按无类型局部收掉 rethrow 残渣。
                pruned = LocalTypeSolver::apply(pruned, self.fields(), false).method;
            }
        }
        lower_trace.trace("abi", Some(&pruned), cancellation_token);
        passes.lap("lt.abi");
        // 全程序 helper 识别钉下的操作先按语义处理。
        let bound_helpers = BoundHelperFolding::apply_early(pruned, self.fields());
        lower_trace.trace(
            "boundHelpers",
            Some(&bound_helpers.method),
            cancellation_token,
        );
        passes.lap("lt.boundHelpers");
        let mut lowered = DeadLocalElimination::apply(bound_helpers.method);
        passes.lap("dce1DeadLocal");
        // 汇合块里对 φ 地址的一次读搬回各前驱（选择器降级留到后段之后再做）。
        lowered = PhiAddressLoadSplitting::apply(lowered, false, false);
        passes.lap("phiAddressLoad");
        // 同一种下沉也发生在写和调用上：复制回各来路块。
        lowered = PhiAddressUseSplitting::apply(lowered, self.fields(), self.jump_tables.as_ref());
        passes.lap("phiAddressUse");
        // 各路的源地址才是单一来源：帧上快照的转发与静态/形参存储的落地再做一遍。
        lowered = OriginMaterialization::apply(lowered, self.fields_arc());
        passes.lap("originMaterialization1");
        lower_trace.trace("dce1", Some(&lowered), cancellation_token);
        passes.lap("lt.dce1");
        let boxed_early = BoxedInstanceCallFolding::apply(lowered);
        lower_trace.trace("boxedEarly", Some(&boxed_early.method), cancellation_token);
        passes.lap("lt.boxedEarly");
        // 逐 SSA 值一行的流水账在这里合回表达式。
        let substituted_raw = SingleUseForwardSubstitution::apply(boxed_early.method);
        // ldp x0,x1 搬进来的 9–16 字节值类型实参：lane 0 就是整颗值。
        let substituted =
            RegisterLaneArgumentFolding::apply(substituted_raw, self.abi_ref()).method;
        lower_trace.trace("substitute", Some(&substituted), cancellation_token);
        passes.lap("lt.substitute");
        // rodata 字面量要尽早收成常量。
        let pooled_raw = ConstantPoolFolding::apply(
            substituted,
            self.constants_ref(),
            self.abi_ref(),
            self.fields(),
            true,
        );
        // 调用结果的 φ 拷贝按 SSA 整方法改名。
        let mut pooled = IdentityCopyFolding::apply(pooled_raw);
        pooled = FrameRootCopies::restore(pooled);
        lower_trace.trace("pooled", Some(&pooled), cancellation_token);
        passes.lap("lt.pooled");
        // 比较与分支合回一个关系运算：要等表达式折叠完。
        let mut folded = GuardedSelectFolding::flatten_writeback_offsets(
            GuardedSelectFolding::apply(ConditionCodeFolding::apply(
                FloatBitPatternFolding::mark_bit_reads(pooled, self.abi_ref()),
            )),
        );
        folded = FloatBitPatternFolding::apply(
            folded,
            self.method_declarations_ref(),
            false,
            self.abi_ref(),
        )
        .method;
        // 栈保护是插桩：比较合回关系运算之后就能认。
        folded = FrameVariableRecovery::remove_stack_protector(folded);
        // 单块内条件地址选择必须在 StackSlotForwarding 之前拆开。
        folded = SelectAddressSplitting::apply(folded);
        lower_trace.trace("conditions", Some(&folded), cancellation_token);
        passes.lap("lt.conditions");
        // 稠密 switch 的只读常量表。
        let tables = ConstantLookupFolding::apply(
            folded,
            self.constants_ref(),
            self.usage_addresses_ref(),
            self.jump_tables.as_ref(),
        );
        // 先把「拼进一个寄存器再拆开写」的写换回提供那几个字节的局部。
        let wide_copies = FrameVariableRecovery::apply_wide_copies(
            StoreDemandedBytesFolding::apply(SimdExtLaneFolding::apply(
                SinCosOutPointerLowering::apply(tables),
            )),
            self.fields(),
        );
        lower_trace.trace("wideCopies", Some(&wide_copies), cancellation_token);
        passes.lap("lt.wideCopies");
        // 被 finally lambda 按引用捕获的 this / MethodInfo：读回来的就是形参。
        let captured_arguments =
            FrameAddressSlotFolding::forward_captured_arguments(wide_copies, self.fields()).method;
        lower_trace.trace(
            "capturedArguments",
            Some(&captured_arguments),
            cancellation_token,
        );
        passes.lap("lt.capturedArguments");
        passes.lap("beforeForwardedEarly");
        let mut spilled_early =
            self.stack_slot_forwarding(captured_arguments, false, Some(&own_frame_reads));
        passes.lap("stackSlotForwardingEarly");
        lower_trace.trace("forwardedEarly", Some(&spilled_early), cancellation_token);
        passes.lap("lt.forwardedEarly");
        // 按槽转发之后经帧中转的运行时结构指针才接回原值：再推一遍。
        if engine("runtime") {
            spilled_early = RuntimeStructureFolding::apply(
                spilled_early,
                self.runtime_facts(),
                self.statics(),
                None,
            );
        }
        lower_trace.trace("spilledEarly", Some(&spilled_early), cancellation_token);
        passes.lap("lt.spilledEarly");
        // 内联的接口查找快路径整段就是慢路径那次 helper 调用。位移取派发解析器的布局事实
        // （C# 同一适配器对象上的 InterfaceDispatch 位移，见 InterfaceLayoutStatics）。
        let interface_layout_statics = InterfaceLayoutStatics::new(
            self.statics_arc(),
            self.dispatch_ref()
                .and_then(|resolver| resolver.dispatch_layout()),
        );
        let interface_fast_paths =
            khymics_passes::semantics::interface_lookup_fast_path_folding::apply_result(
                spilled_early,
                Some(&interface_layout_statics),
            );
        let interface_fast_paths_folded = interface_fast_paths.folded > 0;
        // 每次静态成员访问前的类初始化守卫，同样是运行期簿记。
        let ready = ClassInitGuardFolding::apply(interface_fast_paths.method);
        lower_trace.trace("ready", Some(&ready.method), cancellation_token);
        passes.lap("lt.ready");
        // clang 把 `c ? a.f : b.g` 合成「各臂算地址、汇合后读一次」：拆回各臂。
        let address_phis_raw = AddressPhiLoadFolding::apply(
            RuntimeHelperCallFolding::rectangular_allocations(ready.method),
            self.static_fields_displacement(),
            self.fields(),
        );
        // 读拆回各臂之后，经同一个 φ 地址的写照样搬回各臂。
        let address_uses = khymics_passes::semantics::phi_address_use_splitting::apply_result(
            address_phis_raw,
            self.fields(),
            self.jump_tables.as_ref(),
        );
        // 同一类：两条臂各取一个 vtable 槽、汇合后 blr 一次的虚调用拆回各臂。
        let sunk_calls = SunkCallSplitting::apply(
            StackArgumentBinding::bind_stack_passed_instances(address_uses.method.clone(), true)
                .method,
            self.method_returns(),
        );
        let address_uses_split = address_uses.split;
        // 调用挪回各臂之后再拆一次 web。
        let mut sunk_webs = if sunk_calls.split + address_uses_split == 0 {
            sunk_calls.method
        } else {
            let split_method = self.split_local_webs(&sunk_calls.method);
            SplitWebTyping::apply(sunk_calls.method, split_method, self.fields())
        };
        // 同一类：几条臂的接口派发慢路径并成一次调用，按槽号常数来路拆开。
        let slot_splits =
            InterfaceSlotPhiSplitting::apply(TypedTailDuplication::apply(sunk_webs, self.fields()));
        // 拆开的各份里接收者还是共用的局部：再拆一次 web。
        sunk_webs = if slot_splits.split == 0 {
            slot_splits.method
        } else {
            let split_method = self.split_local_webs(&slot_splits.method);
            SplitWebTyping::apply(slot_splits.method, split_method, self.fields())
        };
        // 签名相同的 extern 方法尾巴刚拆回各臂：趁实参标注还在把调用认回去。
        if engine("runtime") && RuntimeStructureFolding::has_internal_call_pointers(&sunk_webs) {
            sunk_webs = RuntimeStructureFolding::apply(
                sunk_webs,
                self.runtime_facts(),
                self.statics(),
                None,
            );
        }
        lower_trace.trace("addressPhis", Some(&sunk_webs), cancellation_token);
        passes.lap("lt.addressPhis");
        let emptied_early = ArrayEmptyFolding::apply(sunk_webs, self.statics());
        // LTO 死实参消除留下的接收者：趁编译器留下的空检查还在先换一遍。
        let receivers_early = DeadReceiverFolding::apply(emptied_early.method, self.fields(), true);
        // 空引用检查与越界检查折进 a.b / arr[i]；密封类 klass 比较先在这里折。
        let sealed_casts = CastclassCheckFolding::apply(receivers_early, self.statics());
        let elided_checks = ImplicitCheckFolding::apply(sealed_casts.method);
        // 内联的 CastclassClass：源码只是 (T)x。
        let elided = CastclassCheckFolding::apply(elided_checks, self.statics());
        lower_trace.trace("elide", Some(&elided.method), cancellation_token);
        passes.lap("lt.elide");
        // 虚/接口方法分发的内联代码折回一次方法调用。
        let pending_call_arguments = ResolvedCallWebSplitting::pending_arguments(&elided.method);
        let mut dispatched = VirtualDispatchFolding::apply(
            GenericVirtualLookupNormalization::apply(elided.method),
            self.dispatch_ref(),
            self.abi_ref(),
        );
        // 调用有了名字和返回类型：只装整数调用结果的局部降回整数。
        dispatched.method = ConstantReferenceRetyping::apply(dispatched.method);
        // 折掉的派发子图留下的临时值马上收掉（只在确实折过快路径的方法上清）。
        let undefined_arguments =
            MethodInfoCallFolding::fold_undefined_arguments(dispatched.method);
        dispatched.method = if interface_fast_paths_folded {
            ThrowFreeBlockEdges::apply(DeadLocalElimination::apply(undefined_arguments))
        } else {
            ThrowFreeBlockEdges::apply(undefined_arguments)
        };
        lower_trace.trace("dispatch1", Some(&dispatched.method), cancellation_token);
        passes.lap("lt.dispatch1");
        // 委托 Invoke 的内联 blr：三个字段偏移来自画像，对得上才折。
        let invoked = DelegateInvokeFolding::apply(
            dispatched.method,
            self.dispatch_ref(),
            self.delegate_signatures_ref(),
            self.fields(),
        );
        // 泛型/共享方法的 call.unknown 带着 metadata.method 当隐藏实参：切掉折回。
        let mut named = MethodInfoCallFolding::apply_with_resolvers(
            invoked.method,
            self.named(),
            self.abi_ref(),
            self.statics(),
            self.fields_arc(),
            self.dispatch_resolver.clone(),
        );
        lower_trace.trace("named", Some(&named.method), cancellation_token);
        passes.lap("lt.named");
        named.method = ConstantReferenceRetyping::apply(named.method);
        // 目标刚解出来：声明返回 float / double 的调用先接上 v0。
        let named_returns = CallResultClobberFolding::apply(named.method, true);
        let base_ctors = BaseConstructorFolding::apply(named_returns.method);
        lower_trace.trace("baseCtors", Some(&base_ctors.method), cancellation_token);
        passes.lap("lt.baseCtors");
        // 共享泛型的 object_new 吃的是 klass->rgctx_data[i]，不是 GOT TypeInfo。
        let rgctx_types = RgctxTypeFolding::apply(base_ctors.method, self.statics());
        // 完全共享体的实例字段经 RGCTX 的 klass 解开收成字段。
        let rgctx_fields = SharedGenericFieldFolding::apply(rgctx_types.method, self.fields());
        // rgctx 里的 MethodInfo 这时才有名字：赶在帧变量恢复之前折。
        let rgctx_named = MethodInfoCallFolding::apply_with_resolvers(
            rgctx_fields.method,
            self.named(),
            self.abi_ref(),
            self.statics(),
            self.fields_arc(),
            self.dispatch_resolver.clone(),
        );
        let fake_boxes_dropped =
            FullySharedValueFolding::drop_dead_fake_box_buffers(rgctx_named.method, self.statics());
        // 双向 FGS 调用方侧解包（非 FGS 调用方）。
        let fgs_caller_early =
            if FullySharedGenericAbi::is_fully_shared_generic_method(&fake_boxes_dropped.method) {
                FullySharedCallerFoldingResult {
                    method: fake_boxes_dropped,
                    folded: 0,
                }
            } else {
                FullySharedCallerFolding::apply(fake_boxes_dropped, self.fields())
            };
        lower_trace.trace(
            "fgsCallerEarly",
            Some(&fgs_caller_early.method),
            cancellation_token,
        );
        passes.lap("lt.fgsCallerEarly");
        // object_new + .ctor 合成 new T(args)。
        let allocated =
            AllocationCtorFolding::apply(fgs_caller_early.method, self.named(), self.fields());
        lower_trace.trace("allocated", Some(&allocated.method), cancellation_token);
        passes.lap("lt.allocated");
        // 方法在运行时才选定的委托拆成两颗委托的选择。
        let delegate_choices = DelegateMethodChoiceSplitting::apply(allocated.method);
        // Class::Init 有时被收成 new T()，等合成之后再认一次。
        let class_ready = ClassInitGuardFolding::apply(delegate_choices.method);
        let stack_ctors = StackValueTypeCtorFolding::apply(class_ready.method, self.fields());
        let stack_new = StackAllocatedReturnFolding::apply(stack_ctors.method);
        // 方法组是 new Action(target, methodPtr, 0)：第一趟只收 blr 接口调用。
        let grouped =
            VirtualDispatchFolding::apply(stack_new.method, self.dispatch_ref(), self.abi_ref());
        lower_trace.trace("grouped", Some(&grouped.method), cancellation_token);
        passes.lap("lt.grouped");
        // 调用解出签名之后，把只经汇合拷贝连起来的几段寿命拆开。
        let jump_tables = &self.jump_tables;
        let resolved_webs = ResolvedCallWebSplitting::apply(
            grouped.method,
            &pending_call_arguments,
            |method: &SemanticMethod| SemanticCfg::build(method, jump_tables.as_ref()),
            self.fields(),
        );
        // HFA 返回值在 lowering 时可能被当成副作用丢掉，接口调用折完才带上类型。
        let connected = HfaReturnUseFolding::apply(resolved_webs, self.abi_ref(), self.fields());
        lower_trace.trace("x1_hfaReturn", Some(&connected.method), cancellation_token);
        passes.lap("lt.x1_hfaReturn");
        // x0/x1 两寄存器值类型：高字 lane 的那条 store 并进整颗写。
        let lanes_merged = RegisterLaneStoreFolding::apply(connected.method, self.fields());
        lower_trace.trace(
            "x2_laneStore",
            Some(&lanes_merged.method),
            cancellation_token,
        );
        passes.lap("lt.x2_laneStore");
        // 标量 float/double 返回走 v0；类型未知时 lowering 按 x0 收，v0 标 clobber。
        let clobbered = CallResultClobberFolding::apply(lanes_merged.method, false);
        lower_trace.trace("x3_clobber", Some(&clobbered.method), cancellation_token);
        passes.lap("lt.x3_clobber");
        let packed_view = PackedConstructorArgumentView::apply(clobbered.method, self.fields());
        lower_trace.trace("x4a_packedView", Some(&packed_view), cancellation_token);
        passes.lap("lt.x4a_packedView");
        let rewritten_constructed = HfaValuePacking::rewrite_constructed(
            packed_view,
            self.abi_ref(),
            self.value_type_parts_ref(),
        );
        lower_trace.trace(
            "x4b_hfaConstructed",
            Some(&rewritten_constructed),
            cancellation_token,
        );
        passes.lap("lt.x4b_hfaConstructed");
        let constructed = LaneSplatConstruction::apply(rewritten_constructed, self.abi_ref());
        lower_trace.trace("x4_hfaPack", Some(&constructed), cancellation_token);
        passes.lap("lt.x4_hfaPack");
        // HFA 刚把 store 实参收成 .y / .z，立刻按槽转发。
        let spilled_after_hfa =
            self.stack_slot_forwarding(constructed, false, Some(&own_frame_reads));
        lower_trace.trace(
            "x5_slotForward",
            Some(&spilled_after_hfa),
            cancellation_token,
        );
        passes.lap("lt.x5_slotForward");
        // 整颗值写进槽、从槽中间按字段读回的那几次读，换成那颗值的字段。
        let interior = StackSlotInteriorForwarding::apply(spilled_after_hfa, self.fields());
        lower_trace.trace("spilledAfterHfa", Some(&interior), cancellation_token);
        passes.lap("lt.spilledAfterHfa");
        // List._size@24 折回 Count（必须先认出接收者是 List）。
        let counted = CollectionCountFolding::apply(interior, self.fields());
        lower_trace.trace("counted", Some(&counted.method), cancellation_token);
        passes.lap("lt.counted");
        let added = CollectionAddFolding::apply(counted.method, self.fields_arc());
        lower_trace.trace("added", Some(&added.method), cancellation_token);
        passes.lap("lt.added");
        // 从未赋值、却拿来碰当前类型实例字段的局部就是 this。
        let thisified = UnassignedEnclosingThisFolding::apply(added.method, self.fields());
        lower_trace.trace("thisified", Some(&thisified), cancellation_token);
        passes.lap("lt.thisified");
        // 描出去的小原生函数整段并进调用点；地址还是 sp+N，帧恢复照常收。
        let mut native_inlined =
            NativeCalleeInlining::apply(thisified, self.closures_ref(), self.fields());
        if native_inlined.folded > 0 {
            native_inlined.method = CallResultRegisterBinding::apply(
                native_inlined.method,
                self.abi_ref(),
                self.fields(),
            )
            .method;
        }
        // 帧上的读先问帧模型：读到的正好是一颗入口值的直接落成它。
        let inlined_at = native_inlined.inlined_at.clone();
        native_inlined.method =
            OriginFrameReadLanding::apply(native_inlined.method, Some(&inlined_at)).0;
        lower_trace.trace(
            "nativeInlined",
            Some(&native_inlined.method),
            cancellation_token,
        );
        passes.lap("lt.nativeInlined");
        // FinallyHelper 的 [&] lambda 格子里存的是被捕获局部的地址。
        let address_slots = FrameAddressSlotFolding::apply(
            if native_inlined.folded > 0 {
                DeadReceiverFolding::apply(native_inlined.method, self.fields(), false)
            } else {
                native_inlined.method
            },
            self.fields(),
        );
        lower_trace.trace(
            "addressSlots",
            Some(&address_slots.method),
            cancellation_token,
        );
        passes.lap("lt.addressSlots");
        // 描出去的 finally 清理函数：地址还是 sp+N，表里存的还是局部地址。
        let outlined_cleanup =
            OutlinedCleanupFolding::apply(address_slots.method, self.constants_ref(), self.named());
        passes.lap("outlinedCleanup");
        // 帧变量恢复：按 sret / byref 证据给帧槽定型。先由帧模型认结果缓冲。
        let result_buffers =
            OriginResultBufferPromotion::apply(outlined_cleanup, self.fields_arc());
        let result_buffers = result_buffers.0;
        passes.lap("originResultBufferPromotion");
        trace_stage("resultBuffers", &result_buffers);
        // 入栈实参先于栈帧变量恢复折回形参。
        let early_incoming =
            IncomingStackArgumentFolding::apply(&result_buffers, self.abi_ref(), self.fields())
                .method;
        passes.lap("incomingStackArgumentFolding");
        let mut frame_variables = if env_flag("IL2CPP_DISABLE_FRAME_RECOVERY") {
            khymics_passes::semantics::frame_variable_recovery::FrameVariableRecoveryResult {
                method: early_incoming,
                folded: 0,
            }
        } else {
            FrameVariableRecovery::apply(early_incoming, self.fields(), self.jump_tables.as_ref())
        };
        passes.lap("frameVariableRecovery");
        frame_variables.method = SpilledThisForwarding::apply(frame_variables.method);
        passes.lap("spilledThisForwarding");
        lower_trace.trace(
            "frameVariables",
            Some(&frame_variables.method),
            cancellation_token,
        );
        passes.lap("lt.frameVariables");
        // 栈着色让几颗寿命不相交的同类型临时量共用一个槽：按到达定义拆。
        let slot_webs = ValueSlotWebSplitting::apply(frame_variables.method, self.fields());
        // 使用点换回此刻还装着这个值的根。
        let copy_webs = if engine("copywebs") {
            CopyValuePropagation::apply(slot_webs.method)
        } else {
            slot_webs.method
        };
        lower_trace.trace("copyWebs", Some(&copy_webs), cancellation_token);
        passes.lap("lt.copyWebs");
        // 帧变量恢复之后 out 形参才带回真实类型：再跑一次 TypedTailDuplication。
        let late_tail_splits = TypedTailDuplication::apply(copy_webs, self.fields());
        let lane_arguments =
            RegisterLaneArgumentFolding::apply(late_tail_splits, self.abi_ref()).method;
        let incoming_args = UnmanagedPointerTyping::apply(
            self.recover_incoming_stack_arguments(lane_arguments),
            self.fields(),
        );
        lower_trace.trace("incomingArgs", Some(&incoming_args), cancellation_token);
        passes.lap("lt.incomingArgs");
        // il2cpp 的 finally 落地点：都是机器层面确定的多余物，去掉。
        let async_catch_all = AsyncCatchAllStripping::apply(incoming_args);
        lower_trace.trace(
            "asyncCatchAll",
            Some(&async_catch_all.method),
            cancellation_token,
        );
        passes.lap("lt.asyncCatchAll");
        let finally_handlers = FinallyHandlerFolding::apply(async_catch_all.method);
        lower_trace.trace(
            "finallyHandlers",
            Some(&finally_handlers.method),
            cancellation_token,
        );
        passes.lap("lt.finallyHandlers");
        // 没有 LSDA 边时 FinallyHandlerFolding 整段跳过：按 Itanium ABI 收掉。
        let landing_pads = CxxLandingPadFolding::apply(finally_handlers.method);
        lower_trace.trace(
            "landingPads",
            Some(&landing_pads.method),
            cancellation_token,
        );
        passes.lap("lt.landingPads");
        // 落地点汇回共用 F 的再抛检查：按汇入的值分路。
        let threaded = CorrelatedBranchThreading::apply(landing_pads.method);
        lower_trace.trace("threaded", Some(&threaded.method), cancellation_token);
        passes.lap("lt.threaded");
        // 栈上值类型 / byref：赶在字段读写前面先收成局部。
        let byrefs = StackByRefFolding::apply(threaded.method, self.fields());
        lower_trace.trace("byrefs", Some(&byrefs.method), cancellation_token);
        passes.lap("lt.byrefs");
        // 栈槽收成局部之后，内联 Clear 的 dest 才是 List 局部 / 字段。
        let counted_slots = CollectionCountFolding::apply(byrefs.method, self.fields());
        let framed = FramePointerAddressFolding::apply(counted_slots.method);
        let field_by_refs = ByRefFieldAddressFolding::apply(framed.method, self.fields());
        // 早趟先认出 sincos；调用先留着。
        let sincos = SinCosFolding::apply(field_by_refs.method, false);
        let modf = ModfFolding::apply(sincos.method);
        let copies = ValueTypeCopyFolding::apply(modf.method, self.fields());
        // 汇合点上各路分别读出、再合并写回的宽读：先并成整颗值。
        let joined_reads = JoinedWideReadFolding::apply(copies.method);
        // clang 内联展开的结构体 memcpy 先收回一次整颗写。
        let piecewise = PiecewiseCopyFolding::apply(joined_reads.method, self.fields());
        lower_trace.trace("piecewise", Some(&piecewise), cancellation_token);
        passes.lap("lt.piecewise");
        // store.unknown 按类型+偏移收成字段写（赶在写屏障折叠前面）。
        let lanes_again = RegisterLaneStoreFolding::apply(
            RegisterLanes::keep_register_word_reads(piecewise, self.fields_arc()),
            self.fields(),
        );
        let guarded_late = GuardedSelectFolding::apply(lanes_again.method);
        let counters = LoopCounterSinking::apply(guarded_late);
        let stored = self.fold_access_paths_then_legacy(counters.method, true, false, true);
        lower_trace.trace("store", Some(&stored), cancellation_token);
        passes.lap("lt.store");
        // 对称的字段读。
        let snapshots = WideReadSnapshot::apply(stored, self.fields());
        lower_trace.trace("snapshots", Some(&snapshots.method), cancellation_token);
        passes.lap("lt.snapshots");
        // 先把经条件地址选择的读写拆进两臂，再由主引擎先折、遗留趟兜底。
        let split_selected_addresses =
            ConditionalAddressLoadFolding::apply(snapshots.method, false);
        let unfolded_shifted_fields =
            ShiftedFieldReceiverFolding::apply(split_selected_addresses, self.fields()).0;
        passes.lap("shiftedFieldReceiver");
        let loaded_access =
            self.fold_access_paths_then_legacy(unfolded_shifted_fields, false, true, true);
        passes.lap("accessPathsLoaded");
        let loaded = FloatBitViewFolding::apply(
            loaded_access,
            self.method_declarations_ref(),
        );
        passes.lap("floatBitView");
        lower_trace.trace("loaded", Some(&loaded), cancellation_token);
        passes.lap("lt.loaded");
        let stack_ctors_late = StackValueTypeCtorFolding::apply(loaded, self.fields());
        lower_trace.trace(
            "stackCtorsLate",
            Some(&stack_ctors_late.method),
            cancellation_token,
        );
        passes.lap("lt.stackCtorsLate");
        let thisified_again =
            UnassignedEnclosingThisFolding::apply(stack_ctors_late.method, self.fields());
        lower_trace.trace("thisifiedAgain", Some(&thisified_again), cancellation_token);
        passes.lap("lt.thisifiedAgain");
        let distances =
            Vector3MagnitudeFolding::apply(thisified_again, self.magnitude_declarations_ref());
        // 字段名稳定之后再收常数除法 / lea 乘法。
        let strength = IntegerStrengthFolding::apply(distances.method);
        passes.lap("integerStrengthAgain");
        let clamped = FloatClampFolding::apply(strength.method, false);
        passes.lap("floatClampAgain");
        let ieee = Arm64IeeeFloatFolding::apply(clamped.method);
        passes.lap("arm64IeeeFloatAgain");
        // 字段读收成 Field 之后，委托 Invoke 才能靠字段名再认一次。
        lower_trace.trace("ieeeAgain", Some(&ieee.method), cancellation_token);
        passes.lap("lt.ieeeAgain");
        let invoked_again = DelegateInvokeFolding::apply(
            ieee.method,
            self.dispatch_ref(),
            self.delegate_signatures_ref(),
            self.fields(),
        );
        lower_trace.trace(
            "invokedAgain",
            Some(&invoked_again.method),
            cancellation_token,
        );
        passes.lap("lt.invokedAgain");
        let named_again = MethodInfoCallFolding::apply_with_resolvers(
            invoked_again.method,
            self.named(),
            self.abi_ref(),
            self.statics(),
            self.fields_arc(),
            self.dispatch_resolver.clone(),
        );
        passes.lap("methodInfoCallAgain");
        let fgs_caller_again =
            if FullySharedGenericAbi::is_fully_shared_generic_method(&named_again.method.method) {
                FullySharedCallerFoldingResult {
                    method: named_again.method,
                    folded: 0,
                }
            } else {
                FullySharedCallerFolding::apply(named_again.method, self.fields())
            };
        lower_trace.trace(
            "methodInfoCalls",
            Some(&fgs_caller_again.method),
            cancellation_token,
        );
        passes.lap("lt.methodInfoCalls");
        passes.lap("fgsCallerAgain");
        let clobbered_again = CallResultClobberFolding::apply(fgs_caller_again.method, false);
        passes.lap("callResultClobberAgain");
        lower_trace.trace(
            "clobberedAgain",
            Some(&clobbered_again.method),
            cancellation_token,
        );
        passes.lap("lt.clobberedAgain");
        // 字段名刚定下来、还没换成取值器时先收掩码。
        let masked_blocks_before = clobbered_again.method.blocks.clone();
        let masked_fields = BooleanMaskFolding::apply(clobbered_again.method);
        passes.lap("booleanMaskFolding");
        let mut method_after_masked = if masked_fields.blocks != masked_blocks_before {
            DeadLocalElimination::apply(masked_fields)
        } else {
            masked_fields
        };
        passes.lap("booleanMaskDce");
        lower_trace.trace("namedAgain", Some(&method_after_masked), cancellation_token);
        passes.lap("lt.namedAgain");
        // 第二遍 HFA 打包才把广播局部定成同构聚合。
        let constructed_again = LaneSplatConstruction::apply(
            HfaValuePacking::rewrite_constructed(
                method_after_masked,
                self.abi_ref(),
                self.value_type_parts_ref(),
            ),
            self.abi_ref(),
        );
        passes.lap("laneSplatAndHfaValuePackingAgain");
        let boxed_calls = BoxedInstanceCallFolding::apply(constructed_again);
        passes.lap("boxedInstanceCallFolding");
        lower_trace.trace("boxedCalls", Some(&boxed_calls.method), cancellation_token);
        passes.lap("lt.boxedCalls");
        let boxed = ValueBoxFolding::apply(
            boxed_calls.method,
            self.statics(),
            self.jump_tables.as_ref(),
        );
        passes.lap("valueBoxFolding");
        lower_trace.trace("boxedValues", Some(&boxed.method), cancellation_token);
        passes.lap("lt.boxedValues");
        let copied = IdentityCopyFolding::apply(boxed.method);
        passes.lap("identityCopyFolding");
        lower_trace.trace("copied", Some(&copied), cancellation_token);
        passes.lap("lt.copied");
        let voided = VoidCallResultFolding::apply(copied);
        passes.lap("voidCallResultFolding");
        lower_trace.trace("voided", Some(&voided.method), cancellation_token);
        passes.lap("lt.voided");
        // klass->vtable[slot] 还是 load.unknown 的时候先收虚调用。
        let dispatched_voided =
            VirtualDispatchFolding::apply(voided.method, self.dispatch_ref(), self.abi_ref());
        method_after_masked = if dispatched_voided.folded > 0
            && FullySharedGenericAbi::is_fully_shared_generic_method(
                &dispatched_voided.method.method,
            ) {
            MethodInfoCallFolding::apply_with_resolvers(
            dispatched_voided.method,
            self.named(),
            self.abi_ref(),
            self.statics(),
            self.fields_arc(),
            self.dispatch_resolver.clone(),
        )
            .method
        } else {
            dispatched_voided.method
        };
        // 帧变量恢复会把溢出的 MethodInfo* 收成局部；在 FGS 折叠前先跑 RGCTX。
        if FullySharedGenericAbi::is_fully_shared_generic_method(&method_after_masked.method) {
            method_after_masked =
                RgctxTypeFolding::apply(method_after_masked, self.statics()).method;
        }
        passes.lap("beforeHelpers");
        let helpers = RuntimeHelperCallFolding::apply(
            method_after_masked,
            self.statics(),
            self.field_initializer_data_ref(),
        );
        passes.lap("runtimeHelperCallFolding");
        lower_trace.trace("helpers", Some(&helpers.method), cancellation_token);
        passes.lap("lt.helpers");
        let shared_fields = SharedGenericFieldFolding::apply(helpers.method, self.fields());
        lower_trace.trace(
            "sharedFields",
            Some(&shared_fields.method),
            cancellation_token,
        );
        passes.lap("lt.sharedFields");
        // 完整泛型共享的 T 只以数据指针出现：换回 C# 的值。
        let stack_slots = if FullySharedGenericAbi::is_fully_shared_generic_method(
            &shared_fields.method.method,
        ) {
            Some(stack_parameter_slots_hashmap(
                &shared_fields.method,
                self.abi_ref(),
                self.fields(),
            ))
        } else {
            None
        };
        let shared_values = FullySharedValueFolding::apply(
            StackArgumentBinding::drop_dead_negative_offset_frame_stores(
                StackArgumentBinding::drop_hidden_method_info_stores(shared_fields.method.clone()),
            ),
            self.statics(),
            stack_slots.as_ref(),
        );
        let shared_values_method = if shared_values.folded > 0 {
            DeadLocalElimination::apply(shared_values.method)
        } else {
            shared_values.method
        };
        let _ = &shared_fields;
        lower_trace.trace(
            "sharedValues",
            Some(&shared_values_method),
            cancellation_token,
        );
        passes.lap("lt.sharedValues");
        // 共享泛型的 InitRgctx 有时要等 MethodInfo 名字落地才看得出。
        let class_ready_after_helpers = ClassInitGuardFolding::apply(shared_values_method);
        lower_trace.trace(
            "classReadyAfterHelpers",
            Some(&class_ready_after_helpers.method),
            cancellation_token,
        );
        passes.lap("lt.classReadyAfterHelpers");
        let emptied_after_helpers =
            ArrayEmptyFolding::apply(class_ready_after_helpers.method, self.statics());
        lower_trace.trace(
            "emptiedAfterHelpers",
            Some(&emptied_after_helpers.method),
            cancellation_token,
        );
        passes.lap("lt.emptiedAfterHelpers");
        // array_new 收成 new T[n] 之后，把 T[] 写回去。
        let typed_arrays = ArrayLocalRetyping::apply(emptied_after_helpers.method, self.fields());
        lower_trace.trace(
            "typedArrays",
            Some(&typed_arrays.method),
            cancellation_token,
        );
        passes.lap("lt.typedArrays");
        let copies_after_arrays = ValueTypeCopyFolding::apply(typed_arrays.method, self.fields());
        lower_trace.trace(
            "copiesAfterArrays",
            Some(&copies_after_arrays.method),
            cancellation_token,
        );
        passes.lap("lt.copiesAfterArrays");
        let loaded_after_arrays =
            self.fold_access_paths_then_legacy(copies_after_arrays.method, true, true, true);
        passes.lap("accessPathsAfterArrays");
        lower_trace.trace(
            "loadedAfterArrays",
            Some(&loaded_after_arrays),
            cancellation_token,
        );
        passes.lap("lt.loadedAfterArrays");
        let stack_ctors_after_arrays =
            StackValueTypeCtorFolding::apply(loaded_after_arrays, self.fields());
        passes.lap("stackValueTypeCtorFolding");
        // 栈上值类型往返收成直接用 v。
        let spilled = self.stack_slot_forwarding(
            stack_ctors_after_arrays.method,
            false,
            Some(&own_frame_reads),
        );
        passes.lap("stackSlotForwardingAfterArrays");
        lower_trace.trace("spilledAfterArrays", Some(&spilled), cancellation_token);
        passes.lap("lt.spilledAfterArrays");
        // 字段赋值收成之后，整数位型才看得到目标是 float。
        let literals = ConstantPoolFolding::apply(
            spilled,
            self.constants_ref(),
            self.abi_ref(),
            self.fields(),
            false,
        );
        let tables_again = ConstantLookupFolding::apply(
            literals,
            self.constants_ref(),
            self.usage_addresses_ref(),
            self.jump_tables.as_ref(),
        );
        // 字段写入后的 GC 写屏障必须先按形状拿掉。
        let writebacks =
            khymics_passes::semantics::writeback_folding::apply_result(tables_again, self.fields());
        lower_trace.trace("writebacks", Some(&writebacks.method), cancellation_token);
        passes.lap("lt.writebacks");
        // 被调方不读 this 的接收者按证据认回来。
        let writebacks_blocks = writebacks.method.blocks.clone();
        let writebacks_folded = writebacks.folded > 0;
        let dead_receivers =
            DeadReceiverFolding::apply(writebacks.method.clone(), self.fields(), false);
        lower_trace.trace(
            "placeholderFields",
            Some(&dead_receivers),
            cancellation_token,
        );
        passes.lap("lt.placeholderFields");
        // 显示类 + 委托构造折回 lambda。
        let closures =
            DisplayClassLambdaFolding::apply(dead_receivers.clone(), self.closures_ref());
        lower_trace.trace("closures", Some(&closures.method), cancellation_token);
        passes.lap("lt.closures");
        // 静态 lambda 的 <>c.__9__N 缓存。
        let cached = LambdaCacheCellFolding::apply(closures.method, false);
        passes.lap("lt.lambdaCache");
        // async 启动方法折回 await 方法体。
        let semantics_switches = self.switch_provider();
        let async_methods = AsyncStateMachineFolding::apply(
            cached.method,
            self.closures_ref(),
            self.fields(),
            semantics_switches
                .as_ref()
                .map(|provider| provider as &dyn ISwitchStructureProvider),
        );
        passes.lap("lt.asyncSM");
        let iterators = IteratorStateMachineFolding::apply(
            async_methods.method.clone(),
            self.closures_ref(),
            semantics_switches
                .as_ref()
                .map(|provider| provider as &dyn ISwitchStructureProvider),
            self.fields(),
        );
        passes.lap("lt.iteratorSM");
        let ready_host = ClassInitGuardFolding::apply(iterators.method.clone());
        lower_trace.trace("iterators", Some(&ready_host.method), cancellation_token);
        passes.lap("lt.classInitGuard");
        // 状态机 / 闭包 / 写屏障实际改动了方法体时才进入宿主重折。
        let state_machine_inlined = async_methods.folded > 0 || iterators.folded > 0;
        let host_lowering_changed = state_machine_inlined
            || closures.folded > 0
            || cached.folded > 0
            || writebacks_folded
            || writebacks_blocks != dead_receivers.blocks
            || ready_host.folded > 0;
        let mut cached_host_method = if host_lowering_changed {
            // Trace 回调裹一层 LowerTrace（C# 的本地函数）。
            let mut trace = LowerTrace {
                address,
                clock: Instant::now(),
                trace: trace_enabled,
                traced_local,
                dump_stages: lower_trace.dump_stages.clone(),
                trace_def_use: lower_trace.trace_def_use,
                moved_reads: None,
                call_signature: lower_trace.call_signature.clone(),
                last_signatures: HashMap::new(),
                undefined_before: None,
                rendered_before: None,
                latest: None,
            };
            let host = self.fold_host_after_state_machine_or_closures(
                ready_host.method,
                state_machine_inlined,
                &own_frame_reads,
                &mut trace,
                cancellation_token,
            );
            lower_trace.last_signatures = trace.last_signatures;
            host
        } else {
            ready_host.method
        };
        passes.lap("foldHostAfterSM");
        // 内联掉的 GetXxx / SetXxx 折回调用；内联无参构造体按构造函数自己的体删掉。
        cached_host_method = CalleeOutliningFolding::drop_inlined_constructors(
            cached_host_method,
            self.callees_ref(),
        );
        passes.lap("dropInlinedCtors");
        // 把一颗值的字段全写成零就是 default(T)。
        let zeroed_whole = WholeValueZeroing::apply(
            cached_host_method,
            self.fields_arc(),
            self.trivial_constructors_ref(),
        );
        lower_trace.trace(
            "zeroedWhole",
            Some(&zeroed_whole.method),
            cancellation_token,
        );
        passes.lap("lt.zeroedWhole");
        passes.lap("zeroedWhole");
        // 在属性 setter 折回之前先清掉死字段写。
        cached_host_method = DeadFrameStoreElimination::apply(zeroed_whole.method);
        passes.lap("deadFrameStoreElimination");
        let getters = InlinedGetterFolding::apply(
            cached_host_method,
            self.getters_ref(),
            self.accessor_policy_ref(),
            self.fields(),
        );
        passes.lap("inlinedGetterFolding");
        let setters = InlinedSetterFolding::apply(
            getters.method,
            self.getters_ref(),
            self.accessor_policy_ref(),
            self.fields(),
        );
        passes.lap("inlinedSetterFolding");
        // 内联掉的转发方法折回那个原样转发的方法。
        let forwarders = InlinedForwarderFolding::apply(setters.method, self.accessor_policy_ref());
        passes.lap("inlinedForwarderFolding");
        let shared = SharedGenericUseFolding::apply(forwarders.method);
        passes.lap("sharedGenericUseFolding");
        lower_trace.trace("shared", Some(&shared.method), cancellation_token);
        passes.lap("lt.shared");
        // 定型里漏着枚举占位的局部，按装进去的值统一出闭合的枚举。
        let enum_placeholders = SharedEnumPlaceholderLocals::apply(shared.method, self.fields());
        lower_trace.trace(
            "enumPlaceholders",
            Some(&enum_placeholders),
            cancellation_token,
        );
        passes.lap("lt.enumPlaceholders");
        // Singleton<T>.Instance 这一趟才把接收者定成 T：虚调用再认一次。
        let dispatched_shared =
            VirtualDispatchFolding::apply(enum_placeholders, self.dispatch_ref(), self.abi_ref());
        lower_trace.trace(
            "dispatchShared",
            Some(&dispatched_shared.method),
            cancellation_token,
        );
        passes.lap("lt.dispatchShared");
        let eulers = QuaternionEulerFolding::apply(
            dispatched_shared.method,
            self.method_declarations_send(),
        );
        let products = QuaternionMultiplyFolding::apply(eulers.method);
        // 检查一去留下的死局部收掉；再折一次表达式。
        let cleaned = DeadLocalElimination::apply(products.method);
        lower_trace.trace("dce2", Some(&cleaned), cancellation_token);
        passes.lap("lt.dce2");
        // 条件收成 `== null`，隐式空检查才认得出。
        let compared = ConditionCodeFolding::apply(cleaned);
        let elided_again = ImplicitCheckFolding::apply(compared);
        let inlined = SingleUseForwardSubstitution::apply(elided_again);
        // 代入会把 GetComponents() 收进 new List<T>(…)：补回共享查询的 method inst。
        let shared_late = SharedGenericUseFolding::apply(inlined);
        let dispatched_late =
            VirtualDispatchFolding::apply(shared_late.method, self.dispatch_ref(), self.abi_ref());
        lower_trace.trace(
            "dispatchLate",
            Some(&dispatched_late.method),
            cancellation_token,
        );
        passes.lap("lt.dispatchLate");
        // 分派解出之后接第二返回寄存器字与 HFA 元素。
        let bound_results =
            CallResultRegisterBinding::apply(dispatched_late.method, self.abi_ref(), self.fields());
        let late_lanes =
            LateSecondReturnLaneFolding::apply(bound_results.method, self.abi_ref(), false);
        let late_elements =
            LateHfaReturnElementFolding::apply(late_lanes.method, self.abi_ref(), self.fields())
                .method;
        let late_whole = if late_lanes.folded > 0 || bound_results.bound > 0 {
            RegisterValueConstructionFolding::apply(late_elements, self.fields()).method
        } else {
            late_elements
        };
        let recounted = CollectionAddFolding::apply(
            CollectionCountFolding::apply(
                ConstantPoolFolding::apply(
                    late_whole,
                    self.constants_ref(),
                    self.abi_ref(),
                    self.fields(),
                    false,
                ),
                self.fields(),
            )
            .method,
            self.fields_arc(),
        );
        lower_trace.trace("recounted", Some(&recounted.method), cancellation_token);
        passes.lap("lt.recounted");
        let bases = BaseInstanceCallFolding::apply(
            ConditionCodeFolding::apply(recounted.method),
            self.dispatch_ref(),
        );
        lower_trace.trace("bases", Some(&bases.method), cancellation_token);
        passes.lap("lt.bases");
        let helpers_after_headers =
            RuntimeHelperCallFolding::apply(bases.method, self.statics(), None);
        lower_trace.trace(
            "helpersLate",
            Some(&helpers_after_headers.method),
            cancellation_token,
        );
        passes.lap("lt.helpersLate");
        let shared_fields_late =
            SharedGenericFieldFolding::apply(helpers_after_headers.method, self.fields());
        lower_trace.trace(
            "sharedFieldsLate",
            Some(&shared_fields_late.method),
            cancellation_token,
        );
        passes.lap("lt.sharedFieldsLate");
        let copies_late = ValueTypeCopyFolding::apply(shared_fields_late.method, self.fields());
        lower_trace.trace("copiesLate", Some(&copies_late.method), cancellation_token);
        passes.lap("lt.copiesLate");
        let byrefs_late = StackByRefFolding::apply(copies_late.method, self.fields());
        lower_trace.trace("byrefsLate", Some(&byrefs_late.method), cancellation_token);
        passes.lap("lt.byrefsLate");
        let framed_late = FramePointerAddressFolding::apply(byrefs_late.method);
        lower_trace.trace("framedLate", Some(&framed_late.method), cancellation_token);
        passes.lap("lt.framedLate");
        let field_by_refs_late = ByRefFieldAddressFolding::apply(framed_late.method, self.fields());
        lower_trace.trace(
            "fieldByRefsLate",
            Some(&field_by_refs_late.method),
            cancellation_token,
        );
        passes.lap("lt.fieldByRefsLate");
        let sincos_late = SinCosFolding::apply(field_by_refs_late.method, false);
        let modf_late = ModfFolding::apply(sincos_late.method);
        // 单寄存器结构体被当访存基址：先换成 0 号字段。
        let pointer_bases = FirstFieldProjectionFolding::apply_pointer_bases(
            modf_late.method,
            self.value_type_parts_ref(),
        );
        let scalar_slots =
            ScalarAddressSlotFolding::apply(pointer_bases.method, self.value_type_parts_ref());
        // NativeArray<T> 的 m_Buffer 上读写整颗元素：写回 `a[i]`。
        let native_elements = NativeArrayElementFolding::apply(scalar_slots.method, self.fields());
        // 各条来路各算一次元素字段的地址：统一成「新数组局部 + 同一下标」再折写。
        let stored_late = self.fold_access_paths_then_legacy(
            AddressPhiElementFactoring::apply(native_elements, self.fields()).method,
            true,
            false,
            true,
        );
        lower_trace.trace("storedLate", Some(&stored_late), cancellation_token);
        passes.lap("lt.storedLate");
        let writebacks_late = WritebackFolding::apply(stored_late, self.fields());
        passes.lap("ap.writebacks");
        // 字段写回都收完了：仍留着的写屏障与初始化语句删掉。
        let barriers_late = BoundHelperFolding::apply_late(writebacks_late);
        passes.lap("ap.boundHelperLate");
        let atomics_late = BoundHelperFolding::fold_atomics(barriers_late.method, self.fields());
        passes.lap("ap.atomicsLate");
        let mut after_atomics = atomics_late.method;
        if atomics_late.folded > 0 {
            // 原子交换折出具体委托类型后补全 Invoke 返回类型并接回第二字。
            let refined = DelegateInvokeFolding::apply(
                after_atomics,
                self.dispatch_ref(),
                self.delegate_signatures_ref(),
                self.fields(),
            );
            let bound =
                CallResultRegisterBinding::apply(refined.method, self.abi_ref(), self.fields());
            after_atomics =
                LateSecondReturnLaneFolding::apply(bound.method, self.abi_ref(), false).method;
        }
        passes.lap("ap.delegateLate");
        let loaded_late = self.fold_access_paths_then_legacy(after_atomics, false, true, true);
        passes.lap("accessPathsLate");
        lower_trace.trace("loadedLate", Some(&loaded_late), cancellation_token);
        passes.lap("lt.loadedLate");
        let rgctx_late = RgctxTypeFolding::apply(loaded_late, self.statics());
        passes.lap("qel.rgctxLate");
        // 晚一趟 store 才露出「字段 = object_new」随后又被盖住。
        let allocated_late =
            AllocationCtorFolding::apply(rgctx_late.method, self.named(), self.fields());
        passes.lap("qel.allocatedLate");
        // object_new() + .ctor(T[]) 常在这一趟才收成 new List<T>(GetComponents())。
        let shared_after_alloc = SharedGenericUseFolding::apply(allocated_late.method);
        passes.lap("qel.sharedAfterAlloc");
        let added_late = CollectionAddFolding::apply(shared_after_alloc.method, self.fields_arc());
        passes.lap("qel.addedLate");
        // 晚一趟才折出的宽值类型 Add，栈槽还没收成 T 局部。
        let byrefs_after_add = StackByRefFolding::apply(added_late.method, self.fields());
        passes.lap("qel.byrefsAfterAdd");
        let closures_late =
            DisplayClassLambdaFolding::apply(byrefs_after_add.method, self.closures_ref());
        passes.lap("qel.closuresLate");
        lower_trace.trace(
            "closuresLate",
            Some(&closures_late.method),
            cancellation_token,
        );
        passes.lap("lt.closuresLate");
        // 晚一趟字段读才把 HFA lane 收成 .z：公开 API 再认一次。
        let eulers_late =
            QuaternionEulerFolding::apply(closures_late.method, self.method_declarations_send());
        passes.lap("quaternionEulerLate");
        // 算术结果的定型要在最后收，不然 float 三元会落成 long 局部。
        let clobbered_late = CallResultClobberFolding::apply(eulers_late.method, false);
        passes.lap("callResultClobberLate");
        let constructed_late = HfaValuePacking::rewrite_constructed(
            clobbered_late.method,
            self.abi_ref(),
            self.value_type_parts_ref(),
        );
        passes.lap("hfaValuePackingConstructedLate");
        // 晚一趟 HFA 才长出 load.compound_part；字段名再收一次。
        let loaded_after_hfa =
            self.fold_access_paths_then_legacy(constructed_late, false, true, false);
        passes.lap("accessPathsAfterHfa");
        // HFA 可能把已折好的 `as T` 再拆成 compound_part(..., 0)：先收指针 lane。
        let helpers_after_hfa =
            RuntimeHelperCallFolding::apply(loaded_after_hfa, self.statics(), None);
        passes.lap("runtimeHelperAfterHfa");
        // HFA × 标量才收成 `v * Deg2Rad`。
        let eulers_after_hfa = QuaternionEulerFolding::apply(
            helpers_after_hfa.method,
            self.method_declarations_send(),
        );
        passes.lap("quaternionEulerAfterHfa");
        let products_after_hfa = QuaternionMultiplyFolding::apply(eulers_after_hfa.method);
        passes.lap("quaternionMultiplyAfterHfa");
        lower_trace.trace(
            "quatLate",
            Some(&products_after_hfa.method),
            cancellation_token,
        );
        passes.lap("lt.quatLate");
        // Euler 的 HFA 返回会被拆进 callee-saved；代入之后才能收成 q。
        let inlined_after_euler = SingleUseForwardSubstitution::apply(products_after_hfa.method);
        passes.lap("singleUseForwardSubstitution");
        let constructed_after_euler = HfaValuePacking::rewrite_constructed(
            inlined_after_euler,
            self.abi_ref(),
            self.value_type_parts_ref(),
        );
        passes.lap("hfaValuePackingLate");
        let strength_late = IntegerStrengthFolding::apply(constructed_after_euler);
        passes.lap("integerStrengthLate");
        let clamped_late = FloatClampFolding::apply(strength_late.method, false);
        passes.lap("floatClampLate");
        let ieee_late = Arm64IeeeFloatFolding::apply(clamped_late.method);
        passes.lap("arm64IeeeFloatLate");
        let magnitudes_late =
            Vector3MagnitudeFolding::apply(ieee_late.method, self.magnitude_declarations_ref());
        passes.lap("vector3MagnitudeLate");
        let tables_late = ConstantLookupFolding::apply(
            magnitudes_late.method,
            self.constants_ref(),
            self.usage_addresses_ref(),
            self.jump_tables.as_ref(),
        );
        passes.lap("constantLookupLate");
        // HFA 打包、IEEE 折叠之后还会再露出 compare.f + condition.mi。
        let conditions_late = ConditionCodeFolding::apply(tables_late);
        passes.lap("conditionCodeLate");
        // 引用数组写入前的 IsInst 是 codegen，不是用户转型。
        let type_checked = ArrayElementTypeCheckFolding::apply(conditions_late);
        let typed_late = ArrayLocalRetyping::apply(type_checked.method, self.fields());
        // Peek / 字段已是引用时，callee-saved 上那格整数就是那个对象。
        let references_late = ReferenceLocalRetyping::apply(typed_late.method, self.fields());
        let type_checked_again = ArrayElementTypeCheckFolding::apply(references_late);
        let elided_late = ImplicitCheckFolding::apply(type_checked_again.method);
        // 检查臂剥光之后两边空空汇合的分叉直接改成 goto。
        let trivial_branches = EmptyBranchCollapse::fold_trivial_branches(elided_late).0;
        passes.lap("implicitCheckAndBranchCollapseLate");
        lower_trace.trace("elidedLate", Some(&trivial_branches), cancellation_token);
        passes.lap("lt.elidedLate");
        // 晚一趟 store 会重新收成状态机字段；形参拷贝等字段读折完再收。
        let refined_late = IteratorStateMachineFolding::refine(&trivial_branches);
        let state_fields_late =
            UnassignedStateMachineFieldFolding::apply(refined_late, self.fields());
        let enumerators_late = EnumeratorUseFolding::apply(state_fields_late.method, self.fields());
        passes.lap("sf.enumeratorsLate");
        lower_trace.trace(
            "enumeratorsLate",
            Some(&enumerators_late.method),
            cancellation_token,
        );
        passes.lap("lt.enumeratorsLate");
        // Current 折完接收者才是 T；tag / 字段偏移才对得上布局。
        passes.lap("sf.accessPathsAfterEnum");
        let loaded_after_enumerators =
            self.fold_access_paths_then_legacy(enumerators_late.method, false, true, true);
        lower_trace.trace(
            "dbgLoadedAfterEnum",
            Some(&loaded_after_enumerators),
            cancellation_token,
        );
        passes.lap("lt.dbgLoadedAfterEnum");
        let copied_late = IdentityCopyFolding::apply(loaded_after_enumerators);
        passes.lap("sf.identityCopyLate");
        lower_trace.trace("dbgCopiedLate", Some(&copied_late), cancellation_token);
        passes.lap("lt.dbgCopiedLate");
        lower_trace.trace("dbgNullChecks", Some(&copied_late), cancellation_token);
        passes.lap("lt.dbgNullChecks");
        // 末趟字段名稳定之后再收一次 magnitude 与 Hamilton 积。
        let magnitudes_final =
            Vector3MagnitudeFolding::apply(copied_late, self.magnitude_declarations_ref());
        // GetPoint / 位移：三分量写回收成 `a + b * t`。
        let linear_final = Vector3ArithmeticFolding::apply(magnitudes_final.method);
        let products_final = QuaternionMultiplyFolding::apply(linear_final.method);
        passes.lap("sf.vectorQuatFinal");
        lower_trace.trace(
            "quatFinal",
            Some(&products_final.method),
            cancellation_token,
        );
        passes.lap("lt.quatFinal");
        let spilled_final =
            self.stack_slot_forwarding(products_final.method, false, Some(&own_frame_reads));
            passes.lap("sf.slotForwardFinal");
        lower_trace.trace("dbgSpilledFinal", Some(&spilled_final), cancellation_token);
        passes.lap("lt.dbgSpilledFinal");
        let byrefs_final = StackByRefFolding::apply(spilled_final, self.fields());
        passes.lap("sf.byrefsFinal");
        lower_trace.trace(
            "dbgByrefsFinal",
            Some(&byrefs_final.method),
            cancellation_token,
        );
        passes.lap("lt.dbgByrefsFinal");
        let stored_final =
            self.fold_access_paths_then_legacy(byrefs_final.method, true, false, false);
        passes.lap("sf.accessPathsStoredFinal");
        lower_trace.trace("dbgStoredFinal", Some(&stored_final), cancellation_token);
        passes.lap("lt.dbgStoredFinal");
        // 偏移落在值类型字段内部的读写：先找包住它的结构体字段再往里找。
        let nested_fields = NestedValueFieldFolding::apply(stored_final, self.fields());
        passes.lap("sf.nestedFields");
        lower_trace.trace(
            "dbgNestedOnly",
            Some(&nested_fields.method),
            cancellation_token,
        );
        passes.lap("lt.dbgNestedOnly");
        // 整颗抄写后剩下的 `x.f = s.f` 是多余的。
        let field_copies_dropped =
            RedundantFieldCopyFolding::apply(nested_fields.method, self.fields());
        passes.lap("sf.redundantFieldCopyLate");
        // 晚到的嵌套字段也可能是被内联的 getter 读的私有字段：再折一次。
        let getters_late = InlinedGetterFolding::apply(
            field_copies_dropped.method,
            self.getters_ref(),
            self.accessor_policy_ref(),
            self.fields(),
        );
        lower_trace.trace(
            "nestedFields",
            Some(&getters_late.method),
            cancellation_token,
        );
        passes.lap("lt.nestedFields");
        // Current / KeyValuePair.Value 这会儿才具名；再读一次字段。
        passes.lap("sf.inlinedGetterLate");
        let loaded_after_getters =
            self.fold_access_paths_then_legacy(getters_late.method, false, true, true);
        // 末趟把 `this+24` 收成 `<model>k__BackingField` 之后，走进 Settings.curves。
        passes.lap("sf.accessPathsAfterGetters");
        let nested_late = NestedValueFieldFolding::apply(loaded_after_getters, self.fields());
        passes.lap("sf.nestedLate");
        let counted_final = CollectionCountFolding::apply(nested_late.method, self.fields());
        passes.lap("sf.countedFinal");
        let framed_final = FramePointerAddressFolding::apply(counted_final.method);
        // 帧地址收成 `sp + N` 之后，`load(addr)` 才能对上那次 spill。
        passes.lap("sf.framePointerFinal");
        let spilled_after_frame =
            self.stack_slot_forwarding(framed_final.method, true, Some(&own_frame_reads));
        passes.lap("sf.slotForwardAfterFrame");
        let sincos_final = SinCosFolding::apply(spilled_after_frame, true);
        passes.lap("sf.sincosFinal");
        let modf_final = ModfFolding::apply(sincos_final.method);
        lower_trace.trace("modfFinal", Some(&modf_final.method), cancellation_token);
        passes.lap("lt.modfFinal");
        // 最后这趟条件码才会把 `cmp wzr, wzr; cset` 收成 `0 != 0`。
        passes.lap("sf.modfFinal");
        let strength_final = IntegerStrengthFolding::apply(modf_final.method);
        lower_trace.trace(
            "strengthFinal",
            Some(&strength_final.method),
            cancellation_token,
        );
        passes.lap("lt.strengthFinal");
        // magnitude 新造的 getter 链与已有的 up 合并：与 IdentityCopy 轮着跑。
        passes.lap("sf.integerStrengthFinal");
        let getters_cse = fold_repeated_getters(strength_final.method);
        lower_trace.trace("gettersCse", Some(&getters_cse), cancellation_token);
        passes.lap("lt.gettersCse");
        passes.lap("sf.gettersCse");
        let type_handles = TypeHandleFolding::apply(getters_cse);
        lower_trace.trace(
            "typeHandles",
            Some(&type_handles.method),
            cancellation_token,
        );
        passes.lap("lt.typeHandles");
        // typeof(T) 落地之后：静态字段基址与装箱形态都变了，再折一次。
        passes.lap("sf.typeHandles");
        let loads_after_typeof = self.fold_after_resolved_type_handles(type_handles.method);
        passes.lap("sf.foldAfterResolvedTypeHandles");
        let helpers_after_typeof =
            RuntimeHelperCallFolding::apply(loads_after_typeof, self.statics(), None);
        lower_trace.trace(
            "helpersAfterTypeof",
            Some(&helpers_after_typeof.method),
            cancellation_token,
        );
        passes.lap("lt.helpersAfterTypeof");
        passes.lap("sf.runtimeHelperAfterTypeof");
        let boxed_late = BoxedInstanceCallFolding::apply(helpers_after_typeof.method);
        lower_trace.trace("boxedLate", Some(&boxed_late.method), cancellation_token);
        passes.lap("lt.boxedLate");
        // `cbz w0` 之后的 0 分支里汇合局部拷的那颗值就是 0：先写回常量。
        passes.lap("sf.boxedLate");
        let edge_copies =
            EdgeEqualityCopyFolding::apply(boxed_late.method, self.jump_tables.as_ref());
        lower_trace.trace("edgeCopies", Some(&edge_copies.method), cancellation_token);
        passes.lap("lt.edgeCopies");
        // 共用 return 的 0/1 旗标按入边拆成各出口的 return 常量。
        let split_returns = EdgeConstantReturnSplitting::apply(edge_copies.method);
        passes.lap("sf.edgeCopies");
        let bool_flags = BooleanReturnFlagFolding::apply(split_returns.method);
        // bool 旗标定型之后，菱形上的 `x=true; goto; return x` 收成各臂 return。
        passes.lap("sf.booleanReturnFlag");
        let returns = ReturnJoinFolding::apply(bool_flags.method);
        lower_trace.trace("returns", Some(&returns.method), cancellation_token);
        passes.lap("lt.returns");
        // 汇合点上的两格寄存器值：各条来路上两格都是同一颗值时先收成那颗值。
        passes.lap("sf.returns");
        let joined_lanes =
            JoinedRegisterLaneFolding::apply(returns.method, self.fields(), self.abi_ref());
        passes.lap("sf.joinedRegisterLane");
        let constructed_before_lanes =
            RegisterValueConstructionFolding::apply(joined_lanes.method, self.fields());
        // 两寄存器值类型的 return：lane 链按字段偏移拆成 tmp.f = v。
        passes.lap("sf.registerValueConstruction");
        let lane_returns = RegisterLaneReturnFieldFolding::apply(
            constructed_before_lanes.method,
            self.fields(),
            self.abi_ref(),
        );
        lower_trace.trace(
            "laneReturns",
            Some(&lane_returns.method),
            cancellation_token,
        );
        passes.lap("lt.laneReturns");
        // lane 拆成 tmp.f = src.f 之后，整颗就是 src（必须在 DCE 之前认）。
        // C# 把同时实现 IValueTypePartLookup 的 _fieldLookup 传进去；Rust 的
        // IInstanceFieldLookup 面没有布局序号入口，必须显式给部件表，否则
        // required_members 恒为空、整颗拷贝分支永远不触发。
        passes.lap("sf.laneReturns");
        let reconstructed = match self.value_type_parts_ref() {
            Some(parts) => {
                ValueTypeReconstructFolding::apply_with_parts(lane_returns.method, parts)
            }
            None => ValueTypeReconstructFolding::apply(lane_returns.method, self.fields()),
        };
        // HFA leftover 可能让分量局部多一次死使用，先 DCE 再代入。
        passes.lap("sf.valueTypeReconstruct");
        let cleaned_final = DeadLocalElimination::apply(reconstructed.method);
        lower_trace.trace("dce3", Some(&cleaned_final), cancellation_token);
        passes.lap("lt.dce3");
        passes.lap("sf.dce3");
        let state_fields_final =
            UnassignedStateMachineFieldFolding::apply(cleaned_final, self.fields());
        lower_trace.trace(
            "stateFieldsFinal",
            Some(&state_fields_final.method),
            cancellation_token,
        );
        passes.lap("lt.stateFieldsFinal");
        passes.lap("sf.stateFieldsFinal");
        let counted_after_dce =
            CollectionCountFolding::apply(state_fields_final.method, self.fields());
        lower_trace.trace(
            "countedAfterDce",
            Some(&counted_after_dce.method),
            cancellation_token,
        );
        passes.lap("lt.countedAfterDce");
        passes.lap("sf.countedAfterDce");
        let added_after_dce = CollectionAddFolding::apply(counted_after_dce.method, self.fields_arc());
        lower_trace.trace(
            "addedAfterDce",
            Some(&added_after_dce.method),
            cancellation_token,
        );
        passes.lap("lt.addedAfterDce");
        // 趁局部还在，把错绑的字段改回那颗引用。
        passes.lap("sf.addedAfterDce");
        let struct_heads = FirstFieldProjectionFolding::apply_mistyped_struct_heads(
            added_after_dce.method,
            self.value_type_parts_ref(),
            self.fields(),
        );
        lower_trace.trace(
            "structHeads",
            Some(&struct_heads.method),
            cancellation_token,
        );
        passes.lap("lt.structHeads");
        passes.lap("sf.firstFieldProjection");
        let fields_forwarded = SingleUseFieldForwarding::apply(struct_heads.method);
        lower_trace.trace(
            "fieldsForwarded",
            Some(&fields_forwarded.method),
            cancellation_token,
        );
        passes.lap("lt.fieldsForwarded");
        // Unity 内联：Approximately / Vector3.normalized / Dot / Ray.GetPoint。
        passes.lap("sf.singleUseFieldForwarding");
        let approx = MathfApproximatelyFolding::apply(fields_forwarded.method);
        let mathf = MathFToMathfFolding::apply(approx.method, self.method_declarations_ref());
        let normalized = Vector3NormalizedFolding::apply(mathf.method);
        let dots = Vector3DotFolding::apply(normalized.method, self.abi_ref());
        let get_point = RayGetPointFolding::apply(dots.method);
        lower_trace.trace("unityMath", Some(&get_point.method), cancellation_token);
        passes.lap("lt.unityMath");
        // Dot 会留下死局部，先 DCE 再认 Plane.Raycast。
        passes.lap("sf.unityMath");
        let cleaned_unity = DeadLocalElimination::apply(get_point.method);
        lower_trace.trace("dceUnity", Some(&cleaned_unity), cancellation_token);
        passes.lap("lt.dceUnity");
        passes.lap("sf.dceUnity");
        let sunk = OverwrittenInitSinking::apply(cleaned_unity);
        lower_trace.trace("sunk", Some(&sunk), cancellation_token);
        passes.lap("lt.sunk");
        // 数组元素上的冗余字段写要在字段拷贝传播之前删掉。
        passes.lap("sf.overwrittenInitSinking");
        let redundant_fields_late = RedundantFieldCopyFolding::apply(sunk, self.fields());
        lower_trace.trace(
            "redundantFieldsLate",
            Some(&redundant_fields_late.method),
            cancellation_token,
        );
        passes.lap("lt.redundantFieldsLate");
        passes.lap("sf.redundantFieldsLate");
        let field_copies = FieldCopyPropagation::apply(redundant_fields_late.method, self.fields());
        lower_trace.trace(
            "fieldCopiesOnly",
            Some(&field_copies.method),
            cancellation_token,
        );
        passes.lap("lt.fieldCopiesOnly");
        passes.lap("sf.fieldCopiesOnly");
        let redundant_after_copies =
            RedundantFieldCopyFolding::apply(field_copies.method, self.fields());
        lower_trace.trace(
            "fieldCopies",
            Some(&redundant_after_copies.method),
            cancellation_token,
        );
        passes.lap("lt.fieldCopies");
        // 一种值类型整颗拷进另一种同样大小的值类型：按目标字段重建。
        passes.lap("sf.redundantFieldsAfterCopies");
        let reinterpreted = ValueTypeReinterpretation::apply(
            redundant_after_copies.method,
            self.fields(),
            self.method_declarations_ref(),
        );
        lower_trace.trace("reinterpreted", Some(&reinterpreted), cancellation_token);
        passes.lap("lt.reinterpreted");
        passes.lap("sf.valueTypeReinterpretation");
        let added_after_heads = CollectionAddFolding::apply(reinterpreted, self.fields_arc());
        passes.lap("sf.addedAfterHeads");
        let rgctx_final = RgctxTypeFolding::apply(added_after_heads.method, self.statics());
        // 末趟 RGCTX 才把 InitRgctx 钻石后的槽收成 typeof(T)。
        passes.lap("sf.rgctxFinal");
        let type_handles_late = TypeHandleFolding::apply(rgctx_final.method);
        passes.lap("sf.typeHandlesLate");
        let loads_after_typeof_late =
            self.fold_after_resolved_type_handles(type_handles_late.method);
        passes.lap("sf.foldAfterTypeofLate");
        let helpers_late =
            RuntimeHelperCallFolding::apply(loads_after_typeof_late, self.statics(), None);
        // typeof(T) 在 TypeHandle 之后才稳定。委托构造收成 NewObject 后再跑 lambda。
        passes.lap("sf.helpersLate");
        let allocated_final =
            AllocationCtorFolding::apply(helpers_late.method, self.named(), self.fields());
        passes.lap("sf.allocationCtorFinal");
        let class_ready_final = ClassInitGuardFolding::apply(allocated_final.method);
        passes.lap("sf.classReadyFinal");
        let empty_final = ArrayEmptyFolding::apply(class_ready_final.method, self.statics());
        passes.lap("sf.arrayEmptyFinal");
        let closures_final =
            DisplayClassLambdaFolding::apply(empty_final.method, self.closures_ref());
        passes.lap("sf.displayClassLambdaFinal");
        let cached_final = LambdaCacheCellFolding::apply(closures_final.method, false);
        passes.lap("sf.lambdaCacheCellFinal");
        let shared_final = SharedGenericUseFolding::apply(cached_final.method);
        // 末趟共享泛型才把 Singleton<T>.Instance 的接收者写成 T：虚调用再认一次。
        passes.lap("sf.sharedGenericUseFinal");
        let dispatched_final =
            VirtualDispatchFolding::apply(shared_final.method, self.dispatch_ref(), self.abi_ref());
        lower_trace.trace(
            "dispatchFinal",
            Some(&dispatched_final.method),
            cancellation_token,
        );
        passes.lap("lt.dispatchFinal");
        // 末趟虚调用折完仍可能带着隐藏 MethodInfo*：再剥一次。
        passes.lap("sf.virtualDispatchFinal");
        let named_final = MethodInfoCallFolding::apply_with_resolvers(
            dispatched_final.method,
            self.named(),
            self.abi_ref(),
            self.statics(),
            self.fields_arc(),
            self.dispatch_resolver.clone(),
        );
        passes.lap("sf.methodInfoCallFinal");
        let shared_returns = SharedGenericReturnFolding::apply(named_final.method, self.fields());
        // Invoker 折成命名接口调用之后接口搜索还连在原调用上：再收一次。
        passes.lap("sf.sharedGenericReturnFinal");
        let leftover_search = VirtualDispatchFolding::apply(
            shared_returns.method,
            self.dispatch_ref(),
            self.abi_ref(),
        );
        // 去掉不再有人取用的 FloatRegisters 现场。
        passes.lap("sf.virtualDispatchAgain");
        let floats_released =
            SemanticExpressionMap::map_method(&leftover_search.method, &|expression: Arc<
                SemanticExpression,
            >| {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    float_registers, ..
                } = &expression.kind
                    && !float_registers.is_empty()
                {
                    let mut cleared = (*expression).clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        float_registers, ..
                    } = &mut cleared.kind
                    {
                        *float_registers = Arc::from(Vec::<SemanticExpression>::new());
                    }
                    return Arc::new(cleared);
                }
                expression
            });
        // 搜索钻石收掉之后再解一次帧槽。
        passes.lap("sf.floatsReleased");
        let named_after_search = MethodInfoCallFolding::apply_with_resolvers(
            floats_released,
            self.named(),
            self.abi_ref(),
            self.statics(),
            self.fields_arc(),
            self.dispatch_resolver.clone(),
        );
        // 晚趟虚派发与 invoker 定名后处理 FGS alloca 槽与返回值缓冲。
        passes.lap("sf.methodInfoCallAgain");
        let mut after_late_shared_values = named_after_search.method;
        if FullySharedGenericAbi::is_fully_shared_generic_method(&after_late_shared_values.method) {
            let slots = stack_parameter_slots_hashmap(
                &after_late_shared_values,
                self.abi_ref(),
                self.fields(),
            );
            let late_shared_values = FullySharedValueFolding::apply(
                after_late_shared_values,
                self.statics(),
                Some(&slots),
            );
            let late_folded = late_shared_values.folded;
            after_late_shared_values = late_shared_values.method;
            if late_folded > 0 {
                after_late_shared_values = DeadLocalElimination::apply(after_late_shared_values);
            }
        }
        after_late_shared_values =
            FullySharedCallerFolding::apply(after_late_shared_values, self.fields()).method;
        // 晚趟才露出来的 Dictionary ldp 要再走一遍 foreach 协议。
        passes.lap("sf.lateSharedValuesAndCaller");
        let enumerators_final =
            EnumeratorUseFolding::apply(after_late_shared_values, self.fields());
        passes.lap("sf.enumeratorFinal");
        let landing_pads_late = CxxLandingPadFolding::apply(enumerators_final.method);
        // 命名调用齐了之后把开放 T 的 sizeof / memcpy 收成普通 T 局部。
        passes.lap("sf.cxxLandingPadLate");
        let shared_slots =
            SharedGenericSlotFolding::apply(landing_pads_late.method, self.statics());
        passes.lap("sf.sharedGenericSlotFinal");
        let sizeof_types = SizeOfTypeFolding::apply(shared_slots.method, self.statics());
        passes.lap("sf.sizeOfTypeFinal");
        let shared_fields_final =
            SharedGenericFieldFolding::apply(sizeof_types.method, self.fields());
            passes.lap("sf.sharedGenericFieldFinal");
        lower_trace.trace(
            "sharedFieldsFinal",
            Some(&shared_fields_final.method),
            cancellation_token,
        );
        passes.lap("lt.sharedFieldsFinal");
        passes.lap("sharedFieldsFinalGroup");
        let expressions = AvailableExpressionCse::apply(shared_fields_final.method);
        passes.lap("availableExpressionCse");
        let cleaned_end = DeadLocalElimination::apply(expressions);
        passes.lap("dceEnd");
        let added_end = CollectionAddFolding::apply(cleaned_end, self.fields_arc());
        passes.lap("collectionAddFolding");
        let type_handles_end = TypeHandleFolding::apply(added_end.method);
        passes.lap("typeHandleFolding");
        let loads_after_typeof_end = self.fold_after_resolved_type_handles(type_handles_end.method);
        passes.lap("foldAfterResolvedTypeHandles");
        let helpers_end = RuntimeHelperCallFolding::apply(
            loads_after_typeof_end,
            self.statics(),
            self.field_initializer_data_ref(),
        );
        passes.lap("helpersAfterTypeof");
        let atomics_end = BoundHelperFolding::fold_atomics(helpers_end.method, self.fields());
        passes.lap("foldAtomics");
        // 对象头比类型写成 `o.GetType() == typeof(T)`（要在类检查之后）。
        let exact_types_end =
            RuntimeHelperCallFolding::fold_exact_type_tests(atomics_end.method, self.fields());
        passes.lap("foldExactTypeTests");
        // helper 具名之后 get_instance_field_data_pointer 才稳定。
        let shared_fields_after_helpers =
            SharedGenericFieldFolding::apply(exact_types_end, self.fields());
        passes.lap("sharedFieldsAfterHelpers");
        let copies_after_shared_fields =
            ValueTypeCopyFolding::apply(shared_fields_after_helpers.method, self.fields());
        passes.lap("copiesAfterSharedFields");
        let allocated_end = AllocationCtorFolding::apply(
            copies_after_shared_fields.method,
            self.named(),
            self.fields(),
        );
        passes.lap("allocationCtorFolding");
        let class_ready_end = ClassInitGuardFolding::apply(allocated_end.method);
        passes.lap("classReadyEnd");
        let empty_end = ArrayEmptyFolding::apply(class_ready_end.method, self.statics());
        passes.lap("emptyEnd");
        trace_stage("emptyEnd", &empty_end.method);
        let closures_end = DisplayClassLambdaFolding::apply(empty_end.method, self.closures_ref());
        passes.lap("displayClassLambdaFolding");
        trace_stage("closuresEnd", &closures_end.method);
        let cached_end = LambdaCacheCellFolding::apply(closures_end.method, false);
        passes.lap("lambdaCacheCellFolding");
        // 内联进来的泛型便捷重载 `M(typeof(T)) as T` 写回泛型调用。
        let generic_typeofs = GenericTypeofCallFolding::apply(cached_end.method, self.named());
        passes.lap("genericTypeofCallFolding");
        // 一枚寄存器既当整颗小结构体又当它的 0 号字段：改成 `x.First`。
        let projected =
            FirstFieldProjectionFolding::apply(generic_typeofs.0, self.value_type_parts_ref());
        passes.lap("firstFieldProjectionFolding");
        lower_trace.trace("projected", Some(&projected.method), cancellation_token);
        passes.lap("lt.projected");
        // LTO 死实参消除留下的接收者按继承链确定对不上就换回 this。
        let receivers = DeadReceiverFolding::apply(projected.method, self.fields(), false);
        trace_stage("receiversEnd", &receivers);
        let cursors = ArrayCursorFolding::apply(receivers, self.fields());
        lower_trace.trace("cursors", Some(&cursors.method), cancellation_token);
        passes.lap("lt.cursors");
        // get_Chars 常在末趟 getter CSE 才露出来；整宽相与之后再剥。
        let masks = IntegerWidthMaskFolding::apply(cursors.method, self.fields());
        lower_trace.trace("masks", Some(&masks.method), cancellation_token);
        passes.lap("lt.masks");
        let identity_copies = IdentityCopyFolding::apply(masks.method);
        lower_trace.trace("identityCopies", Some(&identity_copies), cancellation_token);
        passes.lap("lt.identityCopies");
        // 条件完全折成 Length 读的样子之后再认一遍隐式检查。
        let elided_end = ImplicitCheckFolding::apply(identity_copies);
        lower_trace.trace("elidedEnd", Some(&elided_end), cancellation_token);
        passes.lap("lt.elidedEnd");
        // 末趟才稳定的开帧在 FrameVariableRecovery 里补上。
        let framed_end = if self.fields().is_none() {
            elided_end
        } else {
            FrameVariableRecovery::apply(elided_end, self.fields(), self.jump_tables.as_ref())
                .method
        };
        lower_trace.trace("framedEnd", Some(&framed_end), cancellation_token);
        passes.lap("lt.framedEnd");
        let enumerators_end = EnumeratorUseFolding::apply(framed_end, self.fields());
        lower_trace.trace(
            "enumeratorsEnd",
            Some(&enumerators_end.method),
            cancellation_token,
        );
        passes.lap("lt.enumeratorsEnd");
        // 帧读都收成局部之后，没人读的帧格上的写删掉。
        let unread_frame =
            FrameAddressSlotFolding::remove_unread_stores(enumerators_end.method, self.fields());
        lower_trace.trace(
            "unreadFrame",
            Some(&unread_frame.method),
            cancellation_token,
        );
        passes.lap("lt.unreadFrame");
        let incoming_end = self.recover_incoming_stack_arguments(unread_frame.method);
        let landing_pads_end = CxxLandingPadFolding::apply(incoming_end);
        let final_method =
            UnassignedStateMachineFieldFolding::apply(landing_pads_end.method, self.fields())
                .method;
        lower_trace.trace("stateFieldsEnd", Some(&final_method), cancellation_token);
        passes.lap("lt.stateFieldsEnd");
        // sealed 强转展开的两臂合成一次赋值，删掉重复的那句。
        let null_guarded = RedundantFieldCopyFolding::drop_repeated_stores(
            NullGuardedCopyFolding::apply(final_method),
        )
        .method;
        lower_trace.trace("nullGuarded", Some(&null_guarded), cancellation_token);
        passes.lap("lt.nullGuarded");
        let collapsed = StraightLineMerge::apply(
            EmptyBranchCollapse::apply(null_guarded, self.jump_tables.as_ref()),
            self.jump_tables.as_ref(),
        );
        lower_trace.trace("collapsed", Some(&collapsed), cancellation_token);
        passes.lap("lt.collapsed");
        // 具名调用这时才带上 metadata 形参：只补这一类槽。
        let passed_by_value = if self.fields().is_none() {
            collapsed
        } else {
            FrameVariableRecovery::apply_passed_by_value(collapsed, self.fields()).method
        };
        trace_stage("x01_passedByValue", &passed_by_value);
        let shared_named = SharedGenericUseFolding::apply(passed_by_value);
        let shared_fields_named =
            SharedGenericFieldFolding::apply(shared_named.method, self.fields());
        let stack_ctors_named =
            StackValueTypeCtorFolding::apply(shared_fields_named.method, self.fields());
        let mut loaded_named = self.fold_after_resolved_type_handles(stack_ctors_named.method);
        loaded_named = FirstFieldProjectionFolding::apply_value_lifts(
            loaded_named,
            self.value_type_parts_ref(),
        )
        .method;
        // 具名 leftover / 泛型 T 闭合之后，两寄存器返回的 lane 链按字段拆。
        let lane_returns_named =
            RegisterLaneReturnFieldFolding::apply(loaded_named, self.fields(), self.abi_ref());
        // 晚到的 join 必须在 reconstruct 之前沉成各臂 return。
        let returns_named = ReturnJoinFolding::apply(lane_returns_named.method);
        let reconstructed_named = match self.value_type_parts_ref() {
            Some(parts) => ValueTypeReconstructFolding::apply_with_parts(returns_named.method, parts),
            None => ValueTypeReconstructFolding::apply(returns_named.method, self.fields()),
        };
        trace_stage("x02_reconstructedNamed", &reconstructed_named.method);
        let cleaned_named = DeadLocalElimination::apply(reconstructed_named.method);
        let shared_fields_last = SharedGenericFieldFolding::apply(cleaned_named, self.fields());
        let sizeof_last = SizeOfTypeFolding::apply(shared_fields_last.method, self.statics());
        let copies_last = ValueTypeCopyFolding::apply(sizeof_last.method, self.fields());
        // 具名 leftover 之后，NEON fcmgt+bif 才稳定成 Min/Max/Clamp。
        let ieee_named = Arm64IeeeFloatFolding::apply(copies_last.method);
        let clamped_named = FloatClampFolding::apply(ieee_named.method, true);
        let mathf_named =
            MathFToMathfFolding::apply(clamped_named.method, self.method_declarations_ref());
        // Clamp / 强度折完之后，1/30 这种分数才稳定出现在 float 用法上。
        let pooled_named = ConstantPoolFolding::apply(
            mathf_named.method,
            self.constants_ref(),
            self.abi_ref(),
            self.fields(),
            false,
        );
        trace_stage("x03_pooledNamed", &pooled_named);
        let packed_named = HfaValuePacking::rewrite_constructed(
            pooled_named,
            self.abi_ref(),
            self.value_type_parts_ref(),
        );
        // splat / 打包之后 Inf 冲洗才能消掉。
        let ieee_after_pack = Arm64IeeeFloatFolding::apply(packed_named);
        // insert nest 收成 ctor / 标量之后，三分量平方和才看得见字段。
        let magnitudes_named = Vector3MagnitudeFolding::apply(
            ieee_after_pack.method,
            self.magnitude_declarations_ref(),
        );
        // 字段写齐了之后，写槽 + AddWithResize 才能收成 Add。
        let added_named = CollectionAddFolding::apply(magnitudes_named.method, self.fields_arc());
        // lambda / 具名 leftover 之后，没用掉的 GetInvocationList 才稳定。
        let invoked_last = DelegateInvokeFolding::apply(
            added_named.method,
            self.dispatch_ref(),
            self.delegate_signatures_ref(),
            self.fields(),
        );
        trace_stage("x04_invokedLast", &invoked_last.method);
        // 共享泛型状态机的 1__state 常在末趟才露出来：必须在 Array.Empty 之前再收。
        let state_last =
            UnassignedStateMachineFieldFolding::apply(invoked_last.method, self.fields());
        // 末趟字段名齐了之后再走一遍嵌套值类型位移。
        let emptied = ArrayEmptyFolding::apply(
            RegisterPairPhiMerging::apply(
                RegisterValuePhiTyping::apply(UnreadValueLocalStores::apply(
                    BooleanShiftTyping::apply(SimdMaskTestFolding::apply(
                        LaneBeyondValueFolding::apply(
                            LaneInsertedValueFolding::apply(state_last.method, self.fields()),
                            self.fields(),
                        ),
                        self.constants_ref(),
                    )),
                )),
                self.fields(),
            )
            .method,
            self.statics(),
        )
        .method;
        let nested_last = NestedValueFieldFolding::apply(emptied.clone(), self.fields());
        let mut fielded = if nested_last.folded == 0 {
            nested_last.method
        } else {
            self.fold_access_paths_then_legacy(nested_last.method, false, true, false)
        };
        // 具名 leftover 之后 Peek / 形参类型才齐，整数里的类指针再写回一次。
        let references_last = khymics_passes::semantics::reference_local_retyping::apply_result(
            fielded,
            self.fields(),
        );
        fielded = if references_last.folded == 0 {
            references_last.method
        } else {
            self.fold_access_paths_then_legacy(references_last.method, false, true, true)
        };
        let scalar_slots_last =
            ScalarAddressSlotFolding::apply(fielded.clone(), self.value_type_parts_ref());
        fielded = scalar_slots_last.method.clone();
        let before_last_store_blocks = fielded.blocks.clone();
        fielded = self.fold_access_paths_then_legacy(fielded, true, false, false);
        if fielded.blocks != before_last_store_blocks || scalar_slots_last.folded > 0 {
            fielded = self.fold_access_paths_then_legacy(fielded, false, true, false);
        }
        // 结构体首字段改回 List 之后，元素写才变成 arr[i] = item。
        fielded = CollectionAddFolding::apply(fielded, self.fields_arc()).method;
        trace_stage("x05_emptied", &emptied);
        let fieldwise = FieldwiseValueCopyFolding::apply(fielded.clone());
        // 数组元素 / 字段写折成 arr[i].x 之后 ToPointer 没人读：不能只在真折过时 DCE。
        fielded = DeadLocalElimination::apply(if fieldwise.folded > 0 {
            fieldwise.method
        } else {
            fielded
        });
        trace_stage("x06_fielded", &fielded);
        fielded = ScalarSlotWideSpillFolding::apply(fielded);
        let (leftover, retyped_frame_spills) = HfaValuePacking::fold_leftover_lanes_with_retyped(
            fielded,
            self.abi_ref(),
            self.value_type_parts_ref(),
        );
        trace_stage("x07_leftover", &leftover);
        let products_after_lanes = QuaternionMultiplyFolding::apply(leftover);
        if self.fields().is_none() || retyped_frame_spills == 0 {
            return self.finish(products_after_lanes.method, request, cancellation_token);
        }
        trace_stage("x08_productsAfterLanes", &products_after_lanes.method);
        let recovered = FrameVariableRecovery::apply(
            products_after_lanes.method.clone(),
            self.fields(),
            self.jump_tables.as_ref(),
        );
        if recovered.folded == 0 {
            // 保留前一步已折好的四元数乘积，不能静默回退。
            return self.finish(products_after_lanes.method, request, cancellation_token);
        }
        let spilled_copies = ValueTypeCopyFolding::apply(recovered.method, self.fields());
        self.finish(
            IdentityCopyFolding::apply(spilled_copies.method),
            request,
            cancellation_token,
        )
    }
}

/// 栈参数槽（`IncomingStackArgumentFolding::stack_parameter_slots` 的
/// `HashMap` 面；`FullySharedValueFolding::apply` 的第三参形状）。
fn stack_parameter_slots_hashmap(
    method: &SemanticMethod,
    abi: Option<&dyn AbiLayoutClassifier>,
    fields: Option<&dyn IInstanceFieldLookup>,
) -> HashMap<i64, Arc<SemanticExpression>> {
    IncomingStackArgumentFolding::stack_parameter_slots(method, abi, fields)
        .into_iter()
        .collect()
}

impl DefaultSemanticAnalysisStage {
    /// 收尾（C# `Finish`）：同段 sret 缓冲反复构造后接回元素存储等末段收口。
    fn finish(
        &self,
        mut method: SemanticMethod,
        _request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
    ) -> SemanticMethod {
        Self::check_cancelled(cancellation_token);
        trace_stage("f01_finishEntry", &method);
        if engines_enabled() {
            // 按字段布局解寄存器切片前先按闭合实例代换签名。
            method = GenericReceiverSignatureTyping::apply(method, self.method_returns());
            // 形参这时才是闭合的值类型：交进去的若是首字段是它的另一颗整值。
            method =
                FirstFieldProjectionFolding::apply_value_arguments(method, self.fields()).method;
            // 复用的值类型局部：使用点按到达的那次调用的返回类型查字段。
            method = ReachingCallReturnTyping::apply(method, self.fields());
            if engine("unify") {
                method = LocalTypeUnification::apply(method).method;
            }
            trace_stage("f02_unified", &method);
            if engine("access") {
                // 寄存器里的小值类型被当标量读：按字节偏移先解成字段；
                // 方法自己的 ref / out 形参整宽读写就是对形参本身。
                method = ByRefParameterAccessFolding::apply(method, self.fields()).method;
                // 先选地址再读的一次读拆进两臂。
                let split_loads = ConditionalAddressLoadFolding::apply(method, false);
                // 前段那一趟时臂上的基址还没定型，现在数组元素地址认得出了。
                let phi_loads = AddressPhiLoadFolding::apply(
                    split_loads.clone(),
                    self.static_fields_displacement(),
                    self.fields(),
                );
                // 基址已定型后再运行一次 φ 地址拆/选择器降级。
                let phi_split_late = PhiAddressLoadSplitting::apply(phi_loads.clone(), false, true);
                trace_stage("f03a_phiLoads", &phi_split_late);
                // C# 按三趟 Folded/Split 计数门控 UnknownLoad；Rust 面无计数，
                // 以块变化近似。
                let before_unknown_blocks = phi_split_late.blocks.clone();
                method = if phi_split_late.blocks != split_loads.blocks
                    || phi_loads.blocks != split_loads.blocks
                {
                    UnknownLoadFolding::apply(phi_split_late, self.fields_arc(), None, self.usage_addresses_ref()).method
                } else {
                    phi_split_late
                };
                let _ = &before_unknown_blocks;
                trace_stage("f03b_unknownLoads", &method);
                // 通用寄存器里整颗装着小值类型的整数局部先按值类型定型。
                method = RegisterValueLocalTyping::apply(method, self.fields()).method;
                method = RegisterWordFieldFolding::apply(method, self.fields()).method;
                method =
                    AccessPathFolding::apply(method, self.fields_arc(), false, None, true, true)
                        .method;
                // 一条宽读读了几个相邻字段：超出第一个字段的 lane 落到后面的字段。
                method = AdjacentFieldLaneFolding::apply(method, self.fields()).method;
                // 这一趟解出的字段也可能是内联访问器读写的私有字段。
                method = InlinedGetterFolding::apply(
                    method,
                    self.getters_ref(),
                    self.accessor_policy_ref(),
                    self.fields(),
                )
                .method;
                method = InlinedSetterFolding::apply(
                    method,
                    self.getters_ref(),
                    self.accessor_policy_ref(),
                    self.fields(),
                )
                .method;
            }
            trace_stage("f03_access", &method);
        }
        // 末趟字段/换位才会露出 `v.x - 0f` 等式：强度折叠之后再收位折叠。
        method = IntegerBitsFolding::apply(IntegerStrengthFolding::apply(method).method);
        if self.constants.is_some() {
            let tables_final = khymics_passes::semantics::constant_lookup_folding::apply_result(
                method.clone(),
                self.constants_ref(),
                self.usage_addresses_ref(),
                self.jump_tables.as_ref(),
            );
            if tables_final.folded > 0 {
                method = tables_final.method;
            }
        }
        trace_stage("f04_strength", &method);
        let addressed = ValueTypeAddressReceiverFolding::apply(method.clone(), self.fields());
        trace_stage("f05_addressed", &addressed.method);
        method = addressed.method;
        let stored = DiscardedConversionStoreFolding::apply(method.clone());
        trace_stage("f06_stored", &stored.method);
        method = stored.method;
        let elements = ArraySetCallFolding::apply(method.clone());
        trace_stage("f08_elements", &elements.method);
        method = elements.method;
        let constructed = StringConstructorFolding::apply(method);
        trace_stage("f09_constructed", &constructed);
        let mut temporaries =
            IntegerStackTemporaryFolding::apply(DeadLocalElimination::apply(constructed));
        trace_stage("f10_temporaries", &temporaries);
        if !engines_enabled() {
            return temporaries;
        }
        // 引擎一的帧区域在最后：深度折叠都在它之后做完。
        temporaries = CaughtExceptionLoadFolding::apply(temporaries).method;
        trace_stage("f11_caught", &temporaries);
        // 引擎二 → 引擎一的不动点：字段类型就是下一层基址的硬事实。
        temporaries = SemanticPhaseRunner::run_fixpoint(
            temporaries,
            4,
            |current: SemanticMethod| {
                let next = ReachingCallReturnTyping::apply(current.clone(), self.fields());
                let typed = if engine("solver") {
                    LocalTypeSolver::apply(next, self.fields(), true)
                } else {
                    khymics_passes::semantics::access_path_folding::AccessPathFoldingResult {
                        method: next,
                        folded: 0,
                    }
                };
                let typed_folded = typed.folded;
                let unified = if engine("unify") {
                    LocalTypeUnification::apply(typed.method)
                } else {
                    typed
                };
                let unified_folded = unified.folded;
                // 循环里的指针/字节偏移游标换成「基址 + 元素宽·下标」。
                let substituted = if engine("access") && engine("cursor") {
                    AccessPathFolding::substitute_cursors(unified.method.clone(), self.fields_arc())
                } else {
                    unified
                };
                let substituted_folded = substituted.folded;
                let access_late = if engine("access") {
                    AccessPathFolding::apply(
                        substituted.method.clone(),
                        self.fields_arc(),
                        false,
                        None,
                        true,
                        true,
                    )
                } else {
                    substituted
                };
                if access_late.folded == 0
                    && typed_folded == 0
                    && unified_folded == 0
                    && substituted_folded == 0
                {
                    current
                } else if access_late.folded > 0 || substituted_folded > 0 {
                    DeadLocalElimination::apply(access_late.method)
                } else {
                    access_late.method
                }
            },
            false,
            cancellation_token,
            Some("f12_solver"),
            MAX_EXPRESSION_DEPTH,
        )
        .or_cancel_panic("f12_solver");
        // 只读段常量还有一次折叠机会（地址算术里藏着常量基址读）。
        if self.constants.is_some()
            && temporaries
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .flat_map(SemanticExpressionWalk::all_statement)
                .any(|expr| {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expr.kind
                    else {
                        return false;
                    };
                    if !matches!(name.as_ref(), "load.compound" | "load.unknown") {
                        return false;
                    }
                    match arguments.first().map(|arg| &arg.kind) {
                        Some(SemanticExpressionKind::Constant { .. }) => true,
                        Some(SemanticExpressionKind::Binary { operator, .. }) => {
                            operator.as_ref() == "+"
                        }
                        _ => false,
                    }
                })
        {
            let late_pool = ConstantPoolFolding::apply(
                temporaries,
                self.constants_ref(),
                self.abi_ref(),
                self.fields(),
                false,
            );
            temporaries = DeadLocalElimination::apply(late_pool);
        }
        temporaries = ByteOrderFolding::apply(temporaries);
        // 循环右移写成两次移位的或这一整除判断在 Analyse 末尾才认得完整。
        temporaries = DivisibilityTestFolding::apply(temporaries).method;
        temporaries = BitRotationFolding::apply(temporaries);
        trace_stage("f12_solver", &temporaries);
        let mut promoted = 0;
        let frame = if engine("frame") {
            FrameSlotPromotion::apply(temporaries.clone(), &mut promoted, self.fields())
        } else {
            temporaries.clone()
        };
        trace_stage("f13_frame", &frame);
        let mut finished = if promoted == 0 {
            temporaries
        } else {
            DeadLocalElimination::apply(frame)
        };
        // __active_exceptions 计数槽要到 FrameSlotPromotion 才提升成局部：做符号栈折叠。
        let active_exceptions =
            CxxLandingPadFolding::fold_active_exception_stacks(finished.clone());
        if active_exceptions.folded > 0 {
            finished = DeadLocalElimination::apply(active_exceptions.method);
        }
        // 写进之后再没人读的帧上值类型局部的访存删掉。
        finished = self.drop_dead_frame_stores_and_promote(finished);
        // 接收者闭合类型再代换一次签名。
        finished = GenericReceiverSignatureTyping::apply(finished, self.method_returns());
        finished =
            FirstFieldProjectionFolding::apply_value_arguments(finished, self.fields()).method;
        // 晚一拍的宿主类型恢复：沿到达定义往回走找有类型的来源。
        let hierarchy_size = self
            .statics()
            .and_then(|statics| statics.object_header_size())
            .unwrap_or(0);
        let finished_blocks_before = finished.blocks.clone();
        let receiver_typed = LateReceiverTyping::apply(
            finished.clone(),
            self.fields(),
            hierarchy_size,
            self.static_fields_displacement(),
            self.statics(),
        );
        trace_stage("f14_receiver", &receiver_typed);
        let typed_bases = receiver_typed.blocks != finished_blocks_before;
        finished = receiver_typed;
        if typed_bases {
            finished = self.fold_typed_access_paths(finished, false);
        }
        trace_stage("f14a_typedAccess", &finished);
        // 接收者到这里才有类型：vtable 间接调用这时才认得出。
        if typed_bases {
            let before = finished.clone();
            let after =
                VirtualDispatchFolding::apply(finished, self.dispatch_ref(), self.abi_ref()).method;
            // 迟到的定名可能第一次把 `MoveNext` / `Dispose` 写成命名调用（接口枚举器的
            // 接收者类型要到 LateReceiverTyping 才齐），而 foreach 协议折叠在 LowerCore
            // 里跑时它们还只是 call.indirect 的接口搜索。定名之后补跑一趟
            // EnumeratorUseFolding：MoveNext 真分支里的 Current 读折回 get_Current，
            // finally 里对帧槽的 Dispose 接收者换回枚举器局部，结构化才认得出 foreach。
            let after = EnumeratorUseFolding::apply(after, self.fields()).method;
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // LateReceiverTyping 改过的方法（Typed>0 近似为块变化）。
        if typed_bases {
            finished = DeadLocalElimination::apply(finished);
        }
        // catch 异常或局部晚定型后精确类型测试再折一次。
        finished = RuntimeHelperCallFolding::fold_exact_type_tests(finished, self.fields());
        // 流敏感类型收窄后让被精确类型测试支配的访存按派生类型解出字段。
        if self.fields().is_some() {
            let hierarchy = self.statics().and_then(|statics| {
                match (
                    statics.type_hierarchy_displacement(),
                    statics.type_hierarchy_depth_displacement(),
                ) {
                    (Some(table), Some(depth)) => Some((table, depth)),
                    _ => None,
                }
            });
            let flow_typed =
                VirtualDispatchFolding::apply_type_flow(finished.clone(), self.fields(), hierarchy);
            if flow_typed.blocks != finished.blocks {
                finished = self.fold_typed_access_paths(flow_typed, true);
                let before = finished.clone();
                let after =
                    VirtualDispatchFolding::apply(finished, self.dispatch_ref(), self.abi_ref())
                        .method;
                // 流敏感定型后才定名的 MoveNext / Dispose 同样要补跑 foreach 协议
                // （理由同 typed_bases 处，见上）。
                let after = EnumeratorUseFolding::apply(after, self.fields()).method;
                finished = SemanticPhaseRunner::dce_if_changed(&before, after);
            }
        }
        // 整颗读收成值类型元素后承接的 q/d 局部还按寄存器定型：收窄一遍。
        finished = WholeValueReadRetyping::apply(finished, self.fields()).method;
        finished = LaneZeroLocalNarrowing::apply(finished, self.fields()).method;
        finished = CollectionAddFolding::apply(finished, self.fields_arc()).method;
        // 接收者定型是补装载结果类型的最后一趟：再收一次帧槽。
        let mut late_framed_changed = false;
        if self.fields().is_some() {
            let late_framed_blocks_before = finished.blocks.clone();
            let late_framed = FrameVariableRecovery::apply(
                finished.clone(),
                self.fields(),
                self.jump_tables.as_ref(),
            )
            .method;
            if late_framed.blocks != late_framed_blocks_before {
                late_framed_changed = true;
                finished = DeadLocalElimination::apply(late_framed);
            } else {
                finished = late_framed;
            }
        }
        trace_stage("f14b_lateFramed", &finished);
        // 晚一拍的广播折叠跑到不动点（上限 3 轮防意外）。
        let before_broadcast_blocks = finished.blocks.clone();
        finished = SemanticPhaseRunner::run_fixpoint(
            finished,
            3,
            |current: SemanticMethod| LaneBroadcastFolding::apply(current).method,
            true,
            cancellation_token,
            Some("f14c_broadcast"),
            MAX_EXPRESSION_DEPTH,
        )
        .or_cancel_panic("f14c_broadcast");
        let lane_folded_any = finished.blocks != before_broadcast_blocks;
        // 广播折叠冒出的带类型读再按访问路径解一次，前面那次还是一次跨字段读。
        if (lane_folded_any || late_framed_changed) && self.fields().is_some() {
            let before = finished.clone();
            let after =
                AccessPathFolding::apply(finished, self.fields_arc(), false, None, true, true)
                    .method;
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        if self.fields().is_some() {
            let before = finished.clone();
            let after =
                FrameVariableRecovery::apply(finished, self.fields(), self.jump_tables.as_ref())
                    .method;
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // 晚趟帧槽恢复刚把大结构体槽里的 HFA 字段落成带类型赋值：再走一遍常量池。
        if late_framed_changed && self.constants.is_some() {
            let before = finished.clone();
            let after = ConstantPoolFolding::apply(
                finished,
                self.constants_ref(),
                self.abi_ref(),
                self.fields(),
                false,
            );
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        trace_stage("f14c_laneFramed", &finished);
        // 读一颗当时没有定义的值：整条读落成结果类型的 Default，不要泄漏 default(T)。
        {
            let before = finished.clone();
            let after = UndefinedReadFolding::apply(finished);
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // 最后一趟：帧暂存上的宽访存死写在最终语句表上删掉。
        {
            let before = finished.clone();
            let after = FrameScratchDeadStore::apply(finished).method;
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // 无类型指针上的数组：同一基址同时走出 max_length 与 vector 才收成 T[]。
        {
            let before = finished.clone();
            let after = ArrayAbiWitnessFolding::apply(finished, self.fields()).method;
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // 帧上的值类型：只认本方法里出现过的值类型。
        {
            let before = finished.clone();
            let after = FrameValueLayoutFolding::apply(finished, self.fields()).method;
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // 整颗写进存储之后又原样写偏移 8 的那一句删掉。
        {
            let before = finished.clone();
            let after = RedundantFieldCopyFolding::apply(finished, self.fields()).method;
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // 重叠宽拷贝里只盖填充的那一段。
        if SemanticPhaseRunner::has_unresolved_stores(&finished) {
            let before_padding_blocks = finished.blocks.clone();
            let before = finished.clone();
            let after = PaddingStoreElimination::apply(finished, self.fields());
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
            if finished.blocks != before_padding_blocks {
                // 消掉填充回写后为它服务的栈溢出读写变死写，再清一遍并提升标量帧槽。
                let before2 = finished.clone();
                let after2 = FrameScratchDeadStore::apply(finished).method;
                finished = SemanticPhaseRunner::dce_if_changed(&before2, after2);
                if engine("frame") {
                    let mut late_promoted = 0;
                    let promoted_after_padding = FrameSlotPromotion::apply(
                        finished.clone(),
                        &mut late_promoted,
                        self.fields(),
                    );
                    if late_promoted > 0 {
                        finished = DeadLocalElimination::apply(promoted_after_padding);
                    }
                }
            }
        }
        // 下标还挂在地址上的数组元素：步长等于元素大小就收成 A[I + c]。
        finished = ArraySubscriptNormalization::apply(finished, self.fields()).method;
        // 寄存器里按值放着的小结构体做 `>> 8k` 取字段。
        let shifted_fields = RegisterValueFieldShiftFolding::apply(finished.clone(), self.fields());
        if shifted_fields.folded > 0 {
            finished = InlinedGetterFolding::apply(
                DeadLocalElimination::apply(shifted_fields.method),
                self.getters_ref(),
                self.accessor_policy_ref(),
                self.fields(),
            )
            .method;
        }
        // FGS 的 `memcpy(il2cppRetVal, &result, sizeof(T)); return` 收尾。
        finished =
            DisplayClassLambdaFolding::drop_unread_display_objects(LaneBeyondValueFolding::apply(
                BooleanMaskFolding::apply(
                    SharedGenericReturnFolding::apply(finished, self.fields()).method,
                ),
                self.fields(),
            ));
        finished = Arm64IeeeFloatFolding::fold_leftover_mask_selects(
            ReferenceLocalRetyping::stale_by_ref_locals(finished),
        );
        // 一元 HFA 整颗就是 s0/d0：写成按那个字段的构造。
        finished = Arm64IeeeFloatFolding::apply(ScalarViewOfWholeValueFolding::apply(
            SingleLaneHfaFolding::apply(finished, self.fields()).method,
            self.fields(),
        ))
        .method;
        // Box 的 &t 到帧槽恢复之后才是值类型局部：补收。
        finished = ValueBoxFolding::fold_recovered_payloads(finished, self.fields()).method;
        // 汇合点上的两格寄存器值到这里再认一次。
        {
            let before = finished.clone();
            let after = JoinedRegisterLaneFolding::apply(
                RegisterLanes::keep_register_word_reads(finished, self.fields_arc()),
                self.fields(),
                self.abi_ref(),
            )
            .method;
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // 反方向：按位拼出来的小结构体写成按字段的构造。
        let constructed_fields =
            RegisterValueConstructionFolding::apply(finished.clone(), self.fields());
        if constructed_fields.folded > 0 {
            let shifted_constructed =
                RegisterValueFieldShiftFolding::apply(constructed_fields.method, self.fields())
                    .method;
            let unboxed_constructed =
                ValueBoxFolding::fold_recovered_payloads(shifted_constructed, self.fields()).method;
            finished = DeadLocalElimination::apply(unboxed_constructed);
        }
        // 连填充一起写的零写删掉或合成按字段清零。
        {
            let before = finished.clone();
            let after = PaddingStoreElimination::fold_padding_zero_stores(finished, self.fields());
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // 拆箱之后才读出来的基元字段再收一次。
        finished = PrimitiveValueFieldFolding::apply_single_field_struct_copies(
            PrimitiveValueFieldFolding::apply(finished),
            self.fields(),
        );
        finished =
            PrimitiveValueFieldFolding::apply_single_field_wrapper_ops(finished, self.fields());
        // 已知零位/移位折叠再做一次。
        {
            let before = finished.clone();
            let after = IntegerBitsFolding::apply(finished);
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        trace_stage("f14d_beforeSlice", &finished);
        // 到这里还留着的宽写按字节切每条 lane 的值，能并回整颗就并。
        let sliced_leftover = AccessPathFolding::slice_leftover_stores(
            finished.clone(),
            self.fields_arc(),
            self.constants_arc(),
        );
        {
            let before = finished.clone();
            finished = SemanticPhaseRunner::dce_if_changed(&before, sliced_leftover.method.clone());
        }
        // 宽写切开后常量池补跑一次。
        if sliced_leftover.folded > 0 || SemanticPhaseRunner::has_unresolved_loads(&finished) {
            let before = finished.clone();
            let after = ConstantPoolFolding::apply(
                finished,
                self.constants_ref(),
                self.abi_ref(),
                self.fields(),
                false,
            );
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // 逐字段拷贝盖满同一源结构体全部字段时合并回整颗赋值。
        {
            let before = finished.clone();
            let declaring = finished.method.declaring_type.clone();
            let after = UnknownStoreFolding::coalesce_complete_value_copies(
                finished,
                self.fields(),
                &declaring,
            )
            .0;
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // 零写拆成逐字段写零后盖满整颗值类型容器时并回整颗 default(T)。
        {
            let before = finished.clone();
            let after = WholeValueZeroing::apply(
                finished,
                self.fields_arc(),
                self.trivial_constructors_ref(),
            )
            .method;
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        trace_stage("f14e_sliced", &finished);
        // 到这里还留着的 lane 读按布局落到叶子后，私有的新字段写回属性。
        let lane_reads = AccessPathFolding::resolve_leftover_lane_reads(
            finished.clone(),
            self.fields_arc(),
            self.constants_arc(),
            None,
        );
        if lane_reads.folded > 0 {
            let shifted_again =
                RegisterValueFieldShiftFolding::apply(lane_reads.method, self.fields()).method;
            let masked_again = SimdMaskTestFolding::apply(shifted_again, self.constants_ref());
            let magnitudes_again =
                Vector3MagnitudeFolding::apply(masked_again, self.magnitude_declarations_ref())
                    .method;
            finished = InlinedGetterFolding::apply(
                DeadLocalElimination::apply(magnitudes_again),
                self.getters_ref(),
                self.accessor_policy_ref(),
                self.fields(),
            )
            .method;
        }
        // 末尾 lane 读落成具名字段之后，再收一次 Hamilton 积。
        {
            let before = finished.clone();
            let after = QuaternionMultiplyFolding::apply(finished).method;
            finished = SemanticPhaseRunner::dce_if_changed(&before, after);
        }
        // 每条残留访存单独问字段表；几个 `x is D` 分支并成一块的尾巴先按入边拆开。
        finished = TypeTestedTailSplitting::apply(finished, self.fields());
        trace_stage("f14f_beforeLeftovers", &finished);
        if !is_state_machine_body(&finished) {
            let leftovers =
                LeftoverSiteChoice::apply(finished.clone(), self.fields(), self.named());
            if leftovers.folded > 0 {
                finished = leftovers.method;
            }
        }
        // 死前覆写栈地址 φ 提升为独立值类型局部。
        let dead_stack_phis = StackValueTypeCtorFolding::promote_dead_overwrite_stack_phis(
            finished.clone(),
            self.fields(),
        );
        if dead_stack_phis.folded > 0 {
            finished = DeadLocalElimination::apply(dead_stack_phis.method);
        }
        // 晚一拍虚调用至此已解开：再扫一次死原始帧写并提升标量帧槽。
        finished = self.drop_dead_frame_stores_and_promote(finished);
        // 剩余 load 解成字段访问后再跑隐式检查折叠。
        let late_implicit_checks = ImplicitCheckFolding::apply(finished.clone());
        if late_implicit_checks.blocks != finished.blocks {
            finished = StraightLineMerge::apply(
                DeadLocalElimination::apply(late_implicit_checks),
                self.jump_tables.as_ref(),
            );
        }
        // 结构化之前再合并一次两臂汇到同一处的空分叉。
        let trivial = EmptyBranchCollapse::fold_trivial_branches(finished).0;
        finished = ConditionCodeFolding::type_reference_selects(trivial, self.fields());
        finished =
            ValueSlotWebSplitting::retype_constant_scalar_value_slots(finished, self.fields());
        // 发射前把装指针的局部再统一定一次。
        finished = UnmanagedPointerTyping::apply(finished, self.fields());
        // 字段读定成 float 的位型谓词再收一次；剩余位型写成 BitConverter 调用。
        finished = FloatBitPatternFolding::apply(
            finished,
            self.method_declarations_ref(),
            true,
            self.abi_ref(),
        )
        .method;
        finished =
            FloatBitPatternFolding::fold_float_bit_pattern_locals(finished, self.fields()).method;
        // 判等常量按另一侧最终类型读（结构化求判定树前要一致）。
        finished = ComparisonConstantSignedness::apply(finished);
        finished = PrimitiveHashCodeFolding::apply(finished);
        Self::check_cancelled(cancellation_token);
        guard_expression_depth("f15_finished", &finished);
        trace_stage("f15_finished", &finished);
        AccessPathFolding::report_residue(&finished, self.fields_arc());
        finished
    }

    /// 规格驱动主引擎前移 + 遗留兜底（C# `FoldAccessPathsThenLegacy`）。
    fn fold_access_paths_then_legacy(
        &self,
        mut method: SemanticMethod,
        include_stores: bool,
        include_loads: bool,
        run_solver: bool,
    ) -> SemanticMethod {
        if self.fields().is_none() {
            return method;
        }
        if engines_enabled()
            && SemanticPhaseRunner::has_unresolved_memory_ops(
                &method,
                include_stores,
                include_loads,
            )
        {
            if include_loads {
                method = SubtypeLoadNarrowing::apply(method, self.fields());
            }
            if run_solver && engine("solver") {
                method = LocalTypeSolver::apply(method, self.fields(), false).method;
            }
            if run_solver && engine("unify") {
                method = LocalTypeUnification::apply(method).method;
            }
            if engine("access") {
                method = AccessPathFolding::apply(
                    method,
                    self.fields_arc(),
                    true,
                    None,
                    include_stores,
                    include_loads,
                )
                .method;
                if include_loads {
                    method = AccessPathFolding::resolve_leftover_lane_reads(
                        method,
                        self.fields_arc(),
                        self.constants_arc(),
                        None,
                    )
                    .method;
                }
            }
        }
        if include_stores && SemanticPhaseRunner::has_unresolved_stores(&method) {
            method =
                UnknownStoreFolding::apply(method, self.fields_arc(), None, self.constants_arc())
                    .method;
        }
        if include_loads && SemanticPhaseRunner::has_unresolved_loads(&method) {
            method = UnknownLoadFolding::apply(method, self.fields_arc(), None, self.usage_addresses_ref()).method;
        }
        method
    }

    /// 状态机 / 闭包 / 写屏障展开进宿主后的二次收尾
    /// （C# `FoldHostAfterStateMachineOrClosures`）。
    fn fold_host_after_state_machine_or_closures(
        &self,
        mut current: SemanticMethod,
        state_machine_inlined: bool,
        own_frame_reads: &IndexMap<i32, i64>,
        trace: &mut LowerTrace,
        cancellation_token: &CancellationToken,
    ) -> SemanticMethod {
        if state_machine_inlined {
            current = UnassignedEnclosingThisFolding::apply(current, self.fields());
            trace.trace("thisifiedHost", Some(&current), cancellation_token);
            current =
                UnassignedStateMachineFieldFolding::apply(current.clone(), self.fields()).method;
            trace.trace("stateFieldsHost", Some(&current), cancellation_token);
        }
        current = StackByRefFolding::apply(current, self.fields()).method;
        trace.trace("byrefsHost", Some(&current), cancellation_token);
        current = FramePointerAddressFolding::apply(current).method;
        current = ByRefFieldAddressFolding::apply(current, self.fields()).method;
        trace.trace("fieldByRefsHost", Some(&current), cancellation_token);
        current = SinCosFolding::apply(current, false).method;
        current = ModfFolding::apply(current).method;
        let copies_in_finish = ValueTypeCopyFolding::apply(current, self.fields());
        current = copies_in_finish.method;
        if copies_in_finish.folded > 0 {
            current = self.stack_slot_forwarding(current, false, Some(own_frame_reads));
        }
        trace.trace("copiesHost", Some(&current), cancellation_token);
        current = self.fold_access_paths_then_legacy(current, true, true, true);
        trace.trace("loadedHost", Some(&current), cancellation_token);
        current = StackValueTypeCtorFolding::apply(current, self.fields()).method;
        if state_machine_inlined {
            current = UnassignedEnclosingThisFolding::apply(current, self.fields());
            current = UnassignedStateMachineFieldFolding::apply(current, self.fields()).method;
        }
        current = Vector3MagnitudeFolding::apply(current, self.magnitude_declarations_ref()).method;
        current = IntegerStrengthFolding::apply(current).method;
        current = FloatClampFolding::apply(current, false).method;
        current = Arm64IeeeFloatFolding::apply(current).method;
        current = self.stack_slot_forwarding(current, false, Some(own_frame_reads));
        trace.trace("spilledHost", Some(&current), cancellation_token);
        current = RgctxTypeFolding::apply(current, self.statics()).method;
        current = AllocationCtorFolding::apply(current, self.named(), self.fields()).method;
        current = ClassInitGuardFolding::apply(current).method;
        current = StackValueTypeCtorFolding::apply(current, self.fields()).method;
        current = StackAllocatedReturnFolding::apply(current).method;
        current =
            VirtualDispatchFolding::apply(current, self.dispatch_ref(), self.abi_ref()).method;
        trace.trace("groupedHost", Some(&current), cancellation_token);
        current = HfaReturnUseFolding::apply(current, self.abi_ref(), self.fields()).method;
        current = RegisterLaneStoreFolding::apply(current, self.fields()).method;
        current = CallResultClobberFolding::apply(current, false).method;
        current = HfaValuePacking::rewrite_constructed(
            current,
            self.abi_ref(),
            self.value_type_parts_ref(),
        );
        trace.trace("dbg_constructed", Some(&current), cancellation_token);
        current = Vector3MagnitudeFolding::apply(current, self.magnitude_declarations_ref()).method;
        current =
            MethodInfoCallFolding::apply_with_resolvers(
            current,
            self.named(),
            self.abi_ref(),
            self.statics(),
            self.fields_arc(),
            self.dispatch_resolver.clone(),
        )
                .method;
        current = CallResultClobberFolding::apply(current, false).method;
        current = HfaValuePacking::rewrite_constructed(
            current,
            self.abi_ref(),
            self.value_type_parts_ref(),
        );
        trace.trace("constructedHost", Some(&current), cancellation_token);
        current = BoxedInstanceCallFolding::apply(current).method;
        current = ValueBoxFolding::apply(current, self.statics(), self.jump_tables.as_ref()).method;
        current = IdentityCopyFolding::apply(current);
        current = VoidCallResultFolding::apply(current).method;
        trace.trace("voidedHost", Some(&current), cancellation_token);
        current = RuntimeHelperCallFolding::apply(current, self.statics(), None).method;
        current = SharedGenericFieldFolding::apply(current, self.fields()).method;
        current = ClassInitGuardFolding::apply(current).method;
        current = ArrayLocalRetyping::apply(current, self.fields()).method;
        let copies_in_finish_host = ValueTypeCopyFolding::apply(current, self.fields());
        current = copies_in_finish_host.method;
        if copies_in_finish_host.folded > 0 {
            current = self.stack_slot_forwarding(current, false, Some(own_frame_reads));
        }
        current = self.fold_access_paths_then_legacy(current, true, true, true);
        trace.trace("loadedAfterArraysHost", Some(&current), cancellation_token);
        current = WritebackFolding::apply(current, self.fields());
        current = BaseConstructorFolding::apply(current).method;
        current = DisplayClassLambdaFolding::apply(current, self.closures_ref()).method;
        LambdaCacheCellFolding::apply(current, false).method
    }

    /// TypeInfo 收成 `typeof(T)` 之后再折一次字段读写和装箱
    /// （C# `FoldAfterResolvedTypeHandles`）。
    fn fold_after_resolved_type_handles(&self, method: SemanticMethod) -> SemanticMethod {
        // Empty`1 的 MethodInfo 走 rgctx / static_fields 必须在访问路径折叠之前折掉。
        let method = ArrayEmptyFolding::apply(method, self.statics()).method;
        let method = self.fold_access_paths_then_legacy(method, true, true, true);
        let boxed = ValueBoxFolding::apply(method, self.statics(), self.jump_tables.as_ref());
        // typeof(T) 落地之后 cctor 守卫才能从 load(typeof(T), cctor_finished) 读 klassHint。
        let ready = ClassInitGuardFolding::apply(boxed.method);
        ArrayEmptyFolding::apply(ready.method, self.statics()).method
    }

    /// 死帧写删除 + 标量帧槽提升（C# `DropDeadFrameStoresAndPromote`）。
    fn drop_dead_frame_stores_and_promote(&self, method: SemanticMethod) -> SemanticMethod {
        let after_dead_frame = DeadFrameStoreElimination::apply(method.clone());
        if after_dead_frame.blocks == method.blocks {
            // C# ReferenceEquals 近似：块未变视为同一份方法。
            return method;
        }
        let current = DeadLocalElimination::apply(after_dead_frame);
        if !engine("frame") {
            return current;
        }
        let mut promoted = 0;
        let frame = FrameSlotPromotion::apply(current.clone(), &mut promoted, self.fields());
        if promoted > 0 {
            DeadLocalElimination::apply(frame)
        } else {
            current
        }
    }

    /// 访问路径折叠 + （可选 DCE +）类型求解/统一（C# `FoldTypedAccessPaths`）。
    fn fold_typed_access_paths(
        &self,
        method: SemanticMethod,
        dce_before_solver: bool,
    ) -> SemanticMethod {
        if !engine("access") {
            return method;
        }
        let access = AccessPathFolding::apply(method, self.fields_arc(), false, None, true, true);
        if access.folded == 0 {
            return access.method;
        }
        let mut current = if dce_before_solver {
            DeadLocalElimination::apply(access.method)
        } else {
            access.method
        };
        if engine("solver") {
            current = LocalTypeSolver::apply(current, self.fields(), true).method;
        }
        if engine("unify") {
            current = LocalTypeUnification::apply(current).method;
        }
        current
    }
}

/// getter CSE 与身份拷贝轮着跑的不动点（C# `FoldRepeatedGetters`）。
fn fold_repeated_getters(method: SemanticMethod) -> SemanticMethod {
    SemanticPhaseRunner::run_fixpoint(
        method,
        8,
        |current: SemanticMethod| {
            let getters = PureGetterCseFolding::apply(current.clone());
            let copies = IdentityCopyFolding::apply(getters.method.clone());
            if getters.folded == 0 && copies.blocks == getters.method.blocks {
                current
            } else {
                copies
            }
        },
        false,
        &CancellationToken::new(),
        None,
        MAX_EXPRESSION_DEPTH,
    )
    .or_cancel_panic("fold_repeated_getters")
}

/// 是不是状态机 MoveNext 本体（C# `IsStateMachineBody`）。
fn is_state_machine_body(method: &SemanticMethod) -> bool {
    DisplayClassLambdaFolding::is_state_machine_name(Some(&method.method.declaring_type.name))
        && (&*method.method.name == "MoveNext" || method.method.name.ends_with(".MoveNext"))
}

// SAFETY: the stage is immutable after construction; collaborators sit
// behind Arc/Mutex (adapters lock internally), mirroring the C# stage being
// shared across parallel session workers. The trait objects inside
// `SemanticResolverSet`/`SemanticLowerer` lack `+ Send + Sync` bounds, so the
// auto traits do not propagate to this type.
unsafe impl Send for DefaultSemanticAnalysisStage {}
unsafe impl Sync for DefaultSemanticAnalysisStage {}

impl ISemanticAnalysisStage for DefaultSemanticAnalysisStage {
    fn lower(
        &self,
        method: &SsaMethod,
        request: &MethodAnalysisRequest,
        partitioned_memory: Option<&Arc<BytePartitionedMemorySsa>>,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<SemanticMethod> {
        Ok(self.lower_stage(method, request, partitioned_memory, cancellation_token))
    }

    fn lifted_semantic(&self, address: u64) -> Option<SemanticMethod> {
        self.callees.as_ref()?.lifted_body(address)
    }

    fn delegate_facts(&self) -> Option<Arc<dyn IDelegateTypeLookup>> {
        self.delegate_facts()
    }

    fn supports_specialization_planning(&self) -> bool {
        true
    }

    fn plan_specialization(
        &self,
        ssa: &SsaMethod,
        address_of: &dyn Fn(&SsaOperation) -> Option<u64>,
        specialized: bool,
        state: Option<&mut MethodOriginState>,
        cell_register: i32,
        unsettled: &mut rustc_hash::FxHashSet<u64>,
        kept_in_memory: &rustc_hash::FxHashSet<u64>,
    ) -> IndexMap<u64, InstructionSubstitution> {
        let mut unsettled_idx: IndexSet<u64> = unsettled.iter().copied().collect();
        let kept_idx: IndexSet<u64> = kept_in_memory.iter().copied().collect();
        let result = self.plan_specialization(
            ssa,
            address_of,
            specialized,
            state,
            cell_register,
            Some(&mut unsettled_idx),
            Some(&kept_idx),
        );
        unsettled.clear();
        unsettled.extend(unsettled_idx);
        result
    }

    fn plan_unmerge(
        &self,
        ssa: &SsaMethod,
        instruction_budget: i32,
        block_budget: i32,
        state: Option<&mut MethodOriginState>,
    ) -> Option<TailUnmergePlan> {
        self.plan_unmerge(ssa, instruction_budget, block_budget, state)
    }
}
