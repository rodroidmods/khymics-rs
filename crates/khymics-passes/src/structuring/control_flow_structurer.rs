//! Port of `Khymics.Decompiler/Structuring/ControlFlowStructurer.cs` (2531 lines):
//! 区域归约外层：预处理链 → 尾巴复制 → 切边搜索归约（失败退支配树 / 显式 goto）
//! → resugaring（每趟 `IControlFlowRewrite` 过 `FlowEquivalence` 闸，见 `PassGuard`）。
//!
//! 已确认的并行兄弟面（`region_structurer.rs` 已落盘，逐字对齐）：
//! `RegionStructurer::new(graph, analysis, coverage, exit_copy_budget, cancellation, work_limit)`、
//! `try_build(&mut self) -> Option<StructuredStatement>`、`failure_reason()`、`has_unresolved_guard()`、`effort()`。
//!
//! 并行兄弟面已全部落盘并逐字对齐：`RegionStructurer`（上行）、
//! `FallbackStructurer::new(&method, graph, coverage)` + `build(&mut self) -> FallbackBuild`、
//! `DominatorTreeStructurer::try_build(&method, &graph, &analysis, &mut coverage)`、
//! `TerminatorNormalization::apply(method: SemanticMethod, switches)`（值入参）、
//! `TerminalTailDuplication::apply(method: SemanticMethod, jump_tables, tails_only, epilogue_budget, switches)`
//! 与 `capture_jump_tables(&method, jump_tables) -> Box<dyn FnOnce()>`、
//! `CompareTreeSwitching::{has_trees, apply}(&method, &graph, registry)`、
//! `FlowModel::{of_graph, of_body}` 与 `FlowEquivalence::{check_body, check_rewrite_flags, compare}`、
//! `FlowResult { verdict, reason }` + `is_mismatch()`。
//!
//! NOTE(port) 仅余两处接线：
//! - `FallbackStructurer.coverage` 现为模块私有字段，`build_fallback` 按已落盘
//!   `RegionStructurer` 的 `pub(crate) coverage` 惯例取回（兄弟侧改一字即可，或加 `coverage()` 取回面）。
//! - `TerminalTailDuplication::capture_jump_tables` 回 `FnOnce`，而 C# 的 restore 动作可多次调用
//!   （节俭版每轮预算都调一次）；本地令牌首次调用后即失效，后续调用为空转——registry 取回面
//!   接通后须复核此处（见 `JumpRestoreToken` 注）。
//!
//! NOTE(port)：尚在后续波次的依赖以文件末尾 `port_shims` 区 exact-signature 本地桩承接（恒等 / 空集），
//! 每桩都注 C# 原签名：预处理链 14 趟（`EndCatchUnwindPruning` 等）、`LocalScopeNormalizer`、
//! `ParameterLocalFusion` / `LocalFunctionPlacement` / `RefLocalBinding` / `StructuredCachedLambdaPass::Fold`、
//! `CapturedLocalCells`、`StructuredUndefinedReads::Count`、`CSharpResidueProbe`，以及 Resugar 尾部 ~110 趟
//! Late pass 的构造（以具名恒等桩承接趟序与 PassGuard 门控，趟型落地后逐行换回真构造）。
//! `JumpTableRegistry` 取回面（C# `(options.SwitchProvider as JumpTableSwitchProvider)?.Registry`）在
//! trait 对象上无向下转型，`jump_table_registry()` 恒回 `None`，装配点接上等价面后替换那一处即可
//! （`CaptureJumpTables` 在 registry 为 `None` 时 C# 本就是无操作，故本地 restore 桩与当前取回面自洽）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticLocalRenumbering, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use crate::semantics::runtime_operations::RuntimeOperation;
use khymics_core::model::{CancellationToken, DecompilerDiagnostic, DiagnosticSeverity};
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use crate::semantics::cxx_landing_pad_folding::CxxLandingPadFolding;
use crate::semantics::semantic_constants::SemanticConstants;

use super::compare_tree_switching::CompareTreeSwitching;
use super::condition_merge_pass::ConditionMergePass;
use super::conditional_assign_pass::ConditionalAssignPass;
use super::control_flow_analysis::ControlFlowAnalysis;
use super::control_flow_coverage_verifier::{ControlFlowCoverageReport, EdgeCoverageTracker};
use super::control_flow_graph::{ControlFlowGraph, StructuredControlFlowEdge, StructuredEdgeKind};
use super::dominator_tree_structurer::DominatorTreeStructurer;
use super::expression_inlining_pass::ExpressionInliningPass;
use super::fallback_structurer::FallbackStructurer;
use super::flow_equivalence::{FlowEquivalence, FlowModel, FlowVerdict};
use super::for_loop_resugaring_pass::ForLoopResugaringPass;
use super::goto_cleanup_pass::GotoCleanupPass;
use super::goto_label_completion::GotoLabelCompletion;
use super::goto_label_scope::GotoLabelScope;
use super::if_join_resugar_pass::IfJoinResugarPass;
use super::induction_rebase_pass::InductionRebasePass;
use super::math_round_resugar_pass::MathRoundResugarPass;
use super::pass_hits::PassHits;
use super::region_structurer::RegionStructurer;
use super::structured_alias_copy_pass::StructuredAliasCopyPass;
use super::structured_array_initializer_pass::StructuredArrayInitializerPass;
use super::structured_array_length_local_pass::StructuredArrayLengthLocalPass;
use super::structured_as_cast_pass::StructuredAsCastPass;
use super::structured_ast::{StructuredMethod, StructuredStatement, StructuringFallback};
use super::structured_cxx_personality::StructuredCxxPersonality;
use super::structured_await_guard_pass::StructuredAwaitGuardPass;
use super::structured_bit_test_pass::StructuredBitTestPass;
use super::structured_blocks::StructuredBlocks;
use super::structured_boolean_return_pass::StructuredBooleanReturnPass;
use super::structured_boolean_value_pass::StructuredBooleanValuePass;
use super::structured_caught_binding_pass::StructuredCaughtBindingPass;
use super::structured_collection_initializer_pass::StructuredCollectionInitializerPass;
use super::structured_componentwise_vector_pass::StructuredComponentwiseVectorPass;
use super::structured_constant_condition_pass::StructuredConstantConditionPass;
use super::structured_constant_local_propagation_pass::StructuredConstantLocalPropagationPass;
use super::structured_constant_offset_fold_pass::StructuredConstantOffsetFoldPass;
use super::structured_constant_sink_pass::StructuredConstantSinkPass;
use super::structured_continue_guard_invert_pass::StructuredContinueGuardInvertPass;
use super::structured_copy_coalesce_pass::StructuredCopyCoalescePass;
use super::structured_cxa_rethrow_pass::StructuredCxaRethrowPass;
use super::structured_dead_argument_pass::StructuredDeadArgumentPass;
use super::structured_default_argument_overload_pass::StructuredDefaultArgumentOverloadPass;
use super::structured_default_case_split_pass::StructuredDefaultCaseSplitPass;
use super::structured_discarded_value_pass::StructuredDiscardedValuePass;
use super::structured_display_class_local_pass::StructuredDisplayClassLocalPass;
use super::structured_dominated_identity_assign_pass::StructuredDominatedIdentityAssignPass;
use super::structured_dump::StructuredDump;
use super::structured_duplicated_call_pass::StructuredDuplicatedCallPass;
use super::structured_effects::StructuredEffects;
use super::structured_else_if_chain_pass::StructuredElseIfChainPass;
use super::structured_empty_if_pass::StructuredEmptyIfPass;
use super::structured_entry_tested_do_while_pass::StructuredEntryTestedDoWhilePass;
use super::structured_enum_box_pass::StructuredEnumBoxPass;
use super::structured_enum_local_typing_pass::StructuredEnumLocalTypingPass;
use super::structured_enum_range_check_pass::StructuredEnumRangeCheckPass;
use super::structured_enum_switch_pass::StructuredEnumSwitchPass;
use super::structured_enumerator_loop_pass::StructuredEnumeratorLoopPass;
use super::structured_equality_switch_pass::StructuredEqualitySwitchPass;
use super::structured_euler_angles_pass::StructuredEulerAnglesPass;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_field_owner_pass::StructuredFieldOwnerPass;
use super::structured_flag_loop_pass::StructuredFlagLoopPass;
use super::structured_for_each_pass::StructuredForEachPass;
use super::structured_for_iterator_typing_pass::StructuredForIteratorTypingPass;
use super::structured_fully_shared_local_pass::StructuredFullySharedLocalPass;
use super::structured_goto_elimination_pass::StructuredGotoEliminationPass;
use super::structured_guard_constant_pass::StructuredGuardConstantPass;
use super::structured_guarded_do_while_pass::StructuredGuardedDoWhilePass;
use super::structured_head_read_loop_pass::StructuredHeadReadLoopPass;
use super::structured_hoisted_bound_pass::StructuredHoistedBoundPass;
use super::structured_hoisted_exit_statement_pass::StructuredHoistedExitStatementPass;
use super::structured_if_else_select_pass::StructuredIfElseSelectPass;
use super::structured_implicit_null_check_pass::StructuredImplicitNullCheckPass;
use super::structured_implied_comparison_pass::StructuredImpliedComparisonPass;
use super::structured_index_local_typing_pass::StructuredIndexLocalTypingPass;
use super::structured_index_offset_pass::StructuredIndexOffsetPass;
use super::structured_induction_copy_merge_pass::StructuredInductionCopyMergePass;
use super::structured_inline_list_add_pass::StructuredInlineListAddPass;
use super::structured_inlined_value_method_pass::StructuredInlinedValueMethodPass;
use super::structured_integer_bits_pass::StructuredIntegerBitsPass;
use super::structured_integer_join_typing_pass::StructuredIntegerJoinTypingPass;
use super::structured_join_temp_pass::StructuredJoinTempPass;
use super::structured_landing_pad_catch_pass::StructuredLandingPadCatchPass;
use super::structured_lerp_pass::StructuredLerpPass;
use super::structured_linear_combination_pass::StructuredLinearCombinationPass;
use super::structured_list_residue_pass::StructuredListResiduePass;
use super::structured_lock_pass::StructuredLockPass;
use super::structured_loop_counter_pass::StructuredLoopCounterPass;
use super::structured_loop_jump_pass::StructuredLoopJumpPass;
use super::structured_lost_stack_slot_pass::StructuredLostStackSlotPass;
use super::structured_mathf_periodic_pass::StructuredMathfPeriodicPass;
use super::structured_next_value_while_pass::StructuredNextValueWhilePass;
use super::structured_nullable_packed_compare_pass::StructuredNullablePackedComparePass;
use super::structured_nullable_write_pass::StructuredNullableWritePass;
use super::structured_operator_component_pass::StructuredOperatorComponentPass;
use super::structured_overwritten_store_pass::StructuredOverwrittenStorePass;
use super::structured_packed_value_argument_pass::StructuredPackedValueArgumentPass;
use super::structured_paired_induction_pass::StructuredPairedInductionPass;
use super::structured_pivot_switch_merge_pass::StructuredPivotSwitchMergePass;
use super::structured_private_struct_field_pass::StructuredPrivateStructFieldPass;
use super::structured_projected_value_copy_pass::StructuredProjectedValueCopyPass;
use super::structured_range_test_pass::StructuredRangeTestPass;
use super::structured_receiver_cast_pass::StructuredReceiverCastPass;
use super::structured_recovered_box_pass::StructuredRecoveredBoxPass;
use super::structured_reduce_nesting_pass::StructuredReduceNestingPass;
use super::structured_redundant_case_pass::StructuredRedundantCasePass;
use super::structured_redundant_for_guard_pass::StructuredRedundantForGuardPass;
use super::structured_reloaded_read_pass::StructuredReloadedReadPass;
use super::structured_remainder_pass::StructuredRemainderPass;
use super::structured_repeated_guard_pass::StructuredRepeatedGuardPass;
use super::structured_return_forward_pass::StructuredReturnForwardPass;
use super::structured_scaled_counter_pass::StructuredScaledCounterPass;
use super::structured_select_member_pass::StructuredSelectMemberPass;
use super::structured_self_write_pass::StructuredSelfWritePass;
use super::structured_sequential_type_split_pass::StructuredSequentialTypeSplitPass;
use super::structured_single_statement_receiver_pass::StructuredSingleStatementReceiverPass;
use super::structured_span_from_array_pass::StructuredSpanFromArrayPass;
use super::structured_stale_argument_pass::StructuredStaleArgumentPass;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structured_straight_constant_branch_pass::StructuredStraightConstantBranchPass;
use super::structured_string_switch_pass::StructuredStringSwitchPass;
use super::structured_tail_continue_pass::StructuredTailContinuePass;
use super::structured_trivial_construction_pass::StructuredTrivialConstructionPass;
use super::structured_unbound_enum_argument_pass::StructuredUnboundEnumArgumentPass;
use super::structured_unreachable_tail_pass::StructuredUnreachableTailPass;
use super::structured_unused_assign_pass::StructuredUnusedAssignPass;
use super::structured_using_pass::StructuredUsingPass;
use super::structured_value_ctor_replay_pass::StructuredValueCtorReplayPass;
use super::structured_value_property_write_pass::StructuredValuePropertyWritePass;
use super::structured_vector_conversion_pass::StructuredVectorConversionPass;
use super::structured_whole_value_copy_pass::StructuredWholeValueCopyPass;
use super::structured_widened_counter_pass::StructuredWidenedCounterPass;
use super::structured_width_compare_folding_pass::StructuredWidthCompareFoldingPass;
use super::structured_width_mask_pass::StructuredWidthMaskPass;
use super::structured_word_projection_pass::StructuredWordProjectionPass;
use super::structured_work_tail_merge_pass::StructuredWorkTailMergePass;
use super::structured_zero_trip_guard_pass::StructuredZeroTripGuardPass;
use super::structured_zeroed_field_store_pass::StructuredZeroedFieldStorePass;
use super::structuring_options::{
    IStructuredResugaringPass, ResidueProbe, StructuredResugaringContext, StructuringOptions,
};
use super::switch_bounds_guard_pass::SwitchBoundsGuardPass;
use super::switch_guard_hoist_pass::SwitchGuardHoistPass;
use super::tail_merge_pass::TailMergePass;
use super::terminal_tail_duplication::TerminalTailDuplication;
use super::terminator_normalization::TerminatorNormalization;
use super::try_finally_pass::TryFinallyPass;

const MAXIMUM_GOTO_CUTS: usize = 40;
const MAXIMUM_SECOND_ROUND_CUTS: usize = 8;
const MAXIMUM_GREEDY_CUTS: usize = 12;
const CUT_SEARCH_BUDGET: i64 = 1_500_000;
const EFFORT_PER_BUDGET_UNIT: i64 = 64;
const CALL_WEIGHT: i32 = 4;
const FLAG_WEIGHT: i32 = 16;
const FLAG_STATEMENTS: i32 = 4;
const FRUGAL_EXIT_COPY_BUDGET: i32 = 2;

/// C# `ControlFlowStructurer`（sealed 类，隐式无参构造）。
pub struct ControlFlowStructurer;

impl ControlFlowStructurer {
    pub fn new() -> Self {
        Self
    }

    /// C# `Structure(method, options = null)`：`options` 为空时用 `StructuringOptions.Default`。
    pub fn structure(
        &self,
        method: &SemanticMethod,
        options: Option<&StructuringOptions>,
    ) -> StructuredMethod {
        let default_options;
        let options: &StructuringOptions = match options {
            Some(options) => options,
            None => {
                default_options = StructuringOptions::default();
                &default_options
            }
        };
        let registry = jump_table_registry(options);
        let mut restore_original = capture_jump_tables(method, registry.as_ref());
        let (plain, has_compare_trees) = self.structure_core(method.clone(), options, false);
        watch_variant("as if", &plain.body);
        effects_of_variant("as if", method, &plain.body);
        if !has_compare_trees {
            return plain;
        }

        // 方法里有同一选择子上的比较树（见 CompareTreeSwitching）：照 switch 再做一遍，两份里取跳转更少、其次读起来更轻的。
        // 归约会改登记表里本方法的跳转表（尾巴复制给分发块换了目标）：第二遍从原样开始，最后留下的是被选中那一份的状态。
        let mut restore_plain = capture_jump_tables(method, registry.as_ref());
        restore_original.restore();
        let (switched, _) = self.structure_core(method.clone(), options, true);
        watch_variant("as switch", &switched.body);
        effects_of_variant("as switch", method, &switched.body);
        let method_effects = StructuredEffects::of_method(method, true);
        let plain_lost =
            StructuredEffects::lost(&method_effects, &StructuredEffects::of(&plain.body, true))
                .len() as i32;
        let switched_lost = StructuredEffects::lost(
            &method_effects,
            &StructuredEffects::of(&switched.body, true),
        )
        .len() as i32;
        let plain_broken = count_broken_flow(&plain.diagnostics);
        let switched_broken = count_broken_flow(&switched.diagnostics);
        let prefers = switched_broken < plain_broken
            || (switched_broken == plain_broken
                && (switched_lost < plain_lost
                    || (switched_lost == plain_lost
                        && prefers_compare_trees(&switched.body, &plain.body))));
        if env_is("IL2CPP_TRACE_STRUCTURE", "1") {
            eprintln!(
                "[structure compare-trees] {} as switch: {:?}, lost effects {}, goto {}, calls {}, flags {}, size {}; as if: {:?}, lost effects {}, goto {}, calls {}, flags {}, size {} -> {}",
                method.method.name,
                switched.fallback,
                switched_lost,
                gotos(&switched.body),
                calls(&switched.body),
                flags(&switched.body),
                size(&switched.body),
                plain.fallback,
                plain_lost,
                gotos(&plain.body),
                calls(&plain.body),
                flags(&plain.body),
                size(&plain.body),
                if prefers { "as switch" } else { "as if" }
            );
        }

        if prefers {
            return switched;
        }

        restore_plain.restore();
        plain
    }

    fn structure_core(
        &self,
        method_in: SemanticMethod,
        options: &StructuringOptions,
        compare_trees: bool,
    ) -> (StructuredMethod, bool) {
        let mut has_compare_trees = false;
        khymics_core::model::activity::update("structure", "prepare");
        let mut method =
            TerminatorNormalization::apply(method_in, options.switch_provider.as_deref());
        // end_catch 不会抛：它那条异常边与只经它可达的落地点先去掉，catch 臂才不再自成受保护段。
        method = end_catch_unwind_pruning_apply(&method);
        method = split_branching_catch_landing_pads(method);
        method = allocated_null_test_folding_apply(&method);
        // Preserve the reducibility fact before tail duplication.  The latter
        // may split a shared tail and make an originally irreducible dispatcher
        // look reducible to later resugaring passes; those passes still need to
        // know that the source CFG was a multi-entry SCC.
        let mut original_graph = build_graph(&method, options);
        // 正常边与异常边都到不了的块（折掉的类初始化 / once 标志慢路径）先剪掉：
        // 它们会以幽灵前驱的身份给环多出入口，也会骗尾巴复制给它们复制区域。
        let (pruned, pruned_diagnostics) = dead_block_pruning_apply(&method, &original_graph);
        if !same_method(&pruned, &method) {
            method = pruned;
            original_graph = build_graph(&method, options);
        }

        // 循环里转手的 φ 拷贝（每条臂 next = cur、latch 上 cur = next）按干扰图并掉：
        // latch 块里只剩它们时，do-while / for 的回边形状才认得出来。只改局部编号，不动边。
        let coalesced = local_copy_coalescing_apply(&method, &original_graph);
        if !same_method(&coalesced, &method) {
            method = coalesced;
            original_graph = build_graph(&method, options);
        }

        // 机器层抄到前驱末尾的测试接回原来那块：测试块恢复成汇合点，一串 `if (bit) { write; r = true; }` 不再嵌套。
        let tests_rejoined = duplicated_test_rejoining_apply(&method);
        if !same_method(&tests_rejoined, &method) {
            method = tests_rejoined;
            original_graph = build_graph(&method, options);
        }

        // clang 跳转穿线绕过的汇合测试接回来：汇合点恢复成汇合点，后面的尾巴复制不必一段段地指数级抄写。
        let rejoined = threaded_edge_rejoining_apply(&method);
        if !same_method(&rejoined, &method) {
            method = rejoined;
            original_graph = build_graph(&method, options);
        }

        // 同一选择子上的比较树（稀疏 switch 编成的二分查找）收成一处多路分发：几条路共用的 case 体 / default 不再是一串 if 的交叉汇合。
        let switch_registry = jump_table_registry(options);
        if !compare_trees {
            has_compare_trees =
                CompareTreeSwitching::has_trees(&method, &original_graph, switch_registry.as_ref());
        } else {
            let switched_method =
                CompareTreeSwitching::apply(&method, &original_graph, switch_registry.as_ref());
            if !same_method(&switched_method, &method) {
                method = switched_method;
                original_graph = build_graph(&method, options);
            }
        }

        // 短路求值的条件链（A 测 a、只有 A 一个前驱的 B 只测 b、两者共用一个出口）先收成 a || b / a && b：
        // 共用的出口不再是汇合点，后面的尾巴复制就不会把它抄成 `if (a) X; else if (b) X;`。
        let collapsed =
            compound_condition_collapsing_apply(&method, options.switch_provider.as_deref());
        if !same_method(&collapsed, &method) {
            method = collapsed;
            original_graph = build_graph(&method, options);
        }

        let hoisted_copies = landing_copy_hoisting_apply(&method, &original_graph);
        if !same_method(&hoisted_copies, &method) {
            method = hoisted_copies;
            original_graph = build_graph(&method, options);
        }

        let unchanged = redundant_constant_assign_folding_apply(&method);
        if !same_method(&unchanged, &method) {
            method = unchanged;
            original_graph = build_graph(&method, options);
        }

        let merged_headers = nested_loop_header_merging_apply(&method, &original_graph);
        if !same_method(&merged_headers, &method) {
            method = merged_headers;
            original_graph = build_graph(&method, options);
        }

        let terminals_merged = terminal_block_merging_apply(&method, &original_graph);
        if !same_method(&terminals_merged, &method) {
            method = terminals_merged;
            original_graph = build_graph(&method, options);
        }

        let forwarded = forwarding_block_elimination_apply(&method, &original_graph);
        if !same_method(&forwarded, &method) {
            method = forwarded;
            original_graph = build_graph(&method, options);
        }

        if env_is("IL2CPP_TRACE_STRUCTURE", "1") {
            // 归约之前的块图（拷贝合并之后）：每块的语句与正常后继。
            let lines: Vec<String> = method
                .blocks
                .iter()
                .map(|block| {
                    let successors = original_graph
                        .nodes()
                        .get(&block.id)
                        .map(|node| {
                            node.successors()
                                .iter()
                                .map(|edge| format!("B{}", edge.target))
                                .collect::<Vec<_>>()
                                .join(",")
                        })
                        .unwrap_or_default();
                    let block_stmt =
                        StructuredStatementFactory::block(block.statements.iter().map(
                            |statement| StructuredStatement::Semantic {
                                statement: statement.clone(),
                                evidence: statement.evidence.clone(),
                            },
                        ));
                    format!(
                        "B{} -> [{}]\n{}",
                        block.id,
                        successors,
                        StructuredDump::render(&block_stmt)
                    )
                })
                .collect();
            eprintln!("[structure blocks]\n{}", lines.join("\n"));
        }

        let original_irreducible = C_ST_ANALYZE.time(|| ControlFlowAnalysis::analyze(&original_graph)).is_irreducible();
        let jump_table_registry = jump_table_registry(options);
        let mut restore_jump_tables = capture_jump_tables(&method, jump_table_registry.as_ref());
        let mut duplicated = split_webs(
            TerminalTailDuplication::apply(
                method.clone(),
                jump_table_registry.as_ref(),
                false,
                None,
                options.switch_provider.as_deref(),
            ),
            options,
        );
        let mut graph = build_graph(&duplicated, options);
        let mut analysis = C_ST_ANALYZE.time(|| ControlFlowAnalysis::analyze(&graph));
        let mut tails_only = false;
        let mut frugal_chosen = false;
        let mut tails_only_reason: Option<String> = None;
        if !original_irreducible && analysis.is_irreducible() {
            // 复制前可约、复制后多入口：多入口是复制造出来的（工作链 / 中段重合段 / 穿进 case 的体
            // 被复制给了环外前驱），不是源码的形状。退回只撤销抛异常 / 返回尾巴的合并重跑——那两类区域
            // 封闭，复制只删边不加边，可约性保得住。复制改过的跳转表先恢复原样。
            restore_jump_tables.restore();
            duplicated = split_webs(
                TerminalTailDuplication::apply(
                    method.clone(),
                    jump_table_registry.as_ref(),
                    true,
                    None,
                    options.switch_provider.as_deref(),
                ),
                options,
            );
            graph = build_graph(&duplicated, options);
            analysis = C_ST_ANALYZE.time(|| ControlFlowAnalysis::analyze(&graph));
            tails_only = true;
            tails_only_reason =
                Some("Tail duplication would turn the reducible CFG into a multi-entry one; copying only throw/return tails instead.".to_string());
        }

        // 多入口的环（跳转穿线跳过了环头的判断，直接进环体）：把次入口到环头的那一段为环外前驱各复制一份，环只剩一个入口（受控节点分裂）。
        if analysis.is_irreducible()
            && options.split_irreducible_entries
            && !env_is("IL2CPP_NODESPLIT", "0")
        {
            if let Some(split) =
                irreducible_entry_splitting_apply(&duplicated, jump_table_registry.as_ref())
            {
                let split_graph = build_graph(&split, options);
                let split_analysis = C_ST_ANALYZE.time(|| ControlFlowAnalysis::analyze(&split_graph));
                if !split_analysis.is_irreducible() {
                    duplicated = split;
                    graph = split_graph;
                    analysis = split_analysis;
                }
            }
        }

        // 带 jump table 的方法照常尝试归约：区域归约器把它当成 N 路的 if 收成
        // 一条 switch。只有没解出表的间接分支才没法归约——那种目标未知，
        // 连边都建不出来。
        if env_is("IL2CPP_TRACE_DUPBLOCKS", "1") {
            // 尾巴复制之后、归约之前的块图（只列正常后继与前驱数），看复制后还有哪些块多前驱。
            let mut incoming: HashMap<i32, usize> = HashMap::new();
            for node in graph.nodes().values() {
                let targets: HashSet<i32> =
                    node.successors().iter().map(|edge| edge.target).collect();
                for target in targets {
                    *incoming.entry(target).or_insert(0) += 1;
                }
            }
            let lines: Vec<String> = duplicated
                .blocks
                .iter()
                .map(|block| {
                    let successors = graph
                        .nodes()
                        .get(&block.id)
                        .map(|node| {
                            let mut seen: HashSet<i32> = HashSet::new();
                            let mut parts: Vec<String> = Vec::new();
                            for edge in node.successors().iter() {
                                if seen.insert(edge.target) {
                                    parts.push(format!("B{}", edge.target));
                                }
                            }
                            parts.join(",")
                        })
                        .unwrap_or_default();
                    let rendered: Vec<String> = block
                        .statements
                        .iter()
                        .map(|statement| {
                            StructuredDump::render(&StructuredStatementFactory::block([
                                StructuredStatement::Semantic {
                                    statement: statement.clone(),
                                    evidence: statement.evidence.clone(),
                                },
                            ]))
                            .trim()
                            .replace('\n', " ")
                        })
                        .collect();
                    format!(
                        "B{} preds={} -> [{}] {}",
                        block.id,
                        incoming.get(&block.id).copied().unwrap_or(0),
                        successors,
                        rendered.join(" ; ")
                    )
                })
                .collect();
            eprintln!("[structure duplicated]\n{}", lines.join("\n"));
        }

        let mut reducible = is_reducible(&graph, &analysis, options);
        let mut attempt_failure: Option<String> = None;
        let mut search = ReductionSearch::new(
            C_ST_FLOW_MODEL.time(|| FlowModel::of_graph(&graph)).0,
            None,
            options.cancellation_token.clone(),
        );
        let mut attempt = if reducible {
            khymics_core::model::activity::update("structure", "reduce:full");
            let (found, failure) = try_reduce(&graph, &analysis, &mut search, i32::MAX);
            attempt_failure = failure;
            found
        } else {
            None
        };
        // 全量复制归约成功（没有切边）时，若它比只拆抛异常 / 返回尾巴的版本多抄了工作链 / 薄汇合，也试一次精简版：
        // 两个都收得成、切边一样少时取抄得少的那个——更接近原来的代码量（源码在 switch 之后的公共收尾就不会被抄进每条臂）。
        let lean_probe =
            if !tails_only && attempt.as_ref().is_some_and(|found| found.cut_edges == 0) {
                Some(TerminalTailDuplication::apply(
                    method.clone(),
                    None,
                    true,
                    None,
                    None,
                ))
            } else {
                None
            };
        let prefer_lean = lean_probe
            .as_ref()
            .is_some_and(|probe| probe.blocks.len() < duplicated.blocks.len());
        if !tails_only
            && (attempt.is_none()
                || attempt.as_ref().is_some_and(|found| found.cut_edges > 0)
                || prefer_lean)
        {
            // 全量复制后归约不了（或要靠显式 goto 才收得成）：工作链 / 薄汇合 / 中段重合段 / 穿进 case 的复制只为归约服务，
            // 有时正是它们把归约器带进了收错的形状（转移核对拒掉）或多出汇合边。只拆抛异常 / 返回尾巴的版本再归约一次，
            // 收得成而且 goto 更少就用它；否则仍用全量复制那一版——它撤销了更多尾部合并，
            // 后面的 goto 整理对它更熟。
            let mut restore_full = capture_jump_tables(&method, jump_table_registry.as_ref());
            restore_jump_tables.restore();
            let lean = split_webs(
                TerminalTailDuplication::apply(
                    method.clone(),
                    jump_table_registry.as_ref(),
                    true,
                    None,
                    options.switch_provider.as_deref(),
                ),
                options,
            );
            let lean_graph = build_graph(&lean, options);
            let lean_analysis = C_ST_ANALYZE.time(|| ControlFlowAnalysis::analyze(&lean_graph));
            let mut lean_search = ReductionSearch::new(
                C_ST_FLOW_MODEL.time(|| FlowModel::of_graph(&lean_graph)).0,
                None,
                options.cancellation_token.clone(),
            );
            // 仅当 leanAttempt 满足下方接受条件时才可能被采纳：
            // - attempt == null：任意切边数都可采纳；
            // - attempt.CutEdges == 0（preferLean）：仅接受 0 切边，无需跑切边搜索；
            // - attempt.CutEdges > 0：仅接受严格更少切边（< attempt.CutEdges）。
            // 若 leanGraph 与原 graph 拓扑完全同构且原 attempt 已失败，则无需把同一场切边搜索重跑一遍。
            let lean_max_cuts = match &attempt {
                None => i32::MAX,
                Some(found) if found.cut_edges == 0 => 0,
                Some(found) => found.cut_edges - 1,
            };
            let lean_attempt = if attempt.is_none() && same_graph_topology(&graph, &lean_graph) {
                None
            } else if is_reducible(&lean_graph, &lean_analysis, options) {
                khymics_core::model::activity::update("structure", "reduce:lean");
                try_reduce(&lean_graph, &lean_analysis, &mut lean_search, lean_max_cuts).0
            } else {
                None
            };
            // 切边一样少时比的是归约结果真写出来的语句数：复制的块少，归约器自己照抄进各臂的出口 / continue 前奏可能更多。
            // 语句数也一样时再比跳转（break / continue / goto）：精简版常是把循环末尾抄进一条 `…; continue;` 路径、换掉全量版里按臂抄回的尾合并
            // （协程循环里各臂的 `SetNextStep()` 被 clang 并成一块，全量版每臂一份、yield 只有一份），源码不会在 continue 前把循环末尾再写一遍。
            let accepted = lean_attempt.as_ref().is_some_and(|lean_found| {
                attempt.as_ref().is_none_or(|found| {
                    lean_found.cut_edges < found.cut_edges
                        || (prefer_lean
                            && lean_found.cut_edges == found.cut_edges
                            && (semantic_statements(&lean_found.body)
                                < semantic_statements(&found.body)
                                || (semantic_statements(&lean_found.body)
                                    == semantic_statements(&found.body)
                                    && jumps(&lean_found.body) <= jumps(&found.body))))
                })
            });
            if accepted {
                let lean_found = lean_attempt.expect("accepted 蕴含 leanAttempt 非空");
                tails_only_reason = Some(if attempt.is_none() {
                    "Full tail duplication was not reducible; copying only throw/return tails is reducible.".to_string()
                } else if lean_found.cut_edges < attempt.as_ref().expect("已接受分支").cut_edges
                {
                    "Copying only throw/return tails uses fewer explicit gotos than full duplication.".to_string()
                } else {
                    "Copying only throw/return tails reduces cleanly and copies less code.".to_string()
                });
                duplicated = lean;
                graph = lean_graph;
                analysis = lean_analysis;
                tails_only = true;
                search = lean_search;
                reducible = true;
                attempt = Some(lean_found);
                attempt_failure = None;
            } else {
                restore_full.restore();
            }
        }

        // 归约结果比 CFG 多出语句：尾巴复制、或多前驱的出口照抄进了各臂。再试一份只拆抛异常尾巴和小段返回尾巴、
        // 归约时出口也只抄小块的版本——共享的正文在源码里本来只写一次。切边不多于原版、语句更少才用它。
        // 还多就再试一份只抄 return 本身的（<c>if (p) { if (a) { X(); return; } Y(); } Tail();</c>，Singleton.Awake 的 OnAwake 只有一份）。
        // 前两份都归约不了时也试这两份：共享的收尾不抄，它就还是汇合点。try 之后那段以 return 收尾的续流被抄给了 try 里的几个前驱之后，
        // 受保护段有了两个互不后支配的出口（其实是同一段代码的两份），try 收不成——那正是抄出来的毛病，收得成的那份就用。
        for budget in [FRUGAL_EXIT_COPY_BUDGET, 0] {
            if attempt.as_ref().is_some_and(|found| {
                semantic_statements(&found.body) <= payload_statements(&method)
            }) {
                break;
            }

            let mut restore_chosen = capture_jump_tables(&method, jump_table_registry.as_ref());
            restore_jump_tables.restore();
            let frugal = split_webs(
                TerminalTailDuplication::apply(
                    method.clone(),
                    jump_table_registry.as_ref(),
                    false,
                    Some(budget),
                    options.switch_provider.as_deref(),
                ),
                options,
            );
            let frugal_graph = build_graph(&frugal, options);
            let frugal_analysis = C_ST_ANALYZE.time(|| ControlFlowAnalysis::analyze(&frugal_graph));
            let mut frugal_search = ReductionSearch::new(
                C_ST_FLOW_MODEL.time(|| FlowModel::of_graph(&frugal_graph)).0,
                Some(budget),
                options.cancellation_token.clone(),
            );
            // 下方接受条件：attempt == null 时只认 0 切边（frugalAttempt.CutEdges == 0）；
            // attempt != null 时只认切边数不超过 attempt.CutEdges。按此上限裁剪无望被采纳的切边轮次，输出严格等价。
            let frugal_max_cuts = attempt.as_ref().map_or(0, |found| found.cut_edges);
            let frugal_attempt = if !frugal_analysis.is_irreducible()
                && is_reducible(&frugal_graph, &frugal_analysis, options)
            {
                khymics_core::model::activity::update("structure", &format!("reduce:frugal:{budget}"));
                try_reduce(
                    &frugal_graph,
                    &frugal_analysis,
                    &mut frugal_search,
                    frugal_max_cuts,
                )
                .0
            } else {
                None
            };
            // 还有没解开的读（`x = c ? typeof(A) : typeof(B)` 汇合之后读静态字段）时不省：抄进各臂类型才定得下来。
            // 归约不了时只收不靠显式 goto 的那种：要切边才收得成的未必比支配树形态好。
            let accepted = frugal_attempt.as_ref().is_some_and(|found| {
                match &attempt {
                    None => found.cut_edges == 0,
                    Some(current) => {
                        found.cut_edges <= current.cut_edges
                            && semantic_statements(&found.body)
                                < semantic_statements(&current.body)
                            && (budget != 0
                                || !StructuredExpressionWalk::all(&found.body)
                                    .iter()
                                    .any(|node| {
                                        matches!(
                                            &node.kind,
                                            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                                                if &**name == "load.unknown"
                                                    || &**name == "load.compound"
                                        )
                                    }))
                            // 共用的尾巴读各臂定的值（`M(a, b)`，a、b 是汇合局部）时也不省：源码里多半是各臂各调一次，LLVM 把它们并到了一起。尾巴不读汇合局部才是源码就写一次的。
                            && (budget != 0
                                || multiply_written(&found.body)
                                    <= multiply_written(&current.body))
                    }
                }
            });
            if accepted {
                tails_only_reason = Some(if attempt.is_none() {
                    "Both duplicated-tail versions were not reducible; sharing the tail (written once at the join point) is reducible."
                        .to_string()
                } else {
                    "Sharing the tail body once at the join point copies less code than duplicating it into each arm.".to_string()
                });
                let found = frugal_attempt.expect("accepted 蕴含 frugalAttempt 非空");
                duplicated = frugal;
                graph = frugal_graph;
                analysis = frugal_analysis;
                tails_only = true;
                frugal_chosen = true;
                search = frugal_search;
                attempt = Some(found);
                reducible = true;
                attempt_failure = None;
            } else {
                restore_chosen.restore();
            }
        }
        let _ = tails_only;

        let undupped = method.clone();
        method = duplicated;
        let mut diagnostics: Vec<DecompilerDiagnostic> = method.diagnostics.items();
        diagnostics.extend(pruned_diagnostics.iter().cloned());
        diagnostics.extend(graph.diagnostics().iter().cloned());
        if let Some(why) = &tails_only_reason {
            diagnostics.push(DecompilerDiagnostic::new(
                "STR_TAILDUP_TAILS_ONLY",
                DiagnosticSeverity::Info,
                why.clone(),
            ));
        }

        if options.has_exception_regions {
            diagnostics.push(DecompilerDiagnostic::new(
                "STR_EH_UNSUPPORTED",
                DiagnosticSeverity::Warning,
                "SemanticMethod has no exception edges or handler regions yet; EH is not guessed and explicit diagnostics are kept.",
            ));
        }

        if graph.nodes().values().any(|node| node.switch.is_some()) {
            diagnostics.push(DecompilerDiagnostic::new(
                "STR_SWITCH_EXPLICIT",
                DiagnosticSeverity::Info,
                "Jump table is wired through the switch interface and preserved as a single-evaluation explicit transfer.",
            ));
        }

        if analysis.is_irreducible() {
            diagnostics.push(DecompilerDiagnostic::new(
                "STR_IRREDUCIBLE_CFG",
                DiagnosticSeverity::Warning,
                "Detected a multi-entry strongly connected component; cannot recover a natural loop.",
            ));
        }

        let mut body: StructuredStatement;
        let mut fallback: StructuringFallback;
        let mut report: ControlFlowCoverageReport;
        if !reducible {
            attempt_failure = Some(describe_not_reducible(&graph, &analysis, options));
        }
        if let Some(found) = &attempt {
            body = found.body.clone();
            report = found.report.clone();
            fallback = StructuringFallback::Structured;
            if found.cut_edges > 0 {
                diagnostics.push(DecompilerDiagnostic::new(
                    "STR_REGION_GOTO_CUT",
                    DiagnosticSeverity::Info,
                    format!(
                        "After moving {} join edges to explicit goto, the remaining control flow reduced.",
                        found.cut_edges
                    ),
                ));
            }
        } else {
            if let Some(reason) = &attempt_failure {
                diagnostics.push(DecompilerDiagnostic::new(
                    "STR_REGION_REDUCTION_FAILED",
                    DiagnosticSeverity::Info,
                    reason.clone(),
                ));
            }

            // IL2CPP_TRACE_STRFAIL=1：整镜像导出时每个归约失败的方法打一行（方法、块数、失败原因），按原因分族普查。
            if env_is("IL2CPP_TRACE_STRFAIL", "1") {
                eprintln!(
                    "[strfail] {}\tblocks={}\t{}",
                    method.method.name,
                    method.blocks.len(),
                    attempt_failure.as_deref().unwrap_or("(no reason recorded)")
                );
            }

            diagnostics.push(DecompilerDiagnostic::new(
                "STR_REGION_FALLBACK",
                DiagnosticSeverity::Info,
                "CFG could not be fully reduced to sequence/if/natural loops; using explicit control flow.",
            ));
            if search.rejected > 0 {
                diagnostics.push(DecompilerDiagnostic::new(
                    "STR_REGION_FLOW_REJECTED",
                    DiagnosticSeverity::Info,
                    format!(
                        "Discarded {} region-reduction outputs that were not equivalent to the CFG control flow.",
                        search.rejected
                    ),
                ));
            }

            let (fb_body, fb_kind, fb_report) = build_fallback(
                &method,
                &graph,
                &analysis,
                options,
                &mut diagnostics,
                search.flow.as_ref(),
            );
            body = fb_body;
            fallback = fb_kind;
            report = fb_report;
        }

        // 区域归约要靠切边（显式 goto 承载汇合边）才收得成时，支配树结构化常常好得多（循环嵌在支配者里，
        // 汇合只在真正的合流点）；两份都跑完 resugaring，取 goto 少的，平手留归约版。
        let has_graph_exception_edges = graph.nodes().values().any(|node| {
            node.successors()
                .iter()
                .any(|edge| edge.kind == StructuredEdgeKind::Exception)
        });
        if attempt.as_ref().is_some_and(|found| found.cut_edges > 0)
            && !options.has_exception_regions
            && !has_graph_exception_edges
        {
            let mut tree_diagnostics = diagnostics.clone();
            let (tree_body, tree_fallback, tree_report) = build_fallback(
                &method,
                &graph,
                &analysis,
                options,
                &mut tree_diagnostics,
                search.flow.as_ref(),
            );
            if tree_fallback == StructuringFallback::DominatorTree && tree_report.is_complete() {
                let mut region_diagnostics = diagnostics.clone();
                let region_body = resugar(
                    body.clone(),
                    fallback,
                    &mut region_diagnostics,
                    &method,
                    &graph,
                    original_irreducible,
                    options,
                );
                let tree_result = resugar(
                    tree_body,
                    tree_fallback,
                    &mut tree_diagnostics,
                    &method,
                    &graph,
                    original_irreducible,
                    options,
                );
                if count_gotos(&tree_result) < count_gotos(&region_body) {
                    tree_diagnostics.push(DecompilerDiagnostic::new(
                        "STR_REGION_CUT_DOMTREE",
                        DiagnosticSeverity::Info,
                        format!(
                            "Region reduction would cut {} edges; dominator-tree structuring uses fewer gotos, using it instead.",
                            attempt.as_ref().expect("cut 分支").cut_edges
                        ),
                    ));
                    body = tree_result;
                    fallback = tree_fallback;
                    report = tree_report;
                    diagnostics = tree_diagnostics;
                } else {
                    body = region_body;
                    diagnostics = region_diagnostics;
                }
            } else {
                body = resugar(
                    body.clone(),
                    fallback,
                    &mut diagnostics,
                    &method,
                    &graph,
                    original_irreducible,
                    options,
                );
            }
        } else if attempt.as_ref().is_some_and(|found| found.cut_edges == 0)
            && !frugal_chosen
            && !options.has_exception_regions
            && !has_graph_exception_edges
            && semantic_statements(&attempt.as_ref().expect("cut 分支").body)
                > payload_statements(&undupped)
            && !graph.nodes().values().any(|node| node.switch.is_some())
            && let Some(lean) = tails_only_alternative(&undupped, options)
        {
            // 全量复制零切边，却把汇合后的正文抄进了各个前驱（一串守卫子句之后的公共收尾被当成 || 的 then 复制、条件穿线后的汇合
            // 收尾被当成共享 epilogue 复制）。只拆小尾巴的节俭版区域归约要切边，按支配树结构化却常常一个 goto 都不剩、代码也少得多。
            // 三份都跑完 resugaring：没还原的残留少的优先，再比 goto、语义语句，都平手留全量版。
            let mut full_diagnostics = diagnostics.clone();
            let full_body = resugar(
                body.clone(),
                fallback,
                &mut full_diagnostics,
                &method,
                &graph,
                original_irreducible,
                options,
            );
            let full_method = method.clone();
            let _full_graph = graph.clone();
            method = lean.method.clone();
            graph = lean.graph.clone();
            let mut lean_diagnostics: Vec<DecompilerDiagnostic> = method.diagnostics.items();
            lean_diagnostics.extend(pruned_diagnostics.iter().cloned());
            lean_diagnostics.extend(graph.diagnostics().iter().cloned());
            lean_diagnostics.push(DecompilerDiagnostic::new(
                "STR_TAILDUP_TAILS_ONLY",
                DiagnosticSeverity::Info,
                "Full duplication copies the post-join body into every predecessor; the frugal small-tail version has no more gotos and less code.",
            ));
            let mut region_diagnostics = lean_diagnostics.clone();
            let mut lean_region: Option<StructuredStatement> = None;
            if let Some(lean_attempt) = &lean.attempt {
                region_diagnostics.push(DecompilerDiagnostic::new(
                    "STR_REGION_GOTO_CUT",
                    DiagnosticSeverity::Info,
                    format!(
                        "After moving {} join edges to explicit goto, the remaining control flow reduced.",
                        lean_attempt.cut_edges
                    ),
                ));
                lean_region = Some(resugar(
                    lean_attempt.body.clone(),
                    StructuringFallback::Structured,
                    &mut region_diagnostics,
                    &method,
                    &graph,
                    original_irreducible,
                    options,
                ));
            }

            let mut tree_diagnostics = lean_diagnostics.clone();
            let (tree_body, tree_fallback, tree_report) = build_fallback(
                &lean.method,
                &lean.graph,
                &lean.analysis,
                options,
                &mut tree_diagnostics,
                lean.search.flow.as_ref(),
            );
            let lean_tree = if tree_fallback == StructuringFallback::DominatorTree
                && tree_report.is_complete()
            {
                Some(resugar(
                    tree_body,
                    tree_fallback,
                    &mut tree_diagnostics,
                    &lean.method,
                    &lean.graph,
                    original_irreducible,
                    options,
                ))
            } else {
                None
            };
            // 残留探针：管线装了工厂（真探针适配器）用真探针；无工厂回退近似桩（见桩 NOTE）。
            let probe: Arc<dyn ResidueProbe> = match &options.residue_probe_factory {
                Some(factory) => factory.probe_for(&method),
                None => Arc::new(CSharpResidueProbeShim),
            };
            // 残留：复制与否会改变 resugaring 认不认得出跨块的模式——类层级检查要先汇成 `depth && slot` 一个条件才收得成
            // `obj is T`，没汇成的就剩成 Il2CppIntrinsics.Invoke。
            // 语句数里一个 `while (true)` 记两句：条件丢在循环里至少多一句 `if (…) break;`，循环头上又少了条件。
            // ViewportVis.UpdateVis 三份语句数相同，full 那份把走完的出口连同收尾留在 `while (true)` 头上，另一份是 `for (…; i < corners.Length; …)`；
            // SpecialOffersManager.CalculateOfferTimer 的 full 那份多抄了一句收尾、换来 `for`，frugal 那份少一句、是 `while (true)`。
            // 源码本来就是 `while (true)` 的，几份一样，不受影响。
            // 标志位（只装真假常数、拿来记「走到了哪」的局部）按语句口径另记 FlagStatements 句：与 Weight 里 FlagWeight 按大小口径的分量相当。
            // 不记的话退回支配树那份靠几个合成标志「少几句」就赢（g2 LocaleFontSwitcher.GetFallbacksForLocale：四个标志、字符串 switch 没了）。
            let score = |candidate: &StructuredStatement| -> (i32, i32, i32, i32) {
                let unbounded = count_unbounded_loops(candidate);
                (
                    probe.count(candidate),
                    count_gotos(candidate),
                    semantic_statements(candidate)
                        + 2 * unbounded
                        + FLAG_STATEMENTS * flags(candidate),
                    unbounded,
                )
            };
            struct Best {
                body: StructuredStatement,
                fallback: StructuringFallback,
                report: ControlFlowCoverageReport,
                diagnostics: Vec<DecompilerDiagnostic>,
                lean: bool,
                score: (i32, i32, i32, i32),
            }
            let mut best = Best {
                body: full_body.clone(),
                fallback,
                report: report.clone(),
                diagnostics: full_diagnostics,
                lean: false,
                score: score(&full_body),
            };
            let full_score = best.score;
            let region_report = lean
                .attempt
                .as_ref()
                .map_or_else(|| report.clone(), |found| found.report.clone());
            let candidates: Vec<Option<Best>> = vec![
                lean_region.as_ref().map(|candidate_body| Best {
                    body: candidate_body.clone(),
                    fallback: StructuringFallback::Structured,
                    report: region_report.clone(),
                    diagnostics: region_diagnostics.clone(),
                    lean: true,
                    score: score(candidate_body),
                }),
                lean_tree.as_ref().map(|candidate_body| Best {
                    body: candidate_body.clone(),
                    fallback: tree_fallback,
                    report: tree_report.clone(),
                    diagnostics: tree_diagnostics.clone(),
                    lean: true,
                    score: score(candidate_body),
                }),
            ];
            for candidate in candidates.into_iter().flatten() {
                if candidate.score < best.score {
                    best = candidate;
                }
            }

            // IL2CPP_TRACE_TAILDUP=1：三份的 (残留, goto, 语义语句) 与选中的那份。
            if env_is("IL2CPP_TRACE_TAILDUP", "1") {
                eprintln!(
                    "[taildup choose] {} full={:?} frugal={} tree={} → {}",
                    method.method.name,
                    full_score,
                    lean_region
                        .as_ref()
                        .map_or("-".to_string(), |body| format!("{:?}", score(body))),
                    lean_tree
                        .as_ref()
                        .map_or("-".to_string(), |body| format!("{:?}", score(body))),
                    if best.lean {
                        format!("{:?}", best.fallback)
                    } else {
                        "full".to_string()
                    }
                );
            }

            body = best.body;
            fallback = best.fallback;
            report = best.report;
            diagnostics = best.diagnostics;
            if !best.lean {
                method = full_method;
                // graph 的全量图赋值后无读取（后续路径用 method/full_graph），省略。
            }
        } else {
            body = resugar(
                body.clone(),
                fallback,
                &mut diagnostics,
                &method,
                &graph,
                original_irreducible,
                options,
            );
        }

        if !report.is_complete() {
            diagnostics.push(DecompilerDiagnostic::new(
                "STR_EDGE_COVERAGE_FAILED",
                DiagnosticSeverity::Error,
                format!("Still {} CFG edges are uncovered.", report.missing_edges.len()),
            ));
        }

        body = self.structure_nested_lambdas(&body, options);
        // 显示类里缓存的 lambda（`<>9__N`）拆成局部之后读写都在内层 lambda 里：要等内层的体结构化完、捕获单元解回局部才看得见。
        body = structured_cached_lambda_fold(&body);
        if env_is("IL2CPP_TRACE_STRUCTURE", "1") {
            eprintln!("[structure final]\n{}", StructuredDump::render(&body));
        }

        let mut structured =
            StructuredMethod::new(&method, Box::new(body), fallback, Arc::from(diagnostics));
        structured.edge_coverage = Some(report);
        structured.locals = Some(method.locals.clone());
        (structured, has_compare_trees)
    }

    /// C# `StructureNestedLambdas`：带块图的 lambda 在外层结构化完成后递归结构化。
    fn structure_nested_lambdas(
        &self,
        body: &StructuredStatement,
        options: &StructuringOptions,
    ) -> StructuredStatement {
        khymics_core::model::activity::update("structure", "nested-lambdas");
        StructuredExpressionMap::map(
            body,
            &|expression: Arc<SemanticExpression>| {
                let SemanticExpressionKind::Lambda {
                    delegate_type,
                    parameters,
                    body: lambda_body,
                    graph: Some(graph),
                    structured_body: None,
                    type_parameters,
                } = &expression.kind
                else {
                    return expression;
                };
                let bucket = SemanticLocalRenumbering::own_bucket(graph);
                let mut enclosing = options.enclosing_buckets.clone();
                enclosing.insert(options.local_bucket);
                let (encoded, cells) = captured_local_cells_encode(graph, &enclosing);
                let mut nested_options = clone_options_shallow(options);
                nested_options.has_exception_regions = false;
                nested_options.local_bucket = bucket;
                nested_options.enclosing_buckets = enclosing;
                let structured = self.structure(&encoded, Some(&nested_options));
                let decoded = super::captured_local_cells::CapturedLocalCells::decode(
                    &structured.body,
                    &cells,
                );
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Lambda {
                        delegate_type: delegate_type.clone(),
                        parameters: parameters.clone(),
                        body: lambda_body.clone(),
                        graph: Some(graph.clone()),
                        structured_body: Some(Box::new(decoded)),
                        type_parameters: type_parameters.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        )
    }
}

/// C# `CancellationToken.ThrowIfCancellationRequested()`：取消即抛（管线按方法兜住）。
/// 与已落盘的 `RegionStructurer` 同口径以 `panic_any(CancellationError)` 传播。
fn throw_if_cancelled(token: &CancellationToken) {
    if let Err(err) = token.throw_if_cancellation_requested() {
        std::panic::panic_any(err);
    }
}

/// 缓存已知 `IL2CPP_*` 开关的读取（`std::env::var` 在 Windows 上每次都有查找与分配开销，
/// 而这些开关在每块 / 每趟循环里被反复查询；运行期间环境不变）。
fn env_is(name: &str, value: &str) -> bool {
    let known: Option<Option<&'static str>> = match name {
        "IL2CPP_TRACE_STRUCTURE" => Some(crate::cached_env!("IL2CPP_TRACE_STRUCTURE")),
        "IL2CPP_NODESPLIT" => Some(crate::cached_env!("IL2CPP_NODESPLIT")),
        "IL2CPP_TRACE_DUPBLOCKS" => Some(crate::cached_env!("IL2CPP_TRACE_DUPBLOCKS")),
        "IL2CPP_TRACE_STRFAIL" => Some(crate::cached_env!("IL2CPP_TRACE_STRFAIL")),
        "IL2CPP_TRACE_TAILDUP" => Some(crate::cached_env!("IL2CPP_TRACE_TAILDUP")),
        "IL2CPP_TRACE_PASSTIME" => Some(crate::cached_env!("IL2CPP_TRACE_PASSTIME")),
        "IL2CPP_NO_DEFGATE" => Some(crate::cached_env!("IL2CPP_NO_DEFGATE")),
        "IL2CPP_NO_EFFECTGATE" => Some(crate::cached_env!("IL2CPP_NO_EFFECTGATE")),
        "IL2CPP_TRACE_WATCH_DUMP" => Some(crate::cached_env!("IL2CPP_TRACE_WATCH_DUMP")),
        "IL2CPP_TRACE_DOMTREE" => Some(crate::cached_env!("IL2CPP_TRACE_DOMTREE")),
        "IL2CPP_TRACE_PASSCHECK" => Some(crate::cached_env!("IL2CPP_TRACE_PASSCHECK")),
        "IL2CPP_TRACE_CUTS" => Some(crate::cached_env!("IL2CPP_TRACE_CUTS")),
        "IL2CPP_TRACE_PATHCHECK" => Some(crate::cached_env!("IL2CPP_TRACE_PATHCHECK")),
        _ => None,
    };
    match known {
        Some(actual) => actual == Some(value),
        None => std::env::var(name).ok().as_deref() == Some(value),
    }
}

fn effects_of_variant(name: &str, method: &SemanticMethod, body: &StructuredStatement) {
    if StructuredEffects::trace() {
        let lost = StructuredEffects::lost(
            &StructuredEffects::of_method(method, true),
            &StructuredEffects::of(body, true),
        );
        if !lost.is_empty() {
            eprintln!(
                "[effects variant {}] {} lost: {}",
                name,
                method.method.name,
                lost.join(" ")
            );
        }
    }
}

fn occurrences(text: &str, watched: &str) -> i32 {
    if watched.is_empty() {
        return 0;
    }
    let mut count = 0;
    let mut from = 0;
    while let Some(at) = text[from..].find(watched) {
        count += 1;
        from += at + watched.len();
    }
    count
}

fn watch_variant(name: &str, body: &StructuredStatement) {
    if let Some(watched) = crate::cached_env!("IL2CPP_TRACE_WATCH")
        && !watched.is_empty()
    {
        let text = StructuredDump::render(body);
        let count = occurrences(&text, &watched);
        eprintln!("[watch variant {}] '{}' {}", name, watched, count);
    }
}

/// 照 switch 归约的那份比照 if 归约的那份好：goto 更少；一样多时读起来更轻（见 `weight`）。
/// 打平取照 if 的那份——那是原来的写法。
fn prefers_compare_trees(switched: &StructuredStatement, plain: &StructuredStatement) -> bool {
    let mine = (gotos(switched), weight(switched));
    let other = (gotos(plain), weight(plain));
    mine < other
}

/// 读起来有多重：大小，每个调用点另加 `CallWeight`、每个标志位另加 `FlagWeight`。
fn weight(body: &StructuredStatement) -> i32 {
    size(body) + CALL_WEIGHT * calls(body) + FLAG_WEIGHT * flags(body)
}

/// 只装真假常数的局部有几个（每次赋值都是 `true` / `false`）：那是拿变量记「走到了哪」。
fn flags(body: &StructuredStatement) -> i32 {
    let mut constant_only: HashMap<i32, bool> = HashMap::new();
    fn collect(statement: &StructuredStatement, constant_only: &mut HashMap<i32, bool>) {
        if let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
            && let SemanticStatementKind::Assign { target, value } = &semantic.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            let is_bool_const = matches!(
                &value.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(_),
                    ..
                }
            );
            let entry = constant_only.entry(*id).or_insert(true);
            *entry = *entry && is_bool_const;
        }
        for child in nested(statement) {
            collect(&child, constant_only);
        }
    }
    collect(body, &mut constant_only);
    constant_only.values().filter(|value| **value).count() as i32
}

fn nested(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut children = vec![(**then).clone()];
            if let Some(otherwise) = otherwise {
                children.push((**otherwise).clone());
            }
            children
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![(**body).clone()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut children: Vec<StructuredStatement> = cases
                .iter()
                .map(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        unreachable!("Switch.cases 恒为 SwitchCase 变体")
                    };
                    (**body).clone()
                })
                .collect();
            children.push((**default).clone());
            children
        }
        StructuredStatement::Try { .. } => StructuredBlocks::children(statement),
        _ => Vec::new(),
    }
}

/// 调用点（含构造）的个数。
fn calls(body: &StructuredStatement) -> i32 {
    StructuredExpressionWalk::all(body)
        .iter()
        .filter(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
            )
        })
        .count() as i32
}

/// 写出来有多大：语句的个数加上里面表达式节点的个数。
fn size(body: &StructuredStatement) -> i32 {
    statements_count(body) + StructuredExpressionWalk::all(body).len() as i32
}

/// 语句的个数：控制语句自己算一句，return / throw 也算。break / continue / 标签只是写法，不算。
fn statements_count(statement: &StructuredStatement) -> i32 {
    match statement {
        StructuredStatement::Block { statements, .. } => {
            statements.iter().map(statements_count).sum()
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            1 + statements_count(then)
                + otherwise
                    .as_ref()
                    .map_or(0, |otherwise| statements_count(otherwise))
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => 1 + statements_count(body),
        StructuredStatement::Switch { cases, default, .. } => {
            1 + cases
                .iter()
                .map(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        unreachable!("Switch.cases 恒为 SwitchCase 变体")
                    };
                    statements_count(body)
                })
                .sum::<i32>()
                + statements_count(default)
        }
        StructuredStatement::Try { .. } => {
            1 + StructuredBlocks::children(statement)
                .iter()
                .map(statements_count)
                .sum::<i32>()
        }
        StructuredStatement::Break { .. }
        | StructuredStatement::Continue { .. }
        | StructuredStatement::Label { .. } => 0,
        _ => 1,
    }
}

fn gotos(statement: &StructuredStatement) -> i32 {
    match statement {
        StructuredStatement::Goto { .. } => 1,
        StructuredStatement::Block { statements, .. } => statements.iter().map(gotos).sum(),
        StructuredStatement::If {
            then, otherwise, ..
        } => gotos(then) + otherwise.as_ref().map_or(0, |otherwise| gotos(otherwise)),
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => gotos(body),
        StructuredStatement::Switch { cases, default, .. } => {
            cases
                .iter()
                .map(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        unreachable!("Switch.cases 恒为 SwitchCase 变体")
                    };
                    gotos(body)
                })
                .sum::<i32>()
                + gotos(default)
        }
        StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
            .iter()
            .map(gotos)
            .sum(),
        _ => 0,
    }
}

fn count_broken_flow(diagnostics: &[DecompilerDiagnostic]) -> i32 {
    diagnostics
        .iter()
        .filter(|item| {
            &*item.code == "STR_CFG_INDIRECT_UNRESOLVED" || &*item.code == "STR_CFG_UNREACHABLE"
        })
        .count() as i32
}

fn is_reducible(
    graph: &ControlFlowGraph,
    analysis: &ControlFlowAnalysis,
    options: &StructuringOptions,
) -> bool {
    C_ST_REDUCIBLE.time(|| {
        !options.has_exception_regions
            && !analysis.is_irreducible()
            && !graph.reachable().iter().any(|id| {
                graph.node(*id).is_some_and(|node| {
                    node.switch.is_none()
                        && matches!(
                            StructuredStatementFactory::terminator(&node.block).map(|t| &t.kind),
                            Some(SemanticStatementKind::IndirectBranch { .. })
                        )
                })
            })
    })
}

/// C# `SplitWebs`。
fn split_webs(method: SemanticMethod, options: &StructuringOptions) -> SemanticMethod {
    C_ST_SPLIT_WEBS.time(|| {
        let graph = build_graph(&method, options);
        local_web_splitting_apply(&method, &graph)
    })
}

pub(crate) static RESUGAR_PASS_TOTALS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<&'static str, (u64, u64)>>,
> = std::sync::OnceLock::new();

pub fn report_resugar_pass_totals() {
    let Some(totals) = RESUGAR_PASS_TOTALS.get() else {
        return;
    };
    let Ok(totals) = totals.lock() else {
        return;
    };
    let mut rows: Vec<(&'static str, u64, u64)> = totals
        .iter()
        .map(|(name, (nanos, calls))| (*name, *nanos, *calls))
        .collect();
    rows.sort_by_key(|(_, nanos, _)| std::cmp::Reverse(*nanos));
    for (name, nanos, calls) in rows.iter().take(80) {
        eprintln!(
            "[resugar-pass {:>40}] {:>9.1} ms {:>8} calls",
            name,
            *nanos as f64 / 1e6,
            calls
        );
    }
}

pub(crate) static C_RC_CLONE: crate::prof::Counter = crate::prof::Counter::new("rc.clone");
pub(crate) static C_RC_EQ: crate::prof::Counter = crate::prof::Counter::new("rc.eq");
pub(crate) static C_RC_EFFECTS: crate::prof::Counter = crate::prof::Counter::new("rc.effects");
pub(crate) static C_RC_LOST_DEF: crate::prof::Counter = crate::prof::Counter::new("rc.lost_def");
pub(crate) static C_RC_GOTO: crate::prof::Counter = crate::prof::Counter::new("rc.goto");
pub(crate) static C_RC_CHECK: crate::prof::Counter = crate::prof::Counter::new("rc.check");
pub(crate) static C_RC_MODEL_CMP: crate::prof::Counter = crate::prof::Counter::new("rc.model_cmp");
pub(crate) static C_RC_FLOW_MODEL: crate::prof::Counter = crate::prof::Counter::new("rc.flow_model");
pub(crate) static C_RC_FLOW_CMP: crate::prof::Counter = crate::prof::Counter::new("rc.flow_cmp");
pub(crate) static C_RC_REWRITE: crate::prof::Counter = crate::prof::Counter::new("rc.rewrite");
pub(crate) static C_ST_BUILD_GRAPH: crate::prof::Counter = crate::prof::Counter::new("st.build_graph");
pub(crate) static C_ST_SPLIT_WEBS: crate::prof::Counter = crate::prof::Counter::new("st.split_webs");
pub(crate) static C_ST_REDUCIBLE: crate::prof::Counter = crate::prof::Counter::new("st.reducible");
pub(crate) static C_ST_RESUGAR: crate::prof::Counter = crate::prof::Counter::new("st.resugar");
pub(crate) static C_ST_TRY_REDUCE: crate::prof::Counter = crate::prof::Counter::new("st.try_reduce");
pub(crate) static C_ST_ANALYZE: crate::prof::Counter = crate::prof::Counter::new("st.analyze");
pub(crate) static C_ST_TAIL_DUP: crate::prof::Counter = crate::prof::Counter::new("st.tail_dup");
pub(crate) static C_ST_FLOW_MODEL: crate::prof::Counter = crate::prof::Counter::new("st.flow_model");
fn build_graph(method: &SemanticMethod, options: &StructuringOptions) -> ControlFlowGraph {
    C_ST_BUILD_GRAPH.time(|| ControlFlowGraph::build(method, options.switch_provider.as_deref()))
}

/// NOTE(port): C# 以 `ReferenceEquals` 判「预处理有没有换方法」；Rust 值语义下以结构相等判
/// （块、入口、形参、方法键全同视作未换）。桩恒等时此判恒真，与 C# 在桩下行为一致。
fn same_method(left: &SemanticMethod, right: &SemanticMethod) -> bool {
    left.method.name == right.method.name
        && left.entry_block_id == right.entry_block_id
        && left.blocks == right.blocks
        && left.parameters == right.parameters
}

/// NOTE(port): C# `(options.SwitchProvider as JumpTableSwitchProvider)?.Registry`。
/// `JumpTableSwitchProvider` 已落盘并备有固有面 `registry_clone()`，但
/// `options.switch_provider` 存的是 trait 对象、Rust 无向下转型面；恒回 `None`，
/// 待 trait 对象加等价取回面（或装配点另行透传 registry 句柄）后只改这一处。
fn jump_table_registry(options: &StructuringOptions) -> Option<JumpTableRegistry> {
    options
        .switch_provider
        .as_deref()
        .and_then(|provider| provider.registry())
}

/// `TerminalTailDuplication.CaptureJumpTables(method, registry)` 的 restore 令牌。
/// NOTE(port): 兄弟面回 `Box<dyn FnOnce()>`，而 C# 的 restore 动作可多次调用（不显著后果的
/// 节俭版轮次里每轮预算都会再调一次 `restoreJumpTables()`）；此处以 `Option` 持令牌，
/// 首次 `restore()` 后再调即为空转。registry 取回面恒 `None` 时（见 `jump_table_registry`）
/// 兄弟面恒回无操作闭包，两条路不可分；取回面接通后须复核多调语义（或兄弟面改回 `FnMut`）。
struct JumpRestoreToken {
    token: Option<Box<dyn FnOnce()>>,
}

impl JumpRestoreToken {
    fn restore(&mut self) {
        if let Some(token) = self.token.take() {
            token();
        }
    }
}

fn capture_jump_tables(
    method: &SemanticMethod,
    registry: Option<&JumpTableRegistry>,
) -> JumpRestoreToken {
    JumpRestoreToken {
        token: Some(TerminalTailDuplication::capture_jump_tables(
            method, registry,
        )),
    }
}

/// `StructuringOptions` 无 `Clone`（含 trait 对象面）；递归 lambda 只改三面，其余按 Arc 平移。
fn clone_options_shallow(options: &StructuringOptions) -> StructuringOptions {
    StructuringOptions {
        enable_resugaring: options.enable_resugaring,
        prefer_goto_for_irreducible: options.prefer_goto_for_irreducible,
        split_irreducible_entries: options.split_irreducible_entries,
        has_exception_regions: options.has_exception_regions,
        local_bucket: options.local_bucket,
        enclosing_buckets: options.enclosing_buckets.clone(),
        cancellation_token: options.cancellation_token.clone(),
        switch_provider: options.switch_provider.clone(),
        field_lookup: options.field_lookup.clone(),
        enums: options.enums.clone(),
        constructors: options.constructors.clone(),
        dispatch_resolver: options.dispatch_resolver.clone(),
        functions: options.functions.clone(),
        callees: options.callees.clone(),
        trivial_constructors: options.trivial_constructors.clone(),
        statics: options.statics.clone(),
        method_declarations: options.method_declarations.clone(),
        operator_method_declarations: options.operator_method_declarations.clone(),
        operators: options.operators.clone(),
        return_types: options.return_types.clone(),
        accessor_policy: options.accessor_policy.clone(),
        declared_access: options.declared_access.clone(),
        empty_methods: options.empty_methods.clone(),
        usages: options.usages.clone(),
        value_type_parts: options.value_type_parts.clone(),
        resugaring_passes: options.resugaring_passes.clone(),
        residue_probe_factory: options.residue_probe_factory.clone(),
    }
}

fn payload_statements(method: &SemanticMethod) -> i32 {
    method
        .blocks
        .iter()
        .map(|block| {
            block
                .statements
                .iter()
                .filter(|statement| !StructuredStatementFactory::is_terminator(statement))
                .count() as i32
        })
        .sum()
}

/// NOTE(port): C# `StructuredComponentwiseVectorPass.Count(body).Writes`（分量写普查）。
/// 桩以「整值赋值写次数」近似 Writes（Assign 到局部计一笔）：`MultiplyWritten` 只比两份的相对大小，
/// 且该趟落地后换回真普查（shims 区）。判据口径与 C# 注释一致：汇合局部多写。
fn multiply_written(body: &StructuredStatement) -> i32 {
    let mut writes: HashMap<i32, i32> = HashMap::new();
    for statement in StructuredExpressionWalk::semantics(body).iter() {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            *writes.entry(*id).or_insert(0) += 1;
        }
    }
    writes.values().filter(|count| **count >= 2).count() as i32
}

fn jumps(statement: &StructuredStatement) -> i32 {
    match statement {
        StructuredStatement::Break { .. }
        | StructuredStatement::Continue { .. }
        | StructuredStatement::Goto { .. } => 1,
        StructuredStatement::Block { statements, .. } => statements.iter().map(jumps).sum(),
        StructuredStatement::If {
            then, otherwise, ..
        } => jumps(then) + otherwise.as_ref().map_or(0, |otherwise| jumps(otherwise)),
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => jumps(body),
        StructuredStatement::Switch { cases, default, .. } => {
            cases
                .iter()
                .map(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        unreachable!("Switch.cases 恒为 SwitchCase 变体")
                    };
                    jumps(body)
                })
                .sum::<i32>()
                + jumps(default)
        }
        StructuredStatement::Try { .. } => all_blocks(statement).iter().map(jumps).sum(),
        _ => 0,
    }
}

fn count_gotos(statement: &StructuredStatement) -> i32 {
    match statement {
        StructuredStatement::Goto { .. } => 1,
        StructuredStatement::Block { statements, .. } => statements.iter().map(count_gotos).sum(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            count_gotos(then)
                + otherwise
                    .as_ref()
                    .map_or(0, |otherwise| count_gotos(otherwise))
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => count_gotos(body),
        StructuredStatement::Switch { cases, default, .. } => {
            cases
                .iter()
                .map(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        unreachable!("Switch.cases 恒为 SwitchCase 变体")
                    };
                    count_gotos(body)
                })
                .sum::<i32>()
                + count_gotos(default)
        }
        StructuredStatement::Try { .. } => all_blocks(statement).iter().map(count_gotos).sum(),
        _ => 0,
    }
}

/// C# `Try.AllBlocks()`：try 体、各 catch 体、有效 finally 的块序集合。
fn all_blocks(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    let StructuredStatement::Try { body, .. } = statement else {
        return Vec::new();
    };
    let mut blocks = vec![(**body).clone()];
    for clause in statement.try_all_catches().iter() {
        blocks.push((*clause.body).clone());
    }
    if let Some(finally_block) = statement.try_effective_finally() {
        blocks.push(*finally_block);
    }
    blocks
}

fn semantic_statements(statement: &StructuredStatement) -> i32 {
    match statement {
        StructuredStatement::Semantic {
            statement: inner, ..
        } => {
            if StructuredStatementFactory::is_terminator(inner) {
                0
            } else if let SemanticStatementKind::Assign { target, value } = &inner.kind
                && matches!(target.kind, SemanticExpressionKind::Local { .. })
                && matches!(
                    &value.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if &**name == "Uninitialized"
                )
            {
                0
            } else {
                1
            }
        }
        StructuredStatement::Block { statements, .. } => {
            statements.iter().map(semantic_statements).sum()
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            semantic_statements(then)
                + otherwise
                    .as_ref()
                    .map_or(0, |otherwise| semantic_statements(otherwise))
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => semantic_statements(body),
        StructuredStatement::For { body, .. } => semantic_statements(body) + 2,
        StructuredStatement::Switch { cases, default, .. } => {
            cases
                .iter()
                .map(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        unreachable!("Switch.cases 恒为 SwitchCase 变体")
                    };
                    semantic_statements(body)
                })
                .sum::<i32>()
                + semantic_statements(default)
        }
        StructuredStatement::Try { .. } => {
            let StructuredStatement::Try { body, .. } = statement else {
                unreachable!("已匹配 Try")
            };
            let mut total = semantic_statements(body);
            for clause in statement.try_all_catches().iter() {
                total += semantic_statements(&clause.body);
            }
            if let Some(fin) = statement.try_effective_finally() {
                total += semantic_statements(&fin);
            }
            total
        }
        _ => 0,
    }
}

/// 每趟只改控制流形状的 resugaring（`IControlFlowRewrite`）的结果过一道闸：控制流必须和这趟之前的体相同
/// （`FlowEquivalence`：同样的语句按同样的顺序、同样的分叉极性、switch 每个取值去同样的地方），支配树产物还要
/// 保证 goto 标签没被挪出作用域。不过关就撤回这一趟，保留改写前的体。
/// 这是对下游改写“不确定时保持原样”的兜底：它们按局部形状推理，在循环 / switch / 共享标签交错时
/// 会把 break / continue 绑到另一层、删掉落点、把跳转改落进后续。闸门管的是控制流，不管数据流；
/// 含 try / foreach / using / dispatcher 的体建不了模型，那几趟照旧放行。改写语句内容或靠值域推理的趟
/// （内联、for 恢复、枚举 / 区间 switch……）不在此列。
struct PassGuard<'a> {
    fallback: StructuringFallback,
    context: StructuredResugaringContext,
    cancellation: CancellationToken,
    diagnostics: &'a mut Vec<DecompilerDiagnostic>,
    model: Option<FlowModel>,
    model_body: Option<StructuredStatement>,
    unsupported: Option<String>,
    rewrite_milliseconds: i64,
    pass_times: std::collections::HashMap<&'static str, (u64, u64)>,
    method_label: String,
}

impl Drop for PassGuard<'_> {
    fn drop(&mut self) {
        if self.pass_times.is_empty() {
            return;
        }
        if let Some(totals) = RESUGAR_PASS_TOTALS
            .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
            .lock()
            .ok()
            .as_mut()
        {
            for (name, (nanos, calls)) in self.pass_times.iter() {
                let entry = totals.entry(*name).or_insert((0, 0));
                entry.0 += *nanos;
                entry.1 += *calls;
            }
        }
    }
}

fn pass_trace() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| {
        matches!(
            std::env::var("IL2CPP_TRACE_PASSCHECK").ok().as_deref(),
            Some("1") | Some("2")
        )
    })
}

fn trace_time() -> bool {
    env_is("IL2CPP_TRACE_PASSTIME", "1")
}

/// IL2CPP_SKIP_PASS=A,B：跳过这几趟（敲掉一层看全量 diff，决定它该不该留）。
fn skipped_pass(name: &str) -> bool {
    static SKIPPED: std::sync::OnceLock<HashSet<String>> = std::sync::OnceLock::new();
    SKIPPED
        .get_or_init(|| {
            std::env::var("IL2CPP_SKIP_PASS")
                .unwrap_or_default()
                .split(',')
                .filter(|item| !item.is_empty())
                .map(|item| item.to_string())
                .collect()
        })
        .contains(name)
}

/// IL2CPP_TRACE_WATCH=文本：每趟前后数结构化转储里这段文本出现几次，变了就报是哪一趟。
fn watched_text() -> Option<&'static str> {
    static WATCHED: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    WATCHED
        .get_or_init(|| {
            std::env::var("IL2CPP_TRACE_WATCH")
                .ok()
                .filter(|text| !text.is_empty())
        })
        .as_deref()
}

/// IL2CPP_NO_DEFGATE=1：关掉数据流闸门（对照用）。
fn definition_gate_off() -> bool {
    env_is("IL2CPP_NO_DEFGATE", "1")
}

/// IL2CPP_NO_EFFECTGATE=1：关掉副作用守卫闸门（对照用）。
fn effect_gate_off() -> bool {
    env_is("IL2CPP_NO_EFFECTGATE", "1")
}

/// 纯控制流/分支/开关/合并改写趟绝不允许让任一非纯副作用签名整份消失：
/// 语法糖折叠趟（foreach/using/lock/string-switch/initializer/inlined-value/EH）会合法将低层调用改写为高级语法，不走此严格闸门。
fn enforce_strict_effects(name: &str, control_flow_rewrite: bool) -> bool {
    control_flow_rewrite
        || matches!(
            name,
            "SwitchBoundsGuardPass"
                | "StructuredEqualitySwitchPass"
                | "StructuredDecisionTreeSwitchPass"
                | "TailMergePass"
                | "BooleanConjunctAssignPass"
                | "ExpressionInliningPass"
                | "StructuredConstantLocalPropagationPass"
        )
}

impl<'a> PassGuard<'a> {
    fn new(
        fallback: StructuringFallback,
        context: StructuredResugaringContext,
        cancellation: CancellationToken,
        diagnostics: &'a mut Vec<DecompilerDiagnostic>,
    ) -> Self {
        Self {
            fallback,
            context,
            cancellation,
            diagnostics,
            model: None,
            model_body: None,
            unsupported: None,
            rewrite_milliseconds: 0,
            pass_times: std::collections::HashMap::new(),
            method_label: String::new(),
        }
    }

    fn run<F>(
        &mut self,
        name: &'static str,
        control_flow_rewrite: bool,
        before: StructuredStatement,
        rewrite: F,
    ) -> StructuredStatement
    where
        F: FnOnce(
            Box<StructuredStatement>,
            &StructuredResugaringContext,
        ) -> Box<StructuredStatement>,
    {
        if !trace_time() {
            return self.run_core(name, control_flow_rewrite, before, rewrite);
        }
        let clock = Instant::now();
        let result = self.run_core(name, control_flow_rewrite, before, rewrite);
        let elapsed = clock.elapsed().as_millis() as i64;
        let minimum = std::env::var("IL2CPP_TRACE_PASSTIME_MIN")
            .ok()
            .and_then(|value| value.parse::<i64>().ok())
            .unwrap_or(30);
        if elapsed >= minimum {
            eprintln!(
                "[pass-time {}] {}ms (rewrite {}ms)",
                name, elapsed, self.rewrite_milliseconds
            );
        }
        result
    }

    fn run_core<F>(
        &mut self,
        name: &'static str,
        control_flow_rewrite: bool,
        before: StructuredStatement,
        rewrite: F,
    ) -> StructuredStatement
    where
        F: FnOnce(
            Box<StructuredStatement>,
            &StructuredResugaringContext,
        ) -> Box<StructuredStatement>,
    {
        if skipped_pass(name) {
            return before;
        }
        khymics_core::model::activity::update("structure", name);

        let rewriting = trace_time().then(Instant::now);
        let pass_started = std::time::Instant::now();
        let after = C_RC_REWRITE.time(|| {
            let input = C_RC_CLONE.time(|| before.clone());
            *rewrite(Box::new(input), &self.context)
        });
        {
            let entry = self.pass_times.entry(name).or_insert((0, 0));
            entry.0 += pass_started.elapsed().as_nanos() as u64;
            entry.1 += 1;
        }
        self.rewrite_milliseconds = rewriting.map_or(0, |start| start.elapsed().as_millis() as i64);
        // NOTE(port): C# 以 `ReferenceEquals(before, after)` 判未改动；Rust 值语义下以结构相等判
        // （趟返回未改动的体时结构相等，收敛到同一提前返回面）。
        if C_RC_EQ.time(|| before == after) {
            return after;
        }

        PassHits::note(name, &before, &after);
        if !effect_gate_off() && enforce_strict_effects(name, control_flow_rewrite) {
            let before_counts = C_RC_EFFECTS.time(|| StructuredEffects::counts_of(&before, false));
            let after_counts = C_RC_EFFECTS.time(|| StructuredEffects::counts_of(&after, false));
            let lost_strict = StructuredEffects::lost_counts(&before_counts, &after_counts);
            if !lost_strict.is_empty() {
                if StructuredEffects::trace() {
                    eprintln!(
                        "[effects-revert {}] {} lost: {}",
                        name,
                        self.context.semantic.method.name,
                        lost_strict.join(" ")
                    );
                }

                return self.revert(
                    name,
                    &before,
                    &after,
                    &format!("Dropped reachable side effects: {}", lost_strict.join(" ")),
                    "side effects",
                );
            }
        } else if StructuredEffects::trace() {
            let lost_effects = StructuredEffects::lost(
                &StructuredEffects::of(&before, true),
                &StructuredEffects::of(&after, true),
            );
            if !lost_effects.is_empty() {
                eprintln!(
                    "[effects {}] {} lost: {}",
                    name,
                    self.context.semantic.method.name,
                    lost_effects.join(" ")
                );
            }
        }

        if let Some(watched) = watched_text() {
            let was = occurrences(&StructuredDump::render(&before), &watched);
            let now = occurrences(&StructuredDump::render(&after), &watched);
            if was != now {
                eprintln!("[watch {}] 「{}」{} → {}", name, watched, was, now);
                if env_is("IL2CPP_TRACE_WATCH_DUMP", name) {
                    eprintln!(
                        "[watch-before]\n{}\n[watch-after]\n{}",
                        StructuredDump::render(&before),
                        StructuredDump::render(&after)
                    );
                }
            }
        }

        if let Some(lost) = C_RC_LOST_DEF.time(|| self.lost_definition(&before, &after)) {
            return self.revert(
                name,
                &before,
                &after,
                &format!(
                    "Local {} lost its definition (still read, but nowhere writes it)",
                    lost
                ),
                "data flow",
            );
        }

        if self.fallback == StructuringFallback::DominatorTree && !goto_labels_are_in_scope(&after)
        {
            if env_is("IL2CPP_TRACE_DOMTREE", "1") {
                eprintln!("[domtree] reverted {}: moved goto label out of scope", name);
            }

            return before;
        }

        // 改写把 goto 的标签挪进了跳转够不着的块（C# 不许跳进嵌套块）：能外提就外提，提不回原来的越域条数就撤回。
        let mut after = after;
        if C_RC_GOTO.time(|| GotoLabelScope::has_goto(&after)) {
            let was = GotoLabelScope::count_violations(&before);
            if GotoLabelScope::count_violations(&after) > was {
                let repaired = GotoLabelScope::repair(&after);
                if GotoLabelScope::count_violations(&repaired) > was {
                    return self.revert(
                        name,
                        &before,
                        &after,
                        "goto label was moved out of scope",
                        "control flow",
                    );
                }

                after = repaired;
            }
        }

        if control_flow_rewrite {
            C_RC_CHECK.time(|| self.check(name, &before, after))
        } else {
            after
        }
    }

    /// 数据流的闸门：改写之后有局部还在被读、却一处写它的地方都没有了，而改写之前是有的。
    /// 给出那颗局部的编号；没有为 None。写的口径同补声明时用的（`LocalScopeNormalizer.WrittenLocals`）。
    fn lost_definition(
        &self,
        before: &StructuredStatement,
        after: &StructuredStatement,
    ) -> Option<i32> {
        if definition_gate_off() {
            return None;
        }

        let written_after = written_locals_shim(after);
        let mut written_before: Option<HashSet<i32>> = None;
        let mut suspects: Option<HashSet<i32>> = None;
        StructuredExpressionWalk::for_each(after, &mut |local| {
            let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                return;
            };
            if written_after.contains(id) {
                return;
            }

            if written_before.is_none() {
                written_before = Some(written_locals_shim(before));
            }
            if written_before.as_ref().expect("刚写入").contains(id) {
                suspects.get_or_insert_with(HashSet::new).insert(*id);
            }
        });

        // 一处写都没有了的局部，剩下的读是不是改写之前就读不到定义：那是前面的事，这一趟只是拆出去改了名。
        // 读不到定义的读变多了的才是这一趟弄丢的。
        let mut lost: Option<i32> = None;
        if let Some(suspects) = &suspects {
            let was = structured_undefined_reads_count(before);
            let now = structured_undefined_reads_count(after);
            let mut ordered: Vec<i32> = suspects.iter().copied().collect();
            ordered.sort_unstable();
            for id in ordered {
                if now.get(&id).copied().unwrap_or(0) > was.get(&id).copied().unwrap_or(0) {
                    lost = Some(id);
                    break;
                }
            }
        }

        lost
    }

    /// 控制流和 `before` 相同则收下 `after`，否则保留 `before`。
    fn check(
        &mut self,
        name: &'static str,
        before: &StructuredStatement,
        after: StructuredStatement,
    ) -> StructuredStatement {
        if C_RC_MODEL_CMP.time(|| self.model_body.as_ref() != Some(before)) {
            let (model, unsupported, _invalid) =
                C_RC_FLOW_MODEL.time(|| FlowModel::of_body(before, false, false));
            self.model = model;
            self.unsupported = unsupported;
            self.model_body = Some(before.clone());
        }

        if self.model.is_none() {
            // 体里有 try / foreach / using，普通模型建不了。改写前后这些结构一一对应（先序同种同数）时，
            // 按位置编号把它们建成不透明分叉再比——不然这些方法里的 goto 整理、臂内联都没人把关。
            if same_regions(before, &after) {
                let regional = FlowEquivalence::check_rewrite_flags(
                    before,
                    &after,
                    &HashSet::new(),
                    true,
                    &self.cancellation,
                );
                if regional.is_mismatch() {
                    return self.revert(
                        name,
                        before,
                        &after,
                        regional.reason.as_deref().unwrap_or_default(),
                        "control flow",
                    );
                }

                if pass_trace() && regional.verdict == FlowVerdict::Unknown {
                    eprintln!(
                        "[pass-check] allowed {}: undecidable ({})",
                        name,
                        regional.reason.as_deref().unwrap_or_default()
                    );
                }

                return after;
            }

            // 改写之前就建不了模型、结构也变了：没有基准，放行。
            if pass_trace() {
                eprintln!(
                    "[pass-check] allowed {}: could not build model before rewrite ({})",
                    name,
                    self.unsupported.as_deref().unwrap_or_default()
                );
            }

            return after;
        }

        let model = self.model.take().expect("刚判非空");
        let (next, unsupported, invalid) =
            C_RC_FLOW_MODEL.time(|| FlowModel::of_body(&after, false, false));
        if let Some(invalid) = invalid {
            self.model = Some(model);
            return self.revert(name, before, &after, &invalid, "control flow");
        }

        if next.is_none() {
            self.model = Some(model);
            if pass_trace() {
                eprintln!(
                    "[pass-check] allowed {}: could not build model after rewrite ({})",
                    name,
                    unsupported.as_deref().unwrap_or_default()
                );
            }

            return after;
        }
        let next = next.expect("刚判非空");

        let result = C_RC_FLOW_CMP.time(|| FlowEquivalence::compare(&model, &next, &self.cancellation));
        if result.is_mismatch() {
            self.model = Some(model);
            return self.revert(
                name,
                before,
                &after,
                result.reason.as_deref().unwrap_or_default(),
                "control flow",
            );
        }

        if pass_trace() && result.verdict == FlowVerdict::Unknown {
            eprintln!(
                "[pass-check] allowed {}: undecidable ({})",
                name,
                result.reason.as_deref().unwrap_or_default()
            );
        }

        self.model = Some(next);
        self.model_body = Some(after.clone());
        after
    }

    fn revert(
        &mut self,
        name: &'static str,
        before: &StructuredStatement,
        after: &StructuredStatement,
        reason: &str,
        what: &str,
    ) -> StructuredStatement {
        if pass_trace() {
            eprintln!("[pass-check] reverted {}: {}", name, reason);
            if env_is("IL2CPP_TRACE_PASSCHECK", "2") {
                eprintln!(
                    "[pass-check before]\n{}\n[pass-check after]\n{}",
                    StructuredDump::render(before),
                    StructuredDump::render(after)
                );
            }
        }

        self.diagnostics.push(DecompilerDiagnostic::new(
            "STR_PASS_REVERTED",
            DiagnosticSeverity::Info,
            format!("{} changed {}; reverted: {}", name, what, reason),
        ));
        before.clone()
    }
}

/// 两棵树里的 try / foreach / using 按先序同种同数。
fn same_regions(before: &StructuredStatement, after: &StructuredStatement) -> bool {
    let mut left: Vec<String> = Vec::new();
    let mut right: Vec<String> = Vec::new();
    regions(before, &mut left);
    regions(after, &mut right);
    !left.is_empty() && left == right
}

fn regions(statement: &StructuredStatement, output: &mut Vec<String>) {
    match statement {
        StructuredStatement::Try {
            body,
            handler,
            catches,
            is_finally,
            finally,
            ..
        } => {
            // 等价于 `try_all_catches()` / `try_effective_finally()`，但按引用遍历，不深拷贝 catch / finally 体。
            let catch_bodies: Vec<&StructuredStatement> = if !catches.is_empty() {
                catches.iter().map(|clause| clause.body.as_ref()).collect()
            } else if *is_finally {
                Vec::new()
            } else {
                vec![handler.as_ref()]
            };
            let finally_body: Option<&StructuredStatement> = if let Some(fin) = finally {
                Some(fin.as_ref())
            } else if *is_finally {
                Some(handler.as_ref())
            } else {
                None
            };
            output.push(format!(
                "try:c{}:f{}",
                catch_bodies.len(),
                if finally_body.is_some() { 1 } else { 0 }
            ));
            regions(body, output);
            for body in catch_bodies {
                regions(body, output);
            }
            if let Some(fin) = finally_body {
                regions(fin, output);
            }
        }
        StructuredStatement::ForEach { body, .. } => {
            output.push("foreach".to_string());
            regions(body, output);
        }
        StructuredStatement::Using { body, .. } => {
            output.push("using".to_string());
            regions(body, output);
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                regions(child, output);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            regions(then, output);
            if let Some(otherwise) = otherwise {
                regions(otherwise, output);
            }
        }
        StructuredStatement::While { body, .. } => regions(body, output),
        StructuredStatement::DoWhile { body, .. } => regions(body, output),
        StructuredStatement::For { body, .. } => regions(body, output),
        StructuredStatement::Switch { cases, default, .. } => {
            for item in cases.iter() {
                let StructuredStatement::SwitchCase { body, .. } = item else {
                    continue;
                };
                regions(body, output);
            }
            regions(default, output);
        }
        _ => {}
    }
}

/// 支配树产物不跑的两趟。它们按「摊平 goto」的线性布局推理，在合流标签挂在 switch /
/// 循环之后的产物上会改错语义。
fn skipped_for_dominator_tree_by_name(name: &str) -> bool {
    matches!(
        name,
        "StructuredSharedGotoTailPass" | "SwitchJoinBreakPass" | "StructuredLoopJumpPass"
    )
}

/// 树里还有 goto 或标签。
fn has_jumps(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Goto { .. } | StructuredStatement::Label { .. } => true,
        StructuredStatement::Block { statements, .. } => statements.iter().any(has_jumps),
        _ => StructuredBlocks::child_refs(statement)
            .iter()
            .any(|child| has_jumps(child)),
    }
}

/// resugaring 留下的作用域外 goto：能外提的标签外提（`GotoLabelScope.Repair`，只跨 if 臂和普通块，
/// 保持语义）。越域条数下降才收；提不动的原样留下。
fn repair_label_scope(body: &StructuredStatement) -> StructuredStatement {
    if !GotoLabelScope::has_goto(body) {
        return body.clone();
    }

    let now = GotoLabelScope::count_violations(body);
    if now == 0 {
        return body.clone();
    }

    let repaired = GotoLabelScope::repair(body);
    if env_is("IL2CPP_TRACE_STRUCTURE", "1") {
        eprintln!(
            "[structure label-scope] out-of-scope goto {}->{}",
            now,
            GotoLabelScope::count_violations(&repaired)
        );
    }

    if GotoLabelScope::count_violations(&repaired) < now {
        repaired
    } else {
        body.clone()
    }
}

fn goto_labels_are_in_scope(body: &StructuredStatement) -> bool {
    GotoLabelScope::count_violations(body) == 0
}

/// C# `Late(new XPass())` 的装配面：按趟名构造真趟对象（C# 在调用点逐个 `new`，
/// 172 处调用与 C# 声明文本一一对齐）。
fn late_pass_object(name: &str) -> Arc<dyn IStructuredResugaringPass> {
    match name {
        "ConditionMergePass" => Arc::new(ConditionMergePass),
        "ConditionalAssignPass" => Arc::new(ConditionalAssignPass),
        "ExpressionInliningPass" => Arc::new(ExpressionInliningPass::new()),
        "ForLoopResugaringPass" => Arc::new(ForLoopResugaringPass),
        "GotoCleanupPass" => Arc::new(GotoCleanupPass),
        "IfJoinResugarPass" => Arc::new(IfJoinResugarPass),
        "InductionRebasePass" => Arc::new(InductionRebasePass),
        "MathRoundResugarPass" => Arc::new(MathRoundResugarPass),
        "StructuredAliasCopyPass" => Arc::new(StructuredAliasCopyPass),
        "StructuredArrayInitializerPass" => Arc::new(StructuredArrayInitializerPass),
        "StructuredArrayLengthLocalPass" => Arc::new(StructuredArrayLengthLocalPass),
        "StructuredAsCastPass" => Arc::new(StructuredAsCastPass),
        "StructuredAwaitGuardPass" => Arc::new(StructuredAwaitGuardPass),
        "StructuredBitTestPass" => Arc::new(StructuredBitTestPass),
        "StructuredBooleanReturnPass" => Arc::new(StructuredBooleanReturnPass),
        "StructuredBooleanValuePass" => Arc::new(StructuredBooleanValuePass),
        "StructuredCaughtBindingPass" => Arc::new(StructuredCaughtBindingPass),
        "StructuredCollectionInitializerPass" => Arc::new(StructuredCollectionInitializerPass),
        "StructuredComponentwiseVectorPass" => {
            Arc::new(StructuredComponentwiseVectorPass::default())
        }
        "StructuredConstantConditionPass" => Arc::new(StructuredConstantConditionPass),
        "StructuredConstantLocalPropagationPass" => {
            Arc::new(StructuredConstantLocalPropagationPass)
        }
        "StructuredConstantOffsetFoldPass" => Arc::new(StructuredConstantOffsetFoldPass),
        "StructuredConstantSinkPass" => Arc::new(StructuredConstantSinkPass),
        "StructuredContinueGuardInvertPass" => Arc::new(StructuredContinueGuardInvertPass),
        "StructuredCopyCoalescePass" => Arc::new(StructuredCopyCoalescePass),
        "StructuredCxaRethrowPass" => Arc::new(StructuredCxaRethrowPass),
        "StructuredDeadArgumentPass" => Arc::new(StructuredDeadArgumentPass),
        "StructuredDefaultArgumentOverloadPass" => {
            Arc::new(StructuredDefaultArgumentOverloadPass::default())
        }
        "StructuredDefaultCaseSplitPass" => Arc::new(StructuredDefaultCaseSplitPass),
        "StructuredDiscardedValuePass" => Arc::new(StructuredDiscardedValuePass),
        "StructuredDisplayClassLocalPass" => Arc::new(StructuredDisplayClassLocalPass),
        "StructuredDominatedIdentityAssignPass" => Arc::new(StructuredDominatedIdentityAssignPass),
        "StructuredDuplicatedCallPass" => Arc::new(StructuredDuplicatedCallPass),
        "StructuredElseIfChainPass" => Arc::new(StructuredElseIfChainPass),
        "StructuredEmptyIfPass" => Arc::new(StructuredEmptyIfPass),
        "StructuredEntryTestedDoWhilePass" => Arc::new(StructuredEntryTestedDoWhilePass),
        "StructuredEnumBoxPass" => Arc::new(StructuredEnumBoxPass),
        "StructuredEnumLocalTypingPass" => Arc::new(StructuredEnumLocalTypingPass),
        "StructuredEnumRangeCheckPass" => Arc::new(StructuredEnumRangeCheckPass),
        "StructuredEnumSwitchPass" => Arc::new(StructuredEnumSwitchPass),
        "StructuredEnumeratorLoopPass" => Arc::new(StructuredEnumeratorLoopPass),
        "StructuredEqualitySwitchPass" => Arc::new(StructuredEqualitySwitchPass),
        "StructuredEulerAnglesPass" => Arc::new(StructuredEulerAnglesPass::default()),
        "StructuredFieldOwnerPass" => Arc::new(StructuredFieldOwnerPass),
        "StructuredFlagLoopPass" => Arc::new(StructuredFlagLoopPass),
        "StructuredForEachPass" => Arc::new(StructuredForEachPass),
        "StructuredForIteratorTypingPass" => Arc::new(StructuredForIteratorTypingPass),
        "StructuredFullySharedLocalPass" => Arc::new(StructuredFullySharedLocalPass),
        "StructuredGotoEliminationPass" => Arc::new(StructuredGotoEliminationPass),
        "StructuredGuardConstantPass" => Arc::new(StructuredGuardConstantPass),
        "StructuredGuardedDoWhilePass" => Arc::new(StructuredGuardedDoWhilePass),
        "StructuredHeadReadLoopPass" => Arc::new(StructuredHeadReadLoopPass),
        "StructuredHoistedBoundPass" => Arc::new(StructuredHoistedBoundPass),
        "StructuredHoistedExitStatementPass" => Arc::new(StructuredHoistedExitStatementPass),
        "StructuredIfElseSelectPass" => Arc::new(StructuredIfElseSelectPass),
        "StructuredImplicitNullCheckPass" => Arc::new(StructuredImplicitNullCheckPass),
        "StructuredImpliedComparisonPass" => Arc::new(StructuredImpliedComparisonPass),
        "StructuredIndexLocalTypingPass" => Arc::new(StructuredIndexLocalTypingPass),
        "StructuredIndexOffsetPass" => Arc::new(StructuredIndexOffsetPass),
        "StructuredInductionCopyMergePass" => Arc::new(StructuredInductionCopyMergePass),
        "StructuredInlineListAddPass" => Arc::new(StructuredInlineListAddPass),
        "StructuredInlinedValueMethodPass" => Arc::new(StructuredInlinedValueMethodPass),
        "StructuredIntegerBitsPass" => Arc::new(StructuredIntegerBitsPass),
        "StructuredIntegerJoinTypingPass" => Arc::new(StructuredIntegerJoinTypingPass),
        "StructuredJoinTempPass" => Arc::new(StructuredJoinTempPass),
        "StructuredLandingPadCatchPass" => Arc::new(StructuredLandingPadCatchPass::default()),
        "StructuredLerpPass" => Arc::new(StructuredLerpPass),
        "StructuredLinearCombinationPass" => Arc::new(StructuredLinearCombinationPass),
        "StructuredListResiduePass" => Arc::new(StructuredListResiduePass),
        "StructuredLockPass" => Arc::new(StructuredLockPass),
        "StructuredLoopCounterPass" => Arc::new(StructuredLoopCounterPass),
        "StructuredLoopJumpPass" => Arc::new(StructuredLoopJumpPass),
        "StructuredLostStackSlotPass" => Arc::new(StructuredLostStackSlotPass),
        "StructuredMathfPeriodicPass" => Arc::new(StructuredMathfPeriodicPass),
        "StructuredNextValueWhilePass" => Arc::new(StructuredNextValueWhilePass),
        "StructuredNullablePackedComparePass" => Arc::new(StructuredNullablePackedComparePass),
        "StructuredNullableWritePass" => Arc::new(StructuredNullableWritePass),
        "StructuredOperatorComponentPass" => Arc::new(StructuredOperatorComponentPass),
        "StructuredOverwrittenStorePass" => Arc::new(StructuredOverwrittenStorePass),
        "StructuredPackedValueArgumentPass" => Arc::new(StructuredPackedValueArgumentPass),
        "StructuredPairedInductionPass" => Arc::new(StructuredPairedInductionPass),
        "StructuredPivotSwitchMergePass" => Arc::new(StructuredPivotSwitchMergePass),
        "StructuredPrivateStructFieldPass" => Arc::new(StructuredPrivateStructFieldPass::default()),
        "StructuredProjectedValueCopyPass" => Arc::new(StructuredProjectedValueCopyPass),
        "StructuredRangeTestPass" => Arc::new(StructuredRangeTestPass),
        "StructuredReceiverCastPass" => Arc::new(StructuredReceiverCastPass::default()),
        "StructuredRecoveredBoxPass" => Arc::new(StructuredRecoveredBoxPass),
        "StructuredReduceNestingPass" => Arc::new(StructuredReduceNestingPass),
        "StructuredRedundantCasePass" => Arc::new(StructuredRedundantCasePass),
        "StructuredRedundantForGuardPass" => Arc::new(StructuredRedundantForGuardPass),
        "StructuredReloadedReadPass" => Arc::new(StructuredReloadedReadPass::default()),
        "StructuredRemainderPass" => Arc::new(StructuredRemainderPass),
        "StructuredRepeatedGuardPass" => Arc::new(StructuredRepeatedGuardPass),
        "StructuredReturnForwardPass" => Arc::new(StructuredReturnForwardPass),
        "StructuredScaledCounterPass" => Arc::new(StructuredScaledCounterPass),
        "StructuredSelectMemberPass" => Arc::new(StructuredSelectMemberPass),
        "StructuredSelfWritePass" => Arc::new(StructuredSelfWritePass),
        "StructuredSequentialTypeSplitPass" => {
            Arc::new(StructuredSequentialTypeSplitPass::default())
        }
        "StructuredSingleStatementReceiverPass" => Arc::new(StructuredSingleStatementReceiverPass),
        "StructuredSpanFromArrayPass" => Arc::new(StructuredSpanFromArrayPass),
        "StructuredStaleArgumentPass" => Arc::new(StructuredStaleArgumentPass),
        "StructuredStraightConstantBranchPass" => Arc::new(StructuredStraightConstantBranchPass),
        "StructuredStringSwitchPass" => Arc::new(StructuredStringSwitchPass),
        "StructuredTailContinuePass" => Arc::new(StructuredTailContinuePass),
        "StructuredTrivialConstructionPass" => {
            Arc::new(StructuredTrivialConstructionPass::default())
        }
        "StructuredUnboundEnumArgumentPass" => Arc::new(StructuredUnboundEnumArgumentPass),
        "StructuredUnreachableTailPass" => Arc::new(StructuredUnreachableTailPass),
        "StructuredUnusedAssignPass" => Arc::new(StructuredUnusedAssignPass),
        "StructuredUsingPass" => Arc::new(StructuredUsingPass),
        "StructuredValueCtorReplayPass" => Arc::new(StructuredValueCtorReplayPass),
        "StructuredValuePropertyWritePass" => Arc::new(StructuredValuePropertyWritePass::default()),
        "StructuredVectorConversionPass" => Arc::new(StructuredVectorConversionPass),
        "StructuredWholeValueCopyPass" => Arc::new(StructuredWholeValueCopyPass::default()),
        "StructuredWidenedCounterPass" => Arc::new(StructuredWidenedCounterPass),
        "StructuredWidthCompareFoldingPass" => Arc::new(StructuredWidthCompareFoldingPass),
        "StructuredWidthMaskPass" => Arc::new(StructuredWidthMaskPass),
        "StructuredWordProjectionPass" => Arc::new(StructuredWordProjectionPass),
        "StructuredWorkTailMergePass" => Arc::new(StructuredWorkTailMergePass),
        "StructuredZeroTripGuardPass" => Arc::new(StructuredZeroTripGuardPass),
        "StructuredZeroedFieldStorePass" => Arc::new(StructuredZeroedFieldStorePass::default()),
        "SwitchBoundsGuardPass" => Arc::new(SwitchBoundsGuardPass),
        "SwitchGuardHoistPass" => Arc::new(SwitchGuardHoistPass),
        "TailMergePass" => Arc::new(TailMergePass),
        "TryFinallyPass" => Arc::new(TryFinallyPass::default()),
        _ => unreachable!("late pass name has no assembly entry: {name}"),
    }
}

/// 一趟 Late pass（C# `Late(pass)` 局部函数的等价面）：真趟与默认清单趟同走 PassGuard；
/// `name` 与 `control_flow_rewrite`（C# `pass is IControlFlowRewrite`）逐趟对齐 C# 声明文本，
/// 趟体由 `late_pass_object` 按名装配。
fn late_pass(
    guard: &mut PassGuard<'_>,
    name: &'static str,
    control_flow_rewrite: bool,
    body: StructuredStatement,
    trace_structure: bool,
) -> StructuredStatement {
    // C# `Late` 首行 `ThrowIfCancellationRequested()`：每趟 Late 之前查一次。
    throw_if_cancelled(&guard.cancellation);
    let pass = late_pass_object(name);
    let result = guard.run(name, control_flow_rewrite, body, |body, context| {
        pass.rewrite(body, context)
    });
    if trace_structure {
        eprintln!(
            "[structure {}] {}\n{}",
            name,
            guard.method_label,
            StructuredDump::render(&result)
        );
    }
    result
}

/// C# `Resugar` 局部函数：归约 / 支配树 / 摊平三路产物共用同一套 resugaring 管线。
/// 趟名与 `IControlFlowRewrite` 标记随 `ResugaringPassEntry` 一起装配
/// （C# `pass.GetType().Name` / `pass is IControlFlowRewrite` 面），
/// `IL2CPP_SKIP_PASS` 与支配树跳过名单对主循环趟同样生效。
fn resugar(
    body: StructuredStatement,
    fallback: StructuringFallback,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
    method: &SemanticMethod,
    graph: &ControlFlowGraph,
    original_irreducible: bool,
    options: &StructuringOptions,
) -> StructuredStatement {
    C_ST_RESUGAR.time(|| {
        resugar_inner(
            body,
            fallback,
            diagnostics,
            method,
            graph,
            original_irreducible,
            options,
        )
    })
}

fn resugar_inner(
    mut body: StructuredStatement,
    fallback: StructuringFallback,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
    method: &SemanticMethod,
    graph: &ControlFlowGraph,
    original_irreducible: bool,
    options: &StructuringOptions,
) -> StructuredStatement {
    khymics_core::model::activity::update("structure", "resugar");
    if env_is("IL2CPP_TRACE_STRUCTURE", "1") {
        eprintln!(
            "[structure reduced] {:?}\n{}",
            fallback,
            StructuredDump::render(&body)
        );
    }

    if options.enable_resugaring {
        let context = StructuredResugaringContext {
            semantic: method.clone(),
            graph: graph.clone(),
            field_lookup: options.field_lookup.clone(),
            enums: options.enums.clone(),
            constructors: options.constructors.clone(),
            dispatch_resolver: options.dispatch_resolver.clone(),
            original_irreducible,
            functions: options.functions.clone(),
            callees: options.callees.clone(),
            trivial_constructors: options.trivial_constructors.clone(),
            statics: options.statics.clone(),
            method_declarations: options.method_declarations.clone(),
            operator_method_declarations: options.operator_method_declarations.clone(),
            operators: options.operators.clone(),
            return_types: options.return_types.clone(),
            accessor_policy: options.accessor_policy.clone(),
            declared_access: options.declared_access.clone(),
            empty_methods: options.empty_methods.clone(),
            usages: options.usages.clone(),
            value_type_parts: options.value_type_parts.clone(),
            cancellation_token: options.cancellation_token.clone(),
        };
        // IL2CPP_TRACE_STRUCTURE=1：每趟 resugaring 之后把树打到 stderr，
        // 用来定位是哪一趟把语句（比如循环 latch 的递增）弄丢了。
        let trace_structure = env_is("IL2CPP_TRACE_STRUCTURE", "1");
        if trace_structure {
            let lines: Vec<String> = diagnostics
                .iter()
                .filter(|item| item.code.starts_with("STR_"))
                .map(|item| format!("{}: {}", item.code, item.message))
                .collect();
            eprintln!(
                "[structure diagnostics]\n{}\n[structure raw]\n{}",
                lines.join("\n"),
                StructuredDump::render(&body)
            );
        }

        let mut guard = PassGuard::new(
            fallback,
            context,
            options.cancellation_token.clone(),
            diagnostics,
        );
        if trace_structure {
            guard.method_label = format!(
                "{}::{}[0x{:08X}]",
                method.method.declaring_type.name,
                method.method.name,
                method.method.token.unwrap_or(0)
            );
        }
        for entry in options.resugaring_passes.iter() {
            throw_if_cancelled(&options.cancellation_token);
            if fallback == StructuringFallback::DominatorTree
                && skipped_for_dominator_tree_by_name(entry.name)
            {
                continue;
            }

            let pass = entry.pass.clone();
            body = guard.run(
                entry.name,
                entry.control_flow_rewrite,
                body,
                |input, context| pass.rewrite(input, context),
            );
            if trace_structure {
                eprintln!(
                    "[structure {}] {}\n{}",
                    entry.name,
                    guard.method_label,
                    StructuredDump::render(&body)
                );
            }
        }

        // 支配树产物：哪一趟把 goto 标签挪出作用域就撤回哪一趟（见 KeepLabelsInScope）。
        throw_if_cancelled(&options.cancellation_token);
        body = local_scope_normalizer_normalize(&body, fallback, options.local_bucket);
        if trace_structure {
            eprintln!("[structure Normalize]\n{}", StructuredDump::render(&body));
        }
        body = late_pass(
            &mut guard,
            "StructuredImplicitNullCheckPass",
            false,
            body,
            trace_structure,
        );
        // 补了声明占位（v = Default()）之后，紧跟着往 v 的字段里写零不改值，随后再收一轮紧邻覆写与平凡构造。
        body = late_pass(
            &mut guard,
            "StructuredZeroedFieldStorePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredOverwrittenStorePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredTrivialConstructionPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredLostStackSlotPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredLandingPadCatchPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredStraightConstantBranchPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(&mut guard, "TryFinallyPass", false, body, trace_structure);
        body = late_pass(
            &mut guard,
            "StructuredDuplicatedCallPass",
            false,
            body,
            trace_structure,
        );
        throw_if_cancelled(&options.cancellation_token);
        body = late_pass(
            &mut guard,
            "StructuredEnumSwitchPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "SwitchGuardHoistPass",
            true,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredForIteratorTypingPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredIndexLocalTypingPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "ExpressionInliningPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredValueCtorReplayPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredConstantLocalPropagationPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredConstantConditionPass",
            false,
            body,
            trace_structure,
        );
        // 逐字段把同一颗源值类型写进数组元素先收成整颗赋值，随后的数组初始化器折叠才能把整组收成 `new T[] { r1, r2, r3 }`。
        body = late_pass(
            &mut guard,
            "StructuredWholeValueCopyPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredArrayInitializerPass",
            false,
            body,
            trace_structure,
        );
        // 构造之后逐项 Add 收成集合初始化器；与数组初始化器同一处，之后的内联把只用一次的集合局部代进使用点。
        body = late_pass(
            &mut guard,
            "StructuredCollectionInitializerPass",
            false,
            body,
            trace_structure,
        );
        // 数组 / 集合初始化器收完之后，「存回字段、紧接着读」的局部才真正挨着：再认一次。
        body = late_pass(
            &mut guard,
            "StructuredReloadedReadPass",
            false,
            body,
            trace_structure,
        );
        // 这时体里还有 goto / 标签的话，上面这一趟整组都不认；它们不一定等到下面的消除才没，之后照样要再认一次。
        let jumps_before_elimination = has_jumps(&body);
        body = late_pass(
            &mut guard,
            "ExpressionInliningPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredSequentialTypeSplitPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredDiscardedValuePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredDeadArgumentPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredEnumBoxPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredUnboundEnumArgumentPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredWidthMaskPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredProjectedValueCopyPass",
            false,
            body,
            trace_structure,
        );
        // 前面的折叠才露出来的逐字段拷贝：收成整颗赋值，下面的死写与内联把临时拷贝收掉。
        body = late_pass(
            &mut guard,
            "StructuredWholeValueCopyPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredStaleArgumentPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredUnusedAssignPass",
            false,
            body,
            trace_structure,
        );
        throw_if_cancelled(&options.cancellation_token);
        body = late_pass(
            &mut guard,
            "ExpressionInliningPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredRecoveredBoxPass",
            false,
            body,
            trace_structure,
        );
        // 内联之后才两边都是字段读的逐字段拷贝。
        body = late_pass(
            &mut guard,
            "StructuredWholeValueCopyPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredDefaultArgumentOverloadPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredComponentwiseVectorPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredEulerAnglesPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredCopyCoalescePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredWidthMaskPass",
            false,
            body,
            trace_structure,
        );
        // 作用域提升之后各臂同一份尾巴才共用一个局部。
        body = late_pass(&mut guard, "TailMergePass", false, body, trace_structure);
        body = late_pass(&mut guard, "IfJoinResugarPass", true, body, trace_structure);
        body = late_pass(
            &mut guard,
            "StructuredRepeatedGuardPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "ConditionMergePass",
            true,
            body,
            trace_structure,
        );
        // 符号分裂常常先是两条 if，合并成 if/else 之后才长得像 Math.Round。
        body = late_pass(
            &mut guard,
            "MathRoundResugarPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredContinueGuardInvertPass",
            true,
            body,
            trace_structure,
        );
        // LLVM 改写过的计数器先写回一个，下面的 do-while / for 识别才认得。
        body = late_pass(
            &mut guard,
            "StructuredHoistedExitStatementPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredHeadReadLoopPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredLoopCounterPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredGuardedDoWhilePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredEntryTestedDoWhilePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredInductionCopyMergePass",
            false,
            body,
            trace_structure,
        );
        // 字符串 switch 的哈希分发树要整棵看。
        body = late_pass(
            &mut guard,
            "StructuredStringSwitchPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredEqualitySwitchPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredPivotSwitchMergePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredDominatedIdentityAssignPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredNullablePackedComparePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredIntegerJoinTypingPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredIndexOffsetPass",
            false,
            body,
            trace_structure,
        );
        // 体尾的 `if (c) continue; else break;` 先收成 `if (!c) break;`，下面才认得出 do-while。
        body = late_pass(
            &mut guard,
            "StructuredTailContinuePass",
            true,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredEmptyIfPass",
            true,
            body,
            trace_structure,
        );
        // 步进沉到体尾之后，计数循环才收得成 for。
        body = late_pass(
            &mut guard,
            "StructuredNextValueWhilePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "ForLoopResugaringPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredArrayLengthLocalPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredConstantOffsetFoldPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredZeroTripGuardPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredHoistedBoundPass",
            false,
            body,
            trace_structure,
        );
        // 条件、下标都带着数组头偏移的计数器定回源码的 0 基。
        body = late_pass(
            &mut guard,
            "InductionRebasePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredLoopCounterPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredEntryTestedDoWhilePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredForIteratorTypingPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredEnumRangeCheckPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredEmptyIfPass",
            true,
            body,
            trace_structure,
        );
        // 经尾巴合并、条件折叠、switch 归约与空 if 清理后才露出来的 try/finally，在 foreach / using 之前再认一趟。
        body = late_pass(&mut guard, "TryFinallyPass", false, body, trace_structure);
        body = late_pass(
            &mut guard,
            "StructuredEnumeratorLoopPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredForEachPass",
            false,
            body,
            trace_structure,
        );
        // res = expr; try { } finally { res.Dispose(); } → using。
        body = late_pass(
            &mut guard,
            "StructuredUsingPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredSpanFromArrayPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredUnusedAssignPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredCxaRethrowPass",
            false,
            body,
            trace_structure,
        );

        // Late cleanup：goto 清理单趟收尾（C# 原注释：只删可证落穿 / 别名边，不回喂循环识别）。
        body = late_pass(&mut guard, "GotoCleanupPass", true, body, trace_structure);
        // 支配树路径上的等价 goto 写回 break / continue，再清一次没人跳的标签。
        body = late_pass(
            &mut guard,
            "StructuredLoopJumpPass",
            true,
            body,
            trace_structure,
        );
        body = late_pass(&mut guard, "GotoCleanupPass", true, body, trace_structure);
        // 一臂已离开的 if 不再嵌套另一臂：离开的那臂做守卫，另一臂接到后面。
        body = late_pass(
            &mut guard,
            "StructuredReduceNestingPass",
            true,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredGuardConstantPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredIfElseSelectPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredLinearCombinationPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredRemainderPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredVectorConversionPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredLerpPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "ExpressionInliningPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredPairedInductionPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredScaledCounterPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredWidenedCounterPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredConstantOffsetFoldPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "ForLoopResugaringPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "InductionRebasePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredForIteratorTypingPass",
            false,
            body,
            trace_structure,
        );
        // 商单独占一个局部的取余这才拼成一条式子。
        body = late_pass(
            &mut guard,
            "StructuredRemainderPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredSelectMemberPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredMathfPeriodicPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredComponentwiseVectorPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredIfElseSelectPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredAsCastPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredComponentwiseVectorPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredUnusedAssignPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredLerpPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredReturnForwardPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredBooleanValuePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredEnumLocalTypingPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredDisplayClassLocalPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredAliasCopyPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredFieldOwnerPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredWordProjectionPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredInlinedValueMethodPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredValuePropertyWritePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredSingleStatementReceiverPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredWorkTailMergePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredInlineListAddPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredListResiduePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredUnusedAssignPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredRedundantForGuardPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredTailContinuePass",
            true,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredJoinTempPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredElseIfChainPass",
            true,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "SwitchBoundsGuardPass",
            false,
            body,
            trace_structure,
        );
        // 有几趟会把标签挪进 if 臂而 goto 留在外面（CS0159）：只跨 if 臂和普通块把标签提回外层。
        let repaired = repair_label_scope(&body);
        body = guard.check("RepairLabelScope", &body, repaired);
        // 按形状收不掉的 goto 一律换成结构化控制流（外移 + 同层消除，必要时一个控制标志），自带控制流核对。
        let with_gotos = body.clone();
        body = late_pass(
            &mut guard,
            "StructuredGotoEliminationPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredFlagLoopPass",
            false,
            body,
            trace_structure,
        );
        if with_gotos != body || (jumps_before_elimination && !has_jumps(&body)) {
            // 标签和 goto 没了，夹在中间的形状才露出来：前面认过一次的那几趟再认一次。
            body = late_pass(
                &mut guard,
                "StructuredTailContinuePass",
                true,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "StructuredReloadedReadPass",
                false,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "StructuredEmptyIfPass",
                true,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "ForLoopResugaringPass",
                false,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "StructuredZeroTripGuardPass",
                false,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "StructuredHoistedBoundPass",
                false,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "StructuredForIteratorTypingPass",
                false,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "StructuredEnumeratorLoopPass",
                false,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "StructuredForEachPass",
                false,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "StructuredUsingPass",
                false,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "StructuredUnusedAssignPass",
                false,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "StructuredTailContinuePass",
                true,
                body,
                trace_structure,
            );
            body = late_pass(
                &mut guard,
                "StructuredElseIfChainPass",
                true,
                body,
                trace_structure,
            );
        }

        // 各臂折出了自己的 return / 尾巴抄进各臂之后，后面那份执行不到的尾巴删掉（到下一个标签为止）。
        body = late_pass(
            &mut guard,
            "StructuredUnreachableTailPass",
            true,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredLockPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "ConditionalAssignPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "ConditionMergePass",
            true,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredBitTestPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredRangeTestPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredImpliedComparisonPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredConstantConditionPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredBooleanReturnPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredDefaultCaseSplitPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredRedundantCasePass",
            true,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredConstantSinkPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredWholeValueCopyPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredSelfWritePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredUnusedAssignPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredEulerAnglesPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredAwaitGuardPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredNullableWritePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredSelfWritePass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredOperatorComponentPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredIntegerBitsPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredWidthCompareFoldingPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredFieldOwnerPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredWordProjectionPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredUnusedAssignPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredInlinedValueMethodPass",
            false,
            body,
            trace_structure,
        );
        // 入口处 x = p、之后 p 不再出现：x 写回形参名。
        body = parameter_local_fusion_apply(&body);
        body = late_pass(
            &mut guard,
            "StructuredReceiverCastPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredPackedValueArgumentPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredFullySharedLocalPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredCaughtBindingPass",
            false,
            body,
            trace_structure,
        );
        body = late_pass(
            &mut guard,
            "StructuredPrivateStructFieldPass",
            false,
            body,
            trace_structure,
        );
        // 局部函数声明从入口挪到调用点的公共块末尾。
        body = local_function_placement_apply(&body);
        // 上面几十趟会把局部的首次赋值挪进更深的块；按最终的树补声明，必须是最后一个结构步骤。
        body = local_scope_normalizer_normalize_final(&body, options.local_bucket);
        // 声明都放好了：按引用返回的调用绑的局部换成 ref 局部的写法。
        body = ref_local_binding_apply(
            &body,
            &method.return_type,
            options.field_lookup.as_deref(),
            &method.method.declaring_type,
        );
    } else {
        body = local_scope_normalizer_normalize(&body, fallback, options.local_bucket);
        let fallback_context = StructuredResugaringContext {
            semantic: method.clone(),
            graph: graph.clone(),
            field_lookup: options.field_lookup.clone(),
            enums: options.enums.clone(),
            constructors: options.constructors.clone(),
            dispatch_resolver: options.dispatch_resolver.clone(),
            original_irreducible,
            functions: options.functions.clone(),
            callees: None,
            trivial_constructors: options.trivial_constructors.clone(),
            statics: options.statics.clone(),
            method_declarations: options.method_declarations.clone(),
            operator_method_declarations: options.operator_method_declarations.clone(),
            operators: options.operators.clone(),
            return_types: options.return_types.clone(),
            accessor_policy: options.accessor_policy.clone(),
            declared_access: options.declared_access.clone(),
            empty_methods: options.empty_methods.clone(),
            usages: options.usages.clone(),
            value_type_parts: options.value_type_parts.clone(),
            cancellation_token: options.cancellation_token.clone(),
        };
        // 三趟直调 Rewrite（C# `EnableResugaring=false` 支路同序）：真趟经 shims 区转发面运行。
        body = structured_empty_if_rewrite(&body, &fallback_context);
        body = structured_for_each_rewrite(&body, &fallback_context);
        body = structured_using_rewrite(&body, &fallback_context);
        body = local_function_placement_apply(&body);
        body = local_scope_normalizer_normalize_final(&body, options.local_bucket);
        body = ref_local_binding_apply(
            &body,
            &method.return_type,
            options.field_lookup.as_deref(),
            &method.method.declaring_type,
        );
    }
    body
}

struct ReductionAttempt {
    body: StructuredStatement,
    report: ControlFlowCoverageReport,
    cut_edges: i32,
}

struct TailsOnly {
    method: SemanticMethod,
    graph: ControlFlowGraph,
    analysis: ControlFlowAnalysis,
    search: ReductionSearch,
    attempt: Option<ReductionAttempt>,
}

/// 一次归约搜索（原图归约 + 切边组合 + 贪心切边）共用的状态：CFG 的转移模型（每个候选结构化体都拿它核对）
/// 和确定性的工作量预算。
struct ReductionSearch {
    remaining: i64,
    cancellation: CancellationToken,
    flow: Option<FlowModel>,
    exit_copy_budget: Option<i32>,
    rejected: i32,
    relabel_earlier_cuts: bool,
}

impl ReductionSearch {
    fn new(
        flow: Option<FlowModel>,
        exit_copy_budget: Option<i32>,
        cancellation: CancellationToken,
    ) -> Self {
        Self {
            remaining: CUT_SEARCH_BUDGET,
            cancellation,
            flow,
            exit_copy_budget,
            rejected: 0,
            relabel_earlier_cuts: false,
        }
    }

    fn exhausted(&self) -> bool {
        self.remaining <= 0
    }

    fn charge(&mut self, graph: &ControlFlowGraph) {
        // C# `Cancellation.ThrowIfCancellationRequested()`：取消即抛（`throw_if_cancelled` 同口径传播）。
        throw_if_cancelled(&self.cancellation);
        let blocks = (graph.reachable().len() as i64).max(1);
        self.remaining -= blocks * blocks;
    }

    /// 一次尝试实际花的工作量（`RegionStructurer.Effort`）超出按块数估的那部分也记上。
    fn charge_effort(&mut self, graph: &ControlFlowGraph, effort: i64) {
        let blocks = (graph.reachable().len() as i64).max(1);
        self.remaining -= (effort / EFFORT_PER_BUDGET_UNIT - blocks * blocks).max(0);
    }
}

/// 节俭版的那份图：只拆抛异常尾巴和可见载荷不超过 `FrugalExitCopyBudget` 句的返回尾巴，归约时出口也只抄小块。
/// 它的区域归约零切边的情形前面按语句数已经比过，这里只在要切边或收不成时返回。可约才有意义。
fn tails_only_alternative(
    method: &SemanticMethod,
    options: &StructuringOptions,
) -> Option<TailsOnly> {
    let frugal = split_webs(
        TerminalTailDuplication::apply(
            method.clone(),
            None,
            false,
            Some(FRUGAL_EXIT_COPY_BUDGET),
            None,
        ),
        options,
    );
    let graph = build_graph(&frugal, options);
    let analysis = C_ST_ANALYZE.time(|| ControlFlowAnalysis::analyze(&graph));
    if analysis.is_irreducible() || !is_reducible(&graph, &analysis, options) {
        return None;
    }

    let mut search = ReductionSearch::new(
        C_ST_FLOW_MODEL.time(|| FlowModel::of_graph(&graph)).0,
        Some(FRUGAL_EXIT_COPY_BUDGET),
        options.cancellation_token.clone(),
    );
    let attempt = try_reduce(&graph, &analysis, &mut search, i32::MAX).0;
    if attempt.as_ref().is_some_and(|found| found.cut_edges == 0) {
        None
    } else {
        Some(TailsOnly {
            method: frugal,
            graph,
            analysis,
            search,
            attempt,
        })
    }
}

fn same_graph_topology(left: &ControlFlowGraph, right: &ControlFlowGraph) -> bool {
    if left.entry_block() != right.entry_block()
        || left.reachable().len() != right.reachable().len()
        || left.nodes().len() != right.nodes().len()
    {
        return false;
    }

    for (id, left_node) in left.nodes().iter() {
        let Some(right_node) = right.node(*id) else {
            return false;
        };
        if left_node.successors().len() != right_node.successors().len()
            || left_node.block.statements.len() != right_node.block.statements.len()
        {
            return false;
        }

        for (left_edge, right_edge) in left_node
            .successors()
            .iter()
            .zip(right_node.successors().iter())
        {
            if left_edge.target != right_edge.target || left_edge.kind != right_edge.kind {
                return false;
            }
        }
    }

    true
}

/// 先按原图归约；卡住就借 Ghidra 的做法——挑一条汇合边改成显式 goto，再从头归约。
/// 一条 goto 换回整个方法的结构，比整份摊平成 goto/dispatcher 好得多。
fn try_reduce(
    graph: &ControlFlowGraph,
    analysis: &ControlFlowAnalysis,
    search: &mut ReductionSearch,
    max_cuts: i32,
) -> (Option<ReductionAttempt>, Option<String>) {
    C_ST_TRY_REDUCE.time(|| try_reduce_inner(graph, analysis, search, max_cuts))
}

fn try_reduce_inner(
    graph: &ControlFlowGraph,
    analysis: &ControlFlowAnalysis,
    search: &mut ReductionSearch,
    max_cuts: i32,
) -> (Option<ReductionAttempt>, Option<String>) {
    let (attempt, failure) = reduce(graph, analysis, search);
    if attempt.is_some() || max_cuts <= 0 {
        return (attempt, failure);
    }

    let mut first_round: Vec<(ControlFlowGraph, ControlFlowAnalysis, Option<String>)> = Vec::new();
    for candidate in goto_candidates(graph, analysis, failure.as_deref()) {
        if search.exhausted() {
            break;
        }

        let Some(cut) = try_cut(graph, candidate, search) else {
            continue;
        };

        let (reduced, cut_failure) = reduce(&cut.0, &cut.1, search);
        if reduced.is_some() {
            return (reduced, failure);
        }

        if first_round.len() < MAXIMUM_SECOND_ROUND_CUTS {
            first_round.push((cut.0, cut.1, cut_failure));
        }
    }

    if max_cuts <= 1 {
        return (None, failure);
    }

    // 先按切边累积（第二刀之后前面几刀都不在图里）走第二轮和贪心；走不通、预算还有，再按「只摘最新一刀、前面几刀留作标签」重走一遍。
    let failed = failure.clone();
    if let Some(accumulated) =
        second_round_and_greedy(&first_round, failed.as_deref(), max_cuts, search)
    {
        return (Some(accumulated), failure);
    }

    if search.exhausted() {
        return (None, failure);
    }

    search.relabel_earlier_cuts = true;
    let relabeled = second_round_and_greedy(&first_round, failed.as_deref(), max_cuts, search);
    search.relabel_earlier_cuts = false;
    (relabeled, failure)
}

/// 一条汇合边不够时再切一条。候选仍按原图失败原因里点名的块排序，避免被函数出口那十几条共享 return 边占满名额。
fn second_round_and_greedy(
    first_round: &[(ControlFlowGraph, ControlFlowAnalysis, Option<String>)],
    failed: Option<&str>,
    max_cuts: i32,
    search: &mut ReductionSearch,
) -> Option<ReductionAttempt> {
    for prior in first_round.iter() {
        for candidate in goto_candidates(&prior.0, &prior.1, failed)
            .into_iter()
            .take(MAXIMUM_SECOND_ROUND_CUTS)
        {
            if search.exhausted() {
                return None;
            }

            let Some(cut) = try_cut(&prior.0, candidate, search) else {
                continue;
            };

            let (reduced, _) = reduce(&cut.0, &cut.1, search);
            if reduced.is_some() {
                return reduced;
            }
        }
    }

    if max_cuts <= 2 {
        None
    } else {
        try_greedy_cuts(first_round, search)
    }
}

/// 多层尾部合并：一条条切下去，深挖而不是组合。组合搜索最多切两条，
/// 大方法里多处源码共享同一段尾巴时，每层都要一条显式 goto，两条不够。
fn try_greedy_cuts(
    starts: &[(ControlFlowGraph, ControlFlowAnalysis, Option<String>)],
    search: &mut ReductionSearch,
) -> Option<ReductionAttempt> {
    for start in starts.iter() {
        if search.exhausted() {
            return None;
        }

        if let Some(reduced) = greedy_from(&start.0, &start.1, start.2.clone(), search) {
            return Some(reduced);
        }
    }

    None
}

fn greedy_from(
    graph_in: &ControlFlowGraph,
    analysis_in: &ControlFlowAnalysis,
    failure_in: Option<String>,
    search: &mut ReductionSearch,
) -> Option<ReductionAttempt> {
    let trace = env_is("IL2CPP_TRACE_CUTS", "1");
    let mut seen: HashSet<String> = HashSet::new();
    if let Some(failure) = &failure_in {
        seen.insert(failure.clone());
    }

    let mut graph = graph_in.clone();
    let mut analysis = analysis_in.clone();
    let mut failure = failure_in;
    for round in 0..MAXIMUM_GREEDY_CUTS {
        let Some(current_failure) = failure.clone() else {
            break;
        };
        if trace {
            let cuts: Vec<String> = graph
                .cut_edges()
                .iter()
                .map(|edge| format!("B{}->B{}", edge.source, edge.target))
                .collect();
            eprintln!(
                "[greedy {}] cuts=[{}] failure={}",
                round,
                cuts.join(","),
                current_failure
            );
        }

        if search.exhausted() {
            return None;
        }

        // 被切的边仍留在 Edges 里（可达性不变），会被候选枚举再次选中。
        // 沿累积图贪心时必须排除它们，否则原地切同一条边。
        let already: HashSet<(i32, i32)> = graph
            .cut_edges()
            .iter()
            .map(|edge| (edge.source, edge.target))
            .collect();
        let mut advanced: Option<(ControlFlowGraph, ControlFlowAnalysis)> = None;
        let mut advanced_failure = current_failure.clone();
        for candidate in goto_candidates(&graph, &analysis, Some(&current_failure)) {
            if search.exhausted() {
                return None;
            }

            if already.contains(&candidate) {
                continue;
            }
            let Some(cut) = try_cut(&graph, candidate, search) else {
                continue;
            };

            let (reduced, cut_failure) = reduce(&cut.0, &cut.1, search);
            if let Some(reduced) = reduced {
                if trace {
                    eprintln!(
                        "[greedy {}] cut B{}->B{} => success",
                        round, candidate.0, candidate.1
                    );
                }

                return Some(reduced);
            }

            // 「推进」要求新失败是没见过的状态：文本相同或曾经出现过都算绕圈。
            if advanced.is_none()
                && let Some(next_failure) = &cut_failure
                && seen.insert(next_failure.clone())
            {
                if trace {
                    eprintln!(
                        "[greedy {}] cut B{}->B{} => advanced {}",
                        round, candidate.0, candidate.1, next_failure
                    );
                }

                advanced = Some(cut);
                advanced_failure = next_failure.clone();
            } else if trace {
                eprintln!(
                    "[greedy {}] cut B{}->B{} => no progress",
                    round, candidate.0, candidate.1
                );
            }
        }

        let Some(next) = advanced else {
            return None;
        };

        graph = next.0;
        analysis = next.1;
        failure = Some(advanced_failure);
    }

    None
}

fn try_cut(
    graph: &ControlFlowGraph,
    candidate: (i32, i32),
    search: &ReductionSearch,
) -> Option<(ControlFlowGraph, ControlFlowAnalysis)> {
    let mut edges_to_cut: IndexSet<(i32, i32)> = IndexSet::new();
    edges_to_cut.insert(candidate);
    let cut = graph.cut(&edges_to_cut, !search.relabel_earlier_cuts);
    // NOTE(port): C# 以 `ReferenceEquals(cut, graph)` 判无变化；Rust `cut` 无变化时克隆原图
    // （cut_edges 不变），以切边条数未增长判无变化。
    if cut.cut_edges().len() <= graph.cut_edges().len() {
        return None;
    }

    let cut_analysis = C_ST_ANALYZE.time(|| ControlFlowAnalysis::analyze(&cut));
    if cut_analysis.is_irreducible() {
        None
    } else {
        Some((cut, cut_analysis))
    }
}

/// 一次归约尝试：成功给结果；失败时 failure 给出原因，供切边候选排序与贪心判「推进」。
fn reduce(
    graph: &ControlFlowGraph,
    analysis: &ControlFlowAnalysis,
    search: &mut ReductionSearch,
) -> (Option<ReductionAttempt>, Option<String>) {
    search.charge(graph);
    khymics_core::model::activity::update("structure", "region-reduce");
    let mut structurer = RegionStructurer::new(
        graph.clone(),
        analysis.clone(),
        EdgeCoverageTracker::new(),
        search.exit_copy_budget,
        search.cancellation.clone(),
        None,
    );
    let built = structurer.try_build();
    search.charge_effort(graph, structurer.effort());
    let mut failure = structurer.failure_reason();
    let Some(mut body) = built else {
        return (None, failure);
    };

    body = GotoLabelCompletion::apply(&body, graph);

    // 归约整体成功、局部（switch 臂、循环体）却退成了 goto 时，失败原因不会进诊断。
    if env_is("IL2CPP_TRACE_STRUCTURE", "1")
        && let Some(notes) = structurer.failure_reason()
    {
        eprintln!("[structure region-notes] {}", notes);
    }

    let report = structurer.coverage.verify_reachable(graph);
    if !report.is_complete() {
        // clang 给几乎每个调用插 invoke 落地点。那些异常边不是源码 catch；
        // 普通 CFG 已经归约、且没有「认得出入口却没收成 try」时，不整份退回。
        if structurer.has_unresolved_guard()
            || report
                .missing_edges
                .iter()
                .any(|edge| edge.kind != StructuredEdgeKind::Exception)
            || !report.extra_edges.is_empty()
        {
            failure = Some(describe_coverage_reject(&structurer, &report));
            return (None, failure);
        }
    }

    if !goto_labels_are_in_scope(&body) {
        if env_is("IL2CPP_TRACE_STRUCTURE", "1") {
            eprintln!(
                "[structure label-scope-reject]\n{}",
                StructuredDump::render(&body)
            );
        }

        failure = Some("Reduction result contains an out-of-scope goto.".to_string());
        return (None, failure);
    }

    // 静默死循环闸（语义正确性优先）：`while (true)` / `for (;;)` 体里没有任何离开循环的手段，
    // 而它后面还有语句——这种形状说明结构化把循环的出口判定吞掉了。
    if env_is("IL2CPP_TRACE_STRUCTURE", "1") {
        eprintln!(
            "[structure endless-check] silent={}",
            has_silent_endless_loop(&body)
        );
    }

    if has_silent_endless_loop(&body) {
        // 原因的口径同以前的 Reason：它不看死循环闸，接着做路径核对。
        failure = match &search.flow {
            Some(flow)
                if FlowEquivalence::check_body(flow, &body, &search.cancellation).is_mismatch() =>
            {
                let check = FlowEquivalence::check_body(flow, &body, &search.cancellation);
                Some(format!(
                    "Reduction result path check failed: {}",
                    check.reason.as_deref().unwrap_or_default()
                ))
            }
            _ => structurer.failure_reason(),
        };
        return (None, failure);
    }

    // 路径核对：把结构化体降成转移图和 CFG 同步走一遍（FlowEquivalence），对不上就当这次归约失败。
    if let Some(flow) = &search.flow {
        khymics_core::model::activity::update("structure", "flow-check");
        let check = FlowEquivalence::check_body(flow, &body, &search.cancellation);
        if check.is_mismatch() {
            if env_is("IL2CPP_TRACE_STRUCTURE", "1")
                || matches!(
                    std::env::var("IL2CPP_TRACE_PATHCHECK").ok().as_deref(),
                    Some("1") | Some("2")
                )
            {
                eprintln!(
                    "[structure path-check] {}",
                    check.reason.as_deref().unwrap_or_default()
                );
                if env_is("IL2CPP_TRACE_PATHCHECK", "2") {
                    eprintln!("{}", StructuredDump::render(&body));
                }
            }

            search.rejected += 1;
            failure = Some(format!(
                "Reduction result path check failed: {}",
                check.reason.as_deref().unwrap_or_default()
            ));
            return (None, failure);
        }
    }

    failure = None;
    (
        Some(ReductionAttempt {
            body,
            report,
            cut_edges: graph.cut_edges().len() as i32,
        }),
        failure,
    )
}

fn describe_not_reducible(
    graph: &ControlFlowGraph,
    analysis: &ControlFlowAnalysis,
    options: &StructuringOptions,
) -> String {
    if options.has_exception_regions {
        return "HasExceptionRegions; skipping reduction.".to_string();
    }

    if analysis.is_irreducible() {
        return "CFG is irreducible.".to_string();
    }

    let dangling: Vec<String> = graph
        .nodes()
        .values()
        .filter(|node| {
            node.switch.is_none()
                && matches!(
                    StructuredStatementFactory::terminator(&node.block).map(|t| &t.kind),
                    Some(SemanticStatementKind::IndirectBranch { .. })
                )
        })
        .map(|node| format!("B{}", node.block.id))
        .collect();
    if !dangling.is_empty() {
        return format!("Indirect branch without attached switch: {}", dangling.join(", "));
    }

    "CFG does not satisfy reduction preconditions.".to_string()
}

fn describe_coverage_reject(
    structurer: &RegionStructurer,
    report: &ControlFlowCoverageReport,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(reason) = structurer.failure_reason() {
        parts.push(reason);
    }

    if structurer.has_unresolved_guard() {
        parts.push("unresolved try reductions remain".to_string());
    }

    let missing: Vec<String> = report
        .missing_edges
        .iter()
        .filter(|edge| edge.kind != StructuredEdgeKind::Exception)
        .take(12)
        .map(|edge| format!("B{}→B{}({:?})", edge.source, edge.target, edge.kind))
        .collect();
    if !missing.is_empty() {
        parts.push(format!("uncovered normal edges {}", missing.join(", ")));
    }

    if !report.extra_edges.is_empty() {
        let extra: Vec<String> = report
            .extra_edges
            .iter()
            .take(8)
            .map(|edge| format!("B{}→B{}({:?})", edge.source, edge.target, edge.kind))
            .collect();
        parts.push(format!("extra edges {}", extra.join(", ")));
    }

    if parts.is_empty() {
        "Reduction coverage check failed.".to_string()
    } else {
        parts.join("；")
    }
}

/// 可以改成 goto 的候选边：进入汇合点、且不是回边（切回边会毁掉循环）。
/// 优先切靠后的汇合点、来自靠前的前驱，让 goto 尽量落在“提前退出”那一侧。
fn goto_candidates(
    graph: &ControlFlowGraph,
    analysis: &ControlFlowAnalysis,
    hint: Option<&str>,
) -> Vec<(i32, i32)> {
    let order = reverse_post_order(graph);
    let hinted = hinted_blocks(hint);
    let mut edges: Vec<StructuredControlFlowEdge> = graph
        .edges()
        .iter()
        .filter(|edge| {
            graph.reachable().contains(&edge.source)
                && graph.reachable().contains(&edge.target)
                && order.contains_key(&edge.source)
                && order.contains_key(&edge.target)
                && graph
                    .nodes()
                    .get(&edge.target)
                    .is_some_and(|node| node.predecessors().len() > 1)
                && !is_back_edge(edge, analysis)
        })
        .cloned()
        .collect();
    // C# OrderBy/ThenByDescending/ThenBy 为稳定排序。
    edges.sort_by(|left, right| {
        let left_hinted = if hinted.contains(&left.target) { 0 } else { 1 };
        let right_hinted = if hinted.contains(&right.target) { 0 } else { 1 };
        left_hinted
            .cmp(&right_hinted)
            .then(order[&right.target].cmp(&order[&left.target]))
            .then(order[&left.source].cmp(&order[&right.source]))
    });
    let mut seen: HashSet<(i32, i32)> = HashSet::new();
    let mut candidates: Vec<(i32, i32)> = Vec::new();
    for edge in edges.into_iter() {
        let candidate = (edge.source, edge.target);
        if seen.insert(candidate) {
            candidates.push(candidate);
        }
        if candidates.len() >= MAXIMUM_GOTO_CUTS {
            break;
        }
    }
    candidates
}

fn is_back_edge(edge: &StructuredControlFlowEdge, analysis: &ControlFlowAnalysis) -> bool {
    analysis
        .dominators()
        .get(&edge.source)
        .is_some_and(|dominators| dominators.contains(&edge.target))
}

/// C# `HintedBlockPattern = new Regex(@"B(\d+)")`：失败原因里点名的块号。
/// NOTE(port): 手写等价扫描（不引入正则依赖），语义与 `B(\d+)` 全局匹配一致。
fn hinted_blocks(hint: Option<&str>) -> HashSet<i32> {
    let mut found: HashSet<i32> = HashSet::new();
    let Some(hint) = hint else {
        return found;
    };
    let bytes = hint.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'B' && index + 1 < bytes.len() && bytes[index + 1].is_ascii_digit() {
            let start = index + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if let Ok(id) = hint[start..end].parse::<i32>() {
                found.insert(id);
            }
            index = end;
        } else {
            index += 1;
        }
    }
    found
}

fn reverse_post_order(graph: &ControlFlowGraph) -> IndexMap<i32, i32> {
    let mut order: IndexMap<i32, i32> = IndexMap::new();
    let mut visited: HashSet<i32> = HashSet::new();
    let mut post_order: Vec<i32> = Vec::new();
    let mut stack: Vec<(i32, usize)> = Vec::new();
    stack.push((graph.entry_block(), 0));
    visited.insert(graph.entry_block());
    while let Some((block, index)) = stack.pop() {
        let successors: Vec<i32> = graph
            .nodes()
            .get(&block)
            .map(|node| node.successors().iter().map(|edge| edge.target).collect())
            .unwrap_or_default();
        if index < successors.len() {
            let next = successors[index];
            stack.push((block, index + 1));
            if graph.node(next).is_some() && visited.insert(next) {
                stack.push((next, 0));
            }
            continue;
        }

        post_order.push(block);
    }

    for (index, block) in post_order.iter().enumerate() {
        order.insert(*block, (post_order.len() - 1 - index) as i32);
    }

    order
}

/// 找"体里没有出口、后面却还有语句"的 `while (true)` / `for (;;)`。
fn has_silent_endless_loop(statement: &StructuredStatement) -> bool {
    has_silent_endless_loop_followed(statement, false)
}

fn has_silent_endless_loop_followed(statement: &StructuredStatement, followed: bool) -> bool {
    match statement {
        StructuredStatement::Block { statements, .. } => {
            has_silent_endless_loop_in_list(statements, followed)
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            has_silent_endless_loop_followed(then, followed)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| has_silent_endless_loop_followed(otherwise, followed))
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. } => {
            has_silent_endless_loop_followed(body, false)
        }
        StructuredStatement::Using { body, .. } => has_silent_endless_loop_followed(body, followed),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| {
                let StructuredStatement::SwitchCase { body, .. } = item else {
                    return false;
                };
                has_silent_endless_loop_followed(body, followed)
            }) || has_silent_endless_loop_followed(default, followed)
        }
        StructuredStatement::Try { .. } => all_blocks(statement)
            .iter()
            .any(|block| has_silent_endless_loop_followed(block, followed)),
        _ => false,
    }
}

/// 语句表里找"体里没有出口、但后面还有代码"的 `while (true)` / `for (;;)`。
fn has_silent_endless_loop_in_list(statements: &[StructuredStatement], followed: bool) -> bool {
    for (index, statement) in statements.iter().enumerate() {
        let is_last = index + 1 == statements.len();
        let endless = (matches!(statement, StructuredStatement::While { .. })
            && is_endless_while(statement)
            && matches!(statement, StructuredStatement::While { body, .. } if !StructuredStatementFactory::has_loop_exit(body)))
            || (matches!(statement, StructuredStatement::For { .. })
                && is_endless_for(statement)
                && matches!(statement, StructuredStatement::For { body, .. } if !StructuredStatementFactory::has_loop_exit(body)));
        if endless && (followed || !is_last) {
            return true;
        }

        if has_silent_endless_loop_followed(statement, followed || !is_last) {
            return true;
        }
    }

    false
}

fn is_endless_for(statement: &StructuredStatement) -> bool {
    // NOTE(port): C# 的 `Condition is null` 面在 Rust 的 For 臂为恒有表达式，无空条件形状。
    matches!(statement, StructuredStatement::For { condition, .. } if matches!(condition.kind, SemanticExpressionKind::Constant { .. }))
}

fn is_endless_while(statement: &StructuredStatement) -> bool {
    matches!(statement, StructuredStatement::While { condition, .. }
        if matches!(&condition.kind, SemanticExpressionKind::Constant { .. })
            && matches!(&condition.ty, TypeConstraint::Integer { width: 1, .. }))
}

/// 条件是常量真的 while / do-while 有几个（不进 lambda）。
fn count_unbounded_loops(statement: &StructuredStatement) -> i32 {
    match statement {
        StructuredStatement::Block { statements, .. } => {
            statements.iter().map(count_unbounded_loops).sum()
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            count_unbounded_loops(then)
                + otherwise
                    .as_ref()
                    .map_or(0, |otherwise| count_unbounded_loops(otherwise))
        }
        StructuredStatement::While {
            condition, body, ..
        } => (if is_true(condition) { 1 } else { 0 }) + count_unbounded_loops(body),
        StructuredStatement::DoWhile {
            condition, body, ..
        } => (if is_true(condition) { 1 } else { 0 }) + count_unbounded_loops(body),
        StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => count_unbounded_loops(body),
        StructuredStatement::Switch { cases, default, .. } => {
            cases
                .iter()
                .map(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        unreachable!("Switch.cases 恒为 SwitchCase 变体")
                    };
                    count_unbounded_loops(body)
                })
                .sum::<i32>()
                + count_unbounded_loops(default)
        }
        StructuredStatement::Try { .. } => all_blocks(statement)
            .iter()
            .map(count_unbounded_loops)
            .sum(),
        _ => 0,
    }
}

fn is_true(condition: &SemanticExpression) -> bool {
    matches!(
        &condition.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(true),
            ..
        }
    ) || SemanticConstants::try_int64(condition).is_some_and(|value| value != 0)
}

fn build_fallback(
    method: &SemanticMethod,
    graph: &ControlFlowGraph,
    analysis: &ControlFlowAnalysis,
    options: &StructuringOptions,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
    flow: Option<&FlowModel>,
) -> (
    StructuredStatement,
    StructuringFallback,
    ControlFlowCoverageReport,
) {
    // 可约图先按支配树结构化：循环、内联分支照常写，只有真正的合流点留 goto。
    // 不适用（不可约、带异常边、未解析间接分支）时照旧摊平成每块一个标签。
    khymics_core::model::activity::update("structure", "domtree-fallback");
    if !options.has_exception_regions {
        let mut tree_coverage = EdgeCoverageTracker::new();
        let (mut tree, mut skipped) =
            DominatorTreeStructurer::try_build(method, graph, analysis, &mut tree_coverage);
        if let (Some(tree_body), Some(flow_model)) = (&tree, flow) {
            let tree_check =
                FlowEquivalence::check_body(flow_model, tree_body, &options.cancellation_token);
            if tree_check.is_mismatch() {
                skipped = Arc::from(format!(
                    "Dominator-tree output is not equivalent to CFG control flow: {}",
                    tree_check.reason.as_deref().unwrap_or_default()
                ));
                tree = None;
            }
        }

        if let Some(tree_body) = tree {
            diagnostics.push(DecompilerDiagnostic::new(
                "STR_DOMTREE_STRUCTURED",
                DiagnosticSeverity::Info,
                "Structured via dominator tree: loops and single-entry branches nest normally; joins are entered via goto.",
            ));
            return (
                tree_body,
                StructuringFallback::DominatorTree,
                tree_coverage.verify_reachable(graph),
            );
        }

        diagnostics.push(DecompilerDiagnostic::new(
            "STR_DOMTREE_SKIPPED",
            DiagnosticSeverity::Info,
            (*skipped).to_string(),
        ));
        if env_is("IL2CPP_TRACE_DOMTREE", "1") {
            eprintln!("[domtree] skip {}: {}", method.method.name, skipped);
        }
    }

    let mut builder = FallbackStructurer::new(method, graph.clone(), EdgeCoverageTracker::new());
    let result = builder.build();
    if let Some(flow_model) = flow {
        let goto_check =
            FlowEquivalence::check_body(flow_model, &result.body, &options.cancellation_token);
        if goto_check.is_mismatch() {
            // 最后一道退路与 CFG 不等价：模型或摊平器有 bug，没有更保守的结构可退，只能报出来。
            diagnostics.push(DecompilerDiagnostic::new(
                "STR_FLOW_MISMATCH",
                DiagnosticSeverity::Error,
                format!(
                    "Explicit control-flow output is not equivalent to CFG control flow: {}",
                    goto_check.reason.as_deref().unwrap_or_default()
                ),
            ));
        }
    }

    // NOTE(port): C# 构造时按引用传入的 tracker 在 Rust 值语义下随 builder 走；
    // `FallbackStructurer.coverage` 现为模块私有字段，此处按已落盘 RegionStructurer 的
    // `pub(crate) coverage` 字段惯例取回——兄弟侧把该字段改 `pub(crate)`（或加取回面）即通。
    let report = builder.coverage.verify(graph);
    (result.body, result.kind, report)
}

// ============================================================================
// NOTE(port) shims —— exact-signature 本地转发面：每桩注 C# 原签名，函数体为一行兄弟模块真调用，
// 调用点不动。全部趟型落地后仅剩 `CSharpResidueProbeShim`（真探针已落盘但依赖成环，见其注）为桩。
// ============================================================================

/// C# `EndCatchUnwindPruning.Apply(SemanticMethod) -> SemanticMethod`。
fn end_catch_unwind_pruning_apply(method: &SemanticMethod) -> SemanticMethod {
    super::end_catch_unwind_pruning::EndCatchUnwindPruning::apply(method)
}

/// C# `AllocatedNullTestFolding.Apply(SemanticMethod) -> SemanticMethod`。
fn allocated_null_test_folding_apply(method: &SemanticMethod) -> SemanticMethod {
    super::allocated_null_test_folding::AllocatedNullTestFolding::apply(method)
}

/// C# `DeadBlockPruning.Apply(SemanticMethod, ControlFlowGraph, out ImmutableArray<DecompilerDiagnostic>)`。
fn dead_block_pruning_apply(
    method: &SemanticMethod,
    _graph: &ControlFlowGraph,
) -> (SemanticMethod, Vec<DecompilerDiagnostic>) {
    super::dead_block_pruning::DeadBlockPruning::apply(method, _graph)
}

/// C# `LocalCopyCoalescing.Apply(SemanticMethod, ControlFlowGraph) -> SemanticMethod`。
fn local_copy_coalescing_apply(
    method: &SemanticMethod,
    _graph: &ControlFlowGraph,
) -> SemanticMethod {
    super::local_copy_coalescing::LocalCopyCoalescing::apply(method, _graph)
}

/// C# `DuplicatedTestRejoining.Apply(SemanticMethod) -> SemanticMethod`。
fn duplicated_test_rejoining_apply(method: &SemanticMethod) -> SemanticMethod {
    super::duplicated_test_rejoining::DuplicatedTestRejoining::apply(method)
}

/// C# `ThreadedEdgeRejoining.Apply(SemanticMethod) -> SemanticMethod`。
fn threaded_edge_rejoining_apply(method: &SemanticMethod) -> SemanticMethod {
    super::threaded_edge_rejoining::ThreadedEdgeRejoining::apply(method)
}

/// C# `CompoundConditionCollapsing.Apply(SemanticMethod, ISwitchStructureProvider?) -> SemanticMethod`。
fn compound_condition_collapsing_apply(
    method: &SemanticMethod,
    _switches: Option<&dyn super::structuring_options::ISwitchStructureProvider>,
) -> SemanticMethod {
    super::compound_condition_collapsing::CompoundConditionCollapsing::apply(method, _switches)
}

/// C# `LandingCopyHoisting.Apply(SemanticMethod, ControlFlowGraph) -> SemanticMethod`。
fn landing_copy_hoisting_apply(
    method: &SemanticMethod,
    _graph: &ControlFlowGraph,
) -> SemanticMethod {
    super::landing_copy_hoisting::LandingCopyHoisting::apply(method, _graph)
}

/// C# `RedundantConstantAssignFolding.Apply(SemanticMethod) -> SemanticMethod`。
fn redundant_constant_assign_folding_apply(method: &SemanticMethod) -> SemanticMethod {
    super::redundant_constant_assign_folding::RedundantConstantAssignFolding::apply(method.clone())
}

/// C# `NestedLoopHeaderMerging.Apply(SemanticMethod, ControlFlowGraph) -> SemanticMethod`。
fn nested_loop_header_merging_apply(
    method: &SemanticMethod,
    _graph: &ControlFlowGraph,
) -> SemanticMethod {
    super::nested_loop_header_merging::NestedLoopHeaderMerging::apply(method, _graph)
}

/// C# `TerminalBlockMerging.Apply(SemanticMethod, ControlFlowGraph) -> SemanticMethod`。
fn terminal_block_merging_apply(
    method: &SemanticMethod,
    _graph: &ControlFlowGraph,
) -> SemanticMethod {
    super::terminal_block_merging::TerminalBlockMerging::apply(method, _graph)
}

/// C# `ForwardingBlockElimination.Apply(SemanticMethod, ControlFlowGraph) -> SemanticMethod`。
fn forwarding_block_elimination_apply(
    method: &SemanticMethod,
    _graph: &ControlFlowGraph,
) -> SemanticMethod {
    super::forwarding_block_elimination::ForwardingBlockElimination::apply(method, _graph)
}

/// C# `IrreducibleEntrySplitting.Apply(SemanticMethod, JumpTableRegistry?) -> SemanticMethod?`。
fn irreducible_entry_splitting_apply(
    _method: &SemanticMethod,
    _registry: Option<&JumpTableRegistry>,
) -> Option<SemanticMethod> {
    super::irreducible_entry_splitting::IrreducibleEntrySplitting::apply(_method, _registry)
}

/// C# `LocalWebSplitting.Apply(SemanticMethod, ControlFlowGraph, bool dropDeadPureDefinitions = false)`。
fn local_web_splitting_apply(method: &SemanticMethod, _graph: &ControlFlowGraph) -> SemanticMethod {
    super::local_web_splitting::LocalWebSplitting::apply(method, _graph, false)
}

/// C# `LocalScopeNormalizer.Normalize(Block, StructuringFallback, int localBucket = 0)`。
fn local_scope_normalizer_normalize(
    body: &StructuredStatement,
    _fallback: StructuringFallback,
    _local_bucket: i32,
) -> StructuredStatement {
    super::local_scope_normalizer::LocalScopeNormalizer::normalize(body, _fallback, _local_bucket)
}

/// C# `LocalScopeNormalizer.NormalizeFinal(Block, int localBucket = 0, bool sink = true)`。
fn local_scope_normalizer_normalize_final(
    body: &StructuredStatement,
    _local_bucket: i32,
) -> StructuredStatement {
    super::local_scope_normalizer::LocalScopeNormalizer::normalize_final(body, _local_bucket, true)
}

/// C# `LocalScopeNormalizer.WrittenLocals(Block) -> HashSet<int>`。
fn written_locals_shim(body: &StructuredStatement) -> HashSet<i32> {
    super::local_scope_normalizer::LocalScopeNormalizer::written_locals(body)
}

/// C# `StructuredUndefinedReads.Count(Block) -> Dictionary<int, int>`。
fn structured_undefined_reads_count(_body: &StructuredStatement) -> IndexMap<i32, i32> {
    super::structured_undefined_reads::StructuredUndefinedReads::count(_body)
}

/// C# `ParameterLocalFusion.Apply(Block) -> Block`。
fn parameter_local_fusion_apply(body: &StructuredStatement) -> StructuredStatement {
    super::parameter_local_fusion::ParameterLocalFusion::apply(body)
}

/// C# `LocalFunctionPlacement.Apply(Block) -> Block`。
fn local_function_placement_apply(body: &StructuredStatement) -> StructuredStatement {
    super::local_function_placement::LocalFunctionPlacement::apply(body)
}

/// C# `RefLocalBinding.Apply(Block, TypeConstraint returnType, IInstanceFieldLookup? lookup, TypeKey context)`。
fn ref_local_binding_apply(
    body: &StructuredStatement,
    _return_type: &TypeConstraint,
    _lookup: Option<&dyn crate::semantics::semantic_resolvers::IInstanceFieldLookup>,
    _context: &khymics_core::model::TypeKey,
) -> StructuredStatement {
    super::ref_local_binding::RefLocalBinding::apply(body, _return_type, _lookup, _context)
}

/// C# `StructuredCachedLambdaPass.Fold(Block) -> Block`（static）。
fn structured_cached_lambda_fold(body: &StructuredStatement) -> StructuredStatement {
    super::structured_cached_lambda_pass::StructuredCachedLambdaPass::fold(body)
}

/// C# `CapturedLocalCells.Encode(SemanticMethod, IReadOnlySet<int>, out IReadOnlyDictionary<string, Local>)`。
/// 直接转发到已落盘的 `structuring/captured_local_cells.rs`；编解码均覆盖嵌套 lambda
/// 的直线体、块图与结构化体。
fn captured_local_cells_encode(
    graph: &SemanticMethod,
    _enclosing_buckets: &IndexSet<i32>,
) -> (SemanticMethod, IndexMap<String, SemanticExpression>) {
    super::captured_local_cells::CapturedLocalCells::encode(graph, _enclosing_buckets)
}

/// C# `new StructuredEmptyIfPass().Rewrite(body, context)`（`EnableResugaring=false` 支路直调面）。
fn structured_empty_if_rewrite(
    body: &StructuredStatement,
    _context: &StructuredResugaringContext,
) -> StructuredStatement {
    *super::structured_empty_if_pass::StructuredEmptyIfPass
        .rewrite(Box::new(body.clone()), _context)
}

/// C# `new StructuredForEachPass().Rewrite(body, context)`。
fn structured_for_each_rewrite(
    body: &StructuredStatement,
    _context: &StructuredResugaringContext,
) -> StructuredStatement {
    *super::structured_for_each_pass::StructuredForEachPass
        .rewrite(Box::new(body.clone()), _context)
}

/// C# `new StructuredUsingPass().Rewrite(body, context)`。
fn structured_using_rewrite(
    body: &StructuredStatement,
    _context: &StructuredResugaringContext,
) -> StructuredStatement {
    *super::structured_using_pass::StructuredUsingPass.rewrite(Box::new(body.clone()), _context)
}

/// NOTE(port): 真探针经依赖倒置装上——`StructuringOptions.residue_probe_factory`
/// 由管线层适配器（`pipeline/residue_probe.rs` 的 `EmitResidueProbeFactory`，
/// 包 `khymics_emit::csharp_residue_probe::CSharpResidueProbe`：试发计数，仅
/// `Il2CppIntrinsics.Invoke`/`InvokeVoid` 残留 + `StoreIntrinsic` 语句，
/// `yield.return`/`yield.break` 与赋给局部的 `Uninitialized` 语句形不计）提供，
/// 调用点无工厂时回退到本桩（旧口径：每个 `RuntimeIntrinsic` 节点都计）。
/// 装工厂后计数按 C# 数值下降（E7 预期行为修正）。
struct CSharpResidueProbeShim;

impl ResidueProbe for CSharpResidueProbeShim {
    fn count(&self, statement: &StructuredStatement) -> i32 {
        StructuredExpressionWalk::all(statement)
            .iter()
            .filter(|node| matches!(node.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }))
            .count() as i32
    }
}


fn split_branching_catch_landing_pads(method: SemanticMethod) -> SemanticMethod {
    let landing_pads: HashSet<i32> = method
        .blocks
        .iter()
        .filter(|block| !block.exception_successors.is_empty())
        .flat_map(|block| block.exception_successors.iter().copied())
        .collect();
    if landing_pads.is_empty() {
        return method;
    }

    let blocks: HashMap<i32, SemanticBlock> = method
        .blocks
        .iter()
        .map(|block| (block.id, block.clone()))
        .collect();
    let next_block_id = blocks.keys().copied().max().unwrap_or(0) + 1;
    let mut next_block_id = next_block_id;
    let mut updated: HashMap<i32, SemanticBlock> = HashMap::new();
    let mut added: Vec<SemanticBlock> = Vec::new();
    for block in method.blocks.iter() {
        if !landing_pads.contains(&block.id)
            || block.statements.len() < 2
            || block.statements.last().is_none_or(|statement| {
                !matches!(
                    &statement.kind,
                    SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } if CxxLandingPadFolding::managed_catch_arm(
                        *true_block,
                        *false_block,
                        condition,
                        &blocks,
                    )
                    .is_none()
                        && !is_exception_type_or_selector_condition(condition)
                )
            })
        {
            continue;
        }
        let mut prefix_len = 0usize;
        while prefix_len < block.statements.len() - 1
            && is_non_throwing_catch_prologue_statement(&block.statements[prefix_len])
        {
            prefix_len += 1;
        }
        if prefix_len == 0 {
            continue;
        }

        let body_block_id = next_block_id;
        next_block_id += 1;
        let mut prefix_statements: Vec<SemanticStatement> =
            block.statements[..prefix_len].to_vec();
        prefix_statements.push(SemanticStatement {
            kind: SemanticStatementKind::Branch {
                target_block: body_block_id,
            },
            evidence: block.statements[prefix_len - 1].evidence.clone(),
        });
        let tail_statements: Vec<SemanticStatement> = block.statements[prefix_len..].to_vec();

        updated.insert(
            block.id,
            SemanticBlock::with_exception_successors(block.id, prefix_statements, Vec::<i32>::new()),
        );
        added.push(SemanticBlock::with_exception_successors(
            body_block_id,
            tail_statements,
            block.exception_successors.clone(),
        ));
    }

    if added.is_empty() {
        return method;
    }

    let mut rebuilt: Vec<SemanticBlock> = method
        .blocks
        .iter()
        .map(|block| updated.get(&block.id).cloned().unwrap_or_else(|| block.clone()))
        .collect();
    rebuilt.extend(added);
    let mut result = SemanticMethod::new(
        method.method.clone(),
        method.is_static,
        method.return_type.clone(),
        method.parameters.clone(),
    );
    result.entry_block_id = method.entry_block_id;
    for block in rebuilt {
        result.add_block(block);
    }
    result.copy_metadata_from(&method, true);
    result
}

fn is_exception_type_or_selector_condition(condition: &Arc<SemanticExpression>) -> bool {
    SemanticExpressionWalk::all(Some(condition))
        .iter()
        .any(|node| match &node.kind {
            SemanticExpressionKind::Unary { operator, .. } => {
                matches!(operator.as_ref(), "as" | "is")
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                matches!(
                    node.runtime_operation(),
                    Some(
                        RuntimeOperation::IsInst
                            | RuntimeOperation::IsInstRuntime
                            | RuntimeOperation::IsAssignableFrom
                    )
                ) || name.contains("selector")
                    || name.contains("caught.")
            }
            _ => false,
        })
}

fn is_non_throwing_catch_prologue_statement(statement: &SemanticStatement) -> bool {
    match &statement.kind {
        SemanticStatementKind::Expression { value } => {
            StructuredCxxPersonality::is_personality_residue(statement)
                || StructuredCxxPersonality::is_end_catch(value)
        }
        SemanticStatementKind::Assign { target, value } => {
            if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                return false;
            }
            matches!(
                value.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Parameter { .. }
            ) || matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(
                        name.as_ref(),
                        crate::structuring::structured_cxx_personality::CAUGHT_EXCEPTION_NAME
                            | crate::structuring::structured_cxx_personality::CAUGHT_WRAPPER_NAME
                            | "Default"
                            | "default"
                    )
            ) || StructuredCxxPersonality::is_begin_catch(value)
                || StructuredCxxPersonality::is_end_catch(value)
        }
        _ => false,
    }
}
