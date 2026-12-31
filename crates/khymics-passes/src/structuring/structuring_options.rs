//! Port of `Khymics.Decompiler/Structuring/StructuringOptions.cs` (410 lines):
//! switch 结构事实、resugaring 上下文与选项记录，以及两条 pass 接口面。
//!
//! C# `ResugaringPasses` 默认清单（StructuringOptions.cs:147-409）已由
//! `default_resugaring_passes` 逐字序装配（135 条含重复趟）。枚举定名接口
//! `IEnumMemberNamer`（C# Emit 层）在此先以等价 trait 形状声明，Emit 波次
//! 落地后归位。

use std::sync::Arc;

use indexmap::IndexSet;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{SemanticMethod, TypeConstraint};
use khymics_core::model::{CancellationToken, MethodKey, TypeKey};

use crate::semantics::async_state_machine_folding::AsyncStateMachineFolding;
use crate::semantics::callee_outlining_facts::ICalleeOutliningFacts;
use crate::semantics::empty_method_lookup::IEmptyMethodLookup;
use crate::semantics::float_bit_pattern_folding::IMethodDeclarationLookup as FloatMethodDeclarationLookup;
use crate::semantics::inlined_accessors::IInlinedAccessorPolicy;
use crate::semantics::operator_declarations::{
    IMethodDeclarationLookup as OperatorMethodDeclarationLookup, IOperatorDeclarationLookup,
};
use crate::semantics::semantic_resolvers::{
    IConstructorSignatureLookup, IDeclaredFieldAccessibility, IInstanceFieldLookup,
    IMethodReturnTypeLookup, IStaticFieldLookup, ITrivialConstructorLookup, IUsageAddressLookup,
    IValueTypePartLookup, IVirtualDispatchResolver,
};

use super::block_flattening_pass::BlockFlatteningPass;
use super::boolean_conjunct_assign_pass::BooleanConjunctAssignPass;
use super::condition_merge_pass::ConditionMergePass;
use super::conditional_assign_pass::ConditionalAssignPass;
use super::control_flow_graph::ControlFlowGraph;
use super::expression_inlining_pass::ExpressionInliningPass;
use super::for_loop_resugaring_pass::ForLoopResugaringPass;
use super::goto_cleanup_pass::GotoCleanupPass;
use super::if_join_resugar_pass::IfJoinResugarPass;
use super::if_return_invert_pass::IfReturnInvertPass;
use super::induction_rebase_pass::InductionRebasePass;
use super::math_round_resugar_pass::MathRoundResugarPass;
use super::null_coalesce_assign_pass::NullCoalesceAssignPass;
use super::register_motion_pass::RegisterMotionPass;
use super::structured_array_initializer_pass::StructuredArrayInitializerPass;
use super::structured_ast::StructuredStatement;
use super::structured_boolean_value_pass::StructuredBooleanValuePass;
use super::structured_by_ref_direction_pass::StructuredByRefDirectionPass;
use super::structured_constant_condition_pass::StructuredConstantConditionPass;
use super::structured_constant_local_propagation_pass::StructuredConstantLocalPropagationPass;
use super::structured_constant_offset_fold_pass::StructuredConstantOffsetFoldPass;
use super::structured_constructed_null_test_pass::StructuredConstructedNullTestPass;
use super::structured_construction_overwrite_pass::StructuredConstructionOverwritePass;
use super::structured_constructor_chain_argument_pass::StructuredConstructorChainArgumentPass;
use super::structured_continue_guard_invert_pass::StructuredContinueGuardInvertPass;
use super::structured_copy_coalesce_pass::StructuredCopyCoalescePass;
use super::structured_dead_field_store_pass::StructuredDeadFieldStorePass;
use super::structured_dead_struct_local_pass::StructuredDeadStructLocalPass;
use super::structured_decision_tree_switch_pass::StructuredDecisionTreeSwitchPass;
use super::structured_delegate_method_choice_pass::StructuredDelegateMethodChoicePass;
use super::structured_discarded_value_pass::StructuredDiscardedValuePass;
use super::structured_dominated_identity_assign_pass::StructuredDominatedIdentityAssignPass;
use super::structured_duplicated_call_pass::StructuredDuplicatedCallPass;
use super::structured_empty_try_pass::StructuredEmptyTryPass;
use super::structured_entry_tested_do_while_pass::StructuredEntryTestedDoWhilePass;
use super::structured_enum_box_pass::StructuredEnumBoxPass;
use super::structured_enum_local_typing_pass::StructuredEnumLocalTypingPass;
use super::structured_enum_range_check_pass::StructuredEnumRangeCheckPass;
use super::structured_enum_switch_pass::StructuredEnumSwitchPass;
use super::structured_equality_switch_pass::StructuredEqualitySwitchPass;
use super::structured_exclusive_arm_local_split_pass::StructuredExclusiveArmLocalSplitPass;
use super::structured_exit_head_loop_pass::StructuredExitHeadLoopPass;
use super::structured_for_iterator_typing_pass::StructuredForIteratorTypingPass;
use super::structured_goto_latch_loop_pass::StructuredGotoLatchLoopPass;
use super::structured_guarded_do_while_pass::StructuredGuardedDoWhilePass;
use super::structured_guarded_loop_test_pass::StructuredGuardedLoopTestPass;
use super::structured_has_parent_unsafe_pass::StructuredHasParentUnsafePass;
use super::structured_head_read_loop_pass::StructuredHeadReadLoopPass;
use super::structured_high_word_counter_pass::StructuredHighWordCounterPass;
use super::structured_hoisted_exit_statement_pass::StructuredHoistedExitStatementPass;
use super::structured_implicit_null_check_pass::StructuredImplicitNullCheckPass;
use super::structured_index_local_typing_pass::StructuredIndexLocalTypingPass;
use super::structured_index_offset_pass::StructuredIndexOffsetPass;
use super::structured_induction_copy_merge_pass::StructuredInductionCopyMergePass;
use super::structured_inline_list_add_pass::StructuredInlineListAddPass;
use super::structured_integer_join_typing_pass::StructuredIntegerJoinTypingPass;
use super::structured_landing_pad_catch_pass::StructuredLandingPadCatchPass;
use super::structured_latch_reload_pass::StructuredLatchReloadPass;
use super::structured_loop_jump_pass::StructuredLoopJumpPass;
use super::structured_loop_return_exit_pass::StructuredLoopReturnExitPass;
use super::structured_lost_stack_slot_pass::StructuredLostStackSlotPass;
use super::structured_mathf_periodic_pass::StructuredMathfPeriodicPass;
use super::structured_merged_return_split_pass::StructuredMergedReturnSplitPass;
use super::structured_mid_test_loop_pass::StructuredMidTestLoopPass;
use super::structured_nullable_packed_compare_pass::StructuredNullablePackedComparePass;
use super::structured_object_initializer_pass::StructuredObjectInitializerPass;
use super::structured_overwritten_store_pass::StructuredOverwrittenStorePass;
use super::structured_paired_induction_pass::StructuredPairedInductionPass;
use super::structured_pivot_switch_merge_pass::StructuredPivotSwitchMergePass;
use super::structured_projected_value_copy_pass::StructuredProjectedValueCopyPass;
use super::structured_prologue_loop_pass::StructuredPrologueLoopPass;
use super::structured_reloaded_read_pass::StructuredReloadedReadPass;
use super::structured_scaled_counter_pass::StructuredScaledCounterPass;
use super::structured_self_goto_while_pass::StructuredSelfGotoWhilePass;
use super::structured_sequential_type_split_pass::StructuredSequentialTypeSplitPass;
use super::structured_shared_goto_tail_pass::StructuredSharedGotoTailPass;
use super::structured_sole_member_local_pass::StructuredSoleMemberLocalPass;
use super::structured_straight_constant_branch_pass::StructuredStraightConstantBranchPass;
use super::structured_trivial_construction_pass::StructuredTrivialConstructionPass;
use super::structured_unbound_enum_argument_pass::StructuredUnboundEnumArgumentPass;
use super::structured_unity_rounding_pass::StructuredUnityRoundingPass;
use super::structured_unknown_load_pass::StructuredUnknownLoadPass;
use super::structured_unused_assign_pass::StructuredUnusedAssignPass;
use super::structured_value_ctor_replay_pass::StructuredValueCtorReplayPass;
use super::structured_value_retype_pass::StructuredValueRetypePass;
use super::structured_value_web_split_pass::StructuredValueWebSplitPass;
use super::structured_whole_value_copy_pass::StructuredWholeValueCopyPass;
use super::structured_widened_counter_pass::StructuredWidenedCounterPass;
use super::structured_width_mask_pass::StructuredWidthMaskPass;
use super::structured_zero_init_sink_pass::StructuredZeroInitSinkPass;
use super::structured_zero_trip_guard_pass::StructuredZeroTripGuardPass;
use super::structured_zeroed_field_store_pass::StructuredZeroedFieldStorePass;
use super::switch_arm_inlining_pass::SwitchArmInliningPass;
use super::switch_bounds_guard_pass::SwitchBoundsGuardPass;
use super::switch_guard_hoist_pass::SwitchGuardHoistPass;
use super::switch_join_break_pass::SwitchJoinBreakPass;
use super::tail_merge_pass::TailMergePass;
use super::try_finally_pass::TryFinallyPass;

/// C# `SwitchCaseStructure` 记录。
#[derive(Clone, Debug, PartialEq)]
pub struct SwitchCaseStructure {
    pub matched: Arc<khymics_core::ir::SemanticExpression>,
    pub target_block: i32,
    pub evidence: EvidenceSet,
}

/// C# `SwitchStructure` 记录（jump table 事实）。
#[derive(Clone, Debug)]
pub struct SwitchStructure {
    pub selector: Arc<khymics_core::ir::SemanticExpression>,
    pub cases: Arc<[SwitchCaseStructure]>,
    pub default_block: i32,
    pub evidence: EvidenceSet,
    /// init 面：提供者核实过的越界守卫块；没有核实过的守卫时为空。
    pub guard_block: Option<i32>,
}

/// C# `ISwitchStructureProvider` 接口：由反汇编前端提供 jump table 事实，
/// 以块为锚点，不猜测表范围或 case 值。
pub trait ISwitchStructureProvider: Send + Sync {
    fn get_switch(
        &self,
        method: &SemanticMethod,
        block: &khymics_core::ir::SemanticBlock,
    ) -> Option<SwitchStructure>;

    /// NOTE(port): C# 以向下转型取 `JumpTableSwitchProvider.LastRejectReason`
    /// （ControlFlowGraph.Build 的诊断后缀）；Rust 无 trait 对象向下转型，
    /// 等价面为本默认方法，实现方（JumpTableSwitchProvider）重写返回。
    fn last_reject_reason(&self) -> Option<Arc<str>> {
        None
    }

    /// C# `(options.SwitchProvider as JumpTableSwitchProvider)?.Registry`：结构化层
    /// 尾巴复制 / 跳板折叠改块号时要同步重映射的跳转表登记处。默认无表。
    fn registry(&self) -> Option<khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry> {
        None
    }
}

/// C# `IEnumMemberNamer` 接口（Emit 层定义；此处先以等价形状声明，见文件头 NOTE）。
pub trait IEnumMemberNamer: Send + Sync {
    fn is_enum(&self, ty: &TypeKey) -> bool;
    fn try_name(&self, ty: &TypeKey, value: u64) -> Option<Arc<str>>;

    /// 标了 `[Flags]` 的枚举上不等于任何单个成员的值：拆成成员的按位或
    /// （按值从小到大），拆不开为 `None`（C# 默认实现恒 false）。
    fn try_combination(&self, _ty: &TypeKey, _value: u64) -> Option<Arc<[Arc<str>]>> {
        None
    }

    /// 枚举的底层整数类型（`value__` 字段的类型）：宽度与符号；不知道时 `None`。
    fn underlying(&self, _ty: &TypeKey) -> Option<(i32, bool)> {
        None
    }
}

/// C# `ValueFunctionTemplate` 记录（纯值函数的模板）。
#[derive(Clone, Debug)]
pub struct ValueFunctionTemplate {
    pub method: MethodKey,
    pub parameters: Arc<[khymics_core::ir::SemanticExpression]>,
    pub returns: TypeConstraint,
    /// 布局字段名（按偏移排）；标量返回值时为空。
    pub names: Arc<[Arc<str>]>,
    pub components: Arc<[khymics_core::ir::SemanticExpression]>,
}

/// C# `IValueFunctionTemplates` 接口：调用方可以写回的纯值函数模板。
pub trait IValueFunctionTemplates: Send + Sync {
    fn functions(&self, caller: &MethodKey, owner: &TypeKey) -> Vec<ValueFunctionTemplate>;
}

/// C# `IStructuredResugaringPass` 接口：可选语法糖重写，不得改图上的边。
pub trait IStructuredResugaringPass: Send + Sync {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement>;
}

/// C# `IControlFlowRewrite` 接口：只改控制流形状的 resugaring。
/// 每趟之后 `ControlFlowStructurer` 要核对流等价（`FlowEquivalence`），
/// 不同就撤回。
pub trait IControlFlowRewrite: IStructuredResugaringPass {}

/// C# `StructuredResugaringContext` 记录：一趟 resugaring 的工作现场。
pub struct StructuredResugaringContext {
    pub semantic: SemanticMethod,
    pub graph: ControlFlowGraph,
    pub field_lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    pub enums: Option<Arc<dyn IEnumMemberNamer>>,
    pub constructors: Option<Arc<dyn IConstructorSignatureLookup>>,
    pub dispatch_resolver: Option<Arc<dyn IVirtualDispatchResolver>>,
    pub original_irreducible: bool,
    pub functions: Option<Arc<dyn IValueFunctionTemplates>>,
    pub callees: Option<Arc<dyn ICalleeOutliningFacts>>,
    /// C# 以 `context.FieldLookup as ITrivialConstructorLookup` 取的面（Rust 无向下转型，
    /// 由管道装配把同一适配器的该面单独传入；趟内槽位优先，缺位时回落到这里）。
    pub trivial_constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
    /// C# `context.FieldLookup as IStaticFieldLookup` 面。
    pub statics: Option<Arc<dyn IStaticFieldLookup + Send + Sync>>,
    /// C# `context.FieldLookup as IMethodDeclarationLookup`（float 位型拷贝）面。
    pub method_declarations: Option<Arc<dyn FloatMethodDeclarationLookup + Send + Sync>>,
    /// C# `context.FieldLookup as IMethodDeclarationLookup`（operator 拷贝）面。
    pub operator_method_declarations:
        Option<Arc<dyn OperatorMethodDeclarationLookup + Send + Sync>>,
    /// C# `context.FieldLookup as IOperatorDeclarationLookup` 面。
    pub operators: Option<Arc<dyn IOperatorDeclarationLookup + Send + Sync>>,
    /// C# `context.FieldLookup is IMethodReturnTypeLookup` 面。
    pub return_types: Option<Arc<dyn IMethodReturnTypeLookup + Send + Sync>>,
    /// C# `context.FieldLookup is IInlinedAccessorPolicy` 面。
    pub accessor_policy: Option<Arc<dyn IInlinedAccessorPolicy + Send + Sync>>,
    /// C# `context.FieldLookup as IDeclaredFieldAccessibility` 面。
    pub declared_access: Option<Arc<dyn IDeclaredFieldAccessibility + Send + Sync>>,
    /// C# `context.FieldLookup as IEmptyMethodLookup` 面。
    pub empty_methods: Option<Arc<dyn IEmptyMethodLookup + Send + Sync>>,
    /// C# 面（usage 地址查找）: `context.FieldLookup` 同适配器面。
    pub usages: Option<Arc<dyn IUsageAddressLookup + Send + Sync>>,
    /// C# `context.FieldLookup as IValueTypePartLookup` 面（值类型分量按布局取字段）。
    pub value_type_parts: Option<Arc<dyn IValueTypePartLookup + Send + Sync>>,
    /// 取消令牌（C# 环境式 `DecompilerCancellation` 的显式面；结构化器经 options 传入）。
    pub cancellation_token: CancellationToken,
}

impl StructuredResugaringContext {
    /// C# `ConstructorLookup`：没单独传入时沿用 `FieldLookup`（事实适配器通常
    /// 同时实现两者）。
    /// NOTE(port): Rust trait 对象无法向下转型，此处只能返回单独传入的
    /// `constructors` 面；管道装配时把同一适配器的两个面分开传入即可。
    pub fn constructor_lookup(&self) -> Option<&dyn IConstructorSignatureLookup> {
        self.constructors.as_deref()
    }

    /// C# `BodyReturnType`：方法体里 `return` 语句实际对应的返回类型
    /// （async 方法解包 `Task<T>` → `T`）。
    pub fn body_return_type(&self) -> Option<TypeConstraint> {
        AsyncStateMachineFolding::body_return_type(&self.semantic, self.field_lookup.as_deref())
    }
}

/// 残留探针工厂面（依赖倒置：真探针 `CSharpResidueProbe` 在 khymics-emit，
/// passes 不能反向依赖 emit；管线层以适配器经 `StructuringOptions` 装上，
/// 无工厂时结构化器回退到近似桩，见 `control_flow_structurer.rs` 的 NOTE）。
pub trait ResidueProbeFactory: Send + Sync {
    /// 为这份语义方法造探针（C# `new CSharpResidueProbe(method)`）。
    fn probe_for(&self, method: &SemanticMethod) -> Arc<dyn ResidueProbe>;
}

/// 残留计数面（C# `CSharpResidueProbe.Count`）。
pub trait ResidueProbe: Send + Sync {
    fn count(&self, statement: &StructuredStatement) -> i32;
}

/// C# `StructuringOptions` 记录（C# record 的 `with` 浅拷贝等价于 `Clone`）。
#[derive(Clone)]
pub struct StructuringOptions {
    pub enable_resugaring: bool,
    pub prefer_goto_for_irreducible: bool,
    /// 多入口的环先按受控节点分裂改成单入口再归约（`IrreducibleEntrySplitting`）。
    pub split_irreducible_entries: bool,
    pub has_exception_regions: bool,
    /// 本次结构化的方法体自己的局部所在编号段（`SemanticLocalRenumbering.Bucket`）。
    pub local_bucket: i32,
    /// 递归结构化 lambda 块图时包住它的各层编号段；外层方法是空集。
    pub enclosing_buckets: IndexSet<i32>,
    /// 每趟 resugaring 之间检查一次；导出给单个方法设了时间预算。
    pub cancellation_token: CancellationToken,
    pub switch_provider: Option<Arc<dyn ISwitchStructureProvider>>,
    /// 结构化之后页基址常和 `load.unknown` 回到同一条语句序列；有查找表才再跑
    /// 一轮字段 / usage 折叠，没有就跳过。
    pub field_lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    /// metadata 枚举表（装箱收成 `new SomeEnum(…)` 时认类型）。
    pub enums: Option<Arc<dyn IEnumMemberNamer>>,
    /// 按声明类型 + 用户实参个数取唯一实例 `.ctor`。
    pub constructors: Option<Arc<dyn IConstructorSignatureLookup>>,
    /// 类 / 接口 vtable 定名。
    pub dispatch_resolver: Option<Arc<dyn IVirtualDispatchResolver>>,
    /// 纯值函数的模板（被调方自己的体）。
    pub functions: Option<Arc<dyn IValueFunctionTemplates>>,
    /// 反内联的事实（候选方法、访问性、被调方自己的体）。
    pub callees: Option<Arc<dyn ICalleeOutliningFacts>>,
    /// C# 以 `FieldLookup as IX` 取的各面（同一适配器多面，见 `StructuredResugaringContext` 注）。
    pub trivial_constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
    pub statics: Option<Arc<dyn IStaticFieldLookup + Send + Sync>>,
    pub method_declarations: Option<Arc<dyn FloatMethodDeclarationLookup + Send + Sync>>,
    pub operator_method_declarations:
        Option<Arc<dyn OperatorMethodDeclarationLookup + Send + Sync>>,
    pub operators: Option<Arc<dyn IOperatorDeclarationLookup + Send + Sync>>,
    pub return_types: Option<Arc<dyn IMethodReturnTypeLookup + Send + Sync>>,
    pub accessor_policy: Option<Arc<dyn IInlinedAccessorPolicy + Send + Sync>>,
    pub declared_access: Option<Arc<dyn IDeclaredFieldAccessibility + Send + Sync>>,
    pub empty_methods: Option<Arc<dyn IEmptyMethodLookup + Send + Sync>>,
    pub usages: Option<Arc<dyn IUsageAddressLookup + Send + Sync>>,
    /// C# 以 `FieldLookup as IValueTypePartLookup` 取的面（同一适配器多面，见 `StructuredResugaringContext` 注）。
    pub value_type_parts: Option<Arc<dyn IValueTypePartLookup + Send + Sync>>,
    /// 可选语法糖重写序列（默认清单见 `default_resugaring_passes`）。
    pub resugaring_passes: Arc<[ResugaringPassEntry]>,
    /// 残留探针工厂（管线层装真探针适配器；缺省回退近似桩）。
    pub residue_probe_factory: Option<Arc<dyn ResidueProbeFactory>>,
}

impl Default for StructuringOptions {
    /// C# `StructuringOptions.Default`（`EnableResugaring`/`PreferGotoForIrreducible`/
    /// `SplitIrreducibleEntries` 为真，其余为默认）。
    fn default() -> Self {
        Self {
            enable_resugaring: true,
            prefer_goto_for_irreducible: true,
            split_irreducible_entries: true,
            has_exception_regions: false,
            local_bucket: 0,
            enclosing_buckets: IndexSet::new(),
            cancellation_token: CancellationToken::default(),
            switch_provider: None,
            field_lookup: None,
            enums: None,
            constructors: None,
            dispatch_resolver: None,
            functions: None,
            callees: None,
            trivial_constructors: None,
            statics: None,
            method_declarations: None,
            operator_method_declarations: None,
            operators: None,
            return_types: None,
            accessor_policy: None,
            declared_access: None,
            empty_methods: None,
            usages: None,
            value_type_parts: None,
            resugaring_passes: default_resugaring_passes(),
            residue_probe_factory: None,
        }
    }
}

impl StructuringOptions {
    pub fn new() -> Self {
        Self::default()
    }
}

/// C# `ResugaringPasses` 默认清单的一条（StructuringOptions.cs:147-409 逐字序）：
/// 趟对象 + 趟名（C# `GetType().Name` 面）+ 是否 `IControlFlowRewrite`。
#[derive(Clone)]
pub struct ResugaringPassEntry {
    pub pass: Arc<dyn IStructuredResugaringPass>,
    pub name: &'static str,
    pub control_flow_rewrite: bool,
}

fn entry(
    pass: Arc<dyn IStructuredResugaringPass>,
    name: &'static str,
    control_flow_rewrite: bool,
) -> ResugaringPassEntry {
    ResugaringPassEntry {
        pass,
        name,
        control_flow_rewrite,
    }
}

/// C# `StructuringOptions.ResugaringPasses` 默认值：按序构造的完整趟序（135 条，含重复趟）。
pub fn default_resugaring_passes() -> Arc<[ResugaringPassEntry]> {
    Arc::from(vec![
        entry(
            Arc::new(StructuredByRefDirectionPass::default()),
            "StructuredByRefDirectionPass",
            false,
        ),
        entry(
            Arc::new(StructuredSoleMemberLocalPass),
            "StructuredSoleMemberLocalPass",
            false,
        ),
        entry(
            Arc::new(StructuredLoopJumpPass),
            "StructuredLoopJumpPass",
            true,
        ),
        entry(Arc::new(GotoCleanupPass), "GotoCleanupPass", true),
        entry(
            Arc::new(SwitchArmInliningPass),
            "SwitchArmInliningPass",
            true,
        ),
        entry(Arc::new(GotoCleanupPass), "GotoCleanupPass", true),
        entry(Arc::new(SwitchGuardHoistPass), "SwitchGuardHoistPass", true),
        entry(
            Arc::new(SwitchBoundsGuardPass),
            "SwitchBoundsGuardPass",
            false,
        ),
        entry(Arc::new(GotoCleanupPass), "GotoCleanupPass", true),
        entry(Arc::new(SwitchJoinBreakPass), "SwitchJoinBreakPass", true),
        entry(
            Arc::new(SwitchArmInliningPass),
            "SwitchArmInliningPass",
            true,
        ),
        entry(Arc::new(GotoCleanupPass), "GotoCleanupPass", true),
        entry(Arc::new(SwitchJoinBreakPass), "SwitchJoinBreakPass", true),
        entry(Arc::new(GotoCleanupPass), "GotoCleanupPass", true),
        entry(Arc::new(BlockFlatteningPass), "BlockFlatteningPass", true),
        entry(Arc::new(SwitchJoinBreakPass), "SwitchJoinBreakPass", true),
        entry(
            Arc::new(StructuredWholeValueCopyPass::default()),
            "StructuredWholeValueCopyPass",
            false,
        ),
        entry(Arc::new(RegisterMotionPass), "RegisterMotionPass", false),
        entry(
            Arc::new(StructuredConstructedNullTestPass),
            "StructuredConstructedNullTestPass",
            false,
        ),
        entry(
            Arc::new(ExpressionInliningPass::new()),
            "ExpressionInliningPass",
            false,
        ),
        entry(
            Arc::new(StructuredUnknownLoadPass::default()),
            "StructuredUnknownLoadPass",
            false,
        ),
        entry(
            Arc::new(StructuredHighWordCounterPass),
            "StructuredHighWordCounterPass",
            false,
        ),
        entry(
            Arc::new(StructuredInlineListAddPass),
            "StructuredInlineListAddPass",
            false,
        ),
        entry(
            Arc::new(ConditionalAssignPass),
            "ConditionalAssignPass",
            false,
        ),
        entry(Arc::new(TailMergePass), "TailMergePass", false),
        entry(Arc::new(IfJoinResugarPass), "IfJoinResugarPass", true),
        entry(
            Arc::new(NullCoalesceAssignPass),
            "NullCoalesceAssignPass",
            false,
        ),
        entry(Arc::new(SwitchJoinBreakPass), "SwitchJoinBreakPass", true),
        entry(
            Arc::new(BooleanConjunctAssignPass),
            "BooleanConjunctAssignPass",
            false,
        ),
        entry(
            Arc::new(MathRoundResugarPass),
            "MathRoundResugarPass",
            false,
        ),
        entry(Arc::new(ConditionMergePass), "ConditionMergePass", true),
        entry(
            Arc::new(StructuredHasParentUnsafePass::default()),
            "StructuredHasParentUnsafePass",
            false,
        ),
        entry(Arc::new(GotoCleanupPass), "GotoCleanupPass", true),
        entry(Arc::new(IfReturnInvertPass), "IfReturnInvertPass", true),
        entry(Arc::new(ConditionMergePass), "ConditionMergePass", true),
        entry(
            Arc::new(StructuredHasParentUnsafePass::default()),
            "StructuredHasParentUnsafePass",
            false,
        ),
        entry(
            Arc::new(StructuredMergedReturnSplitPass),
            "StructuredMergedReturnSplitPass",
            false,
        ),
        entry(
            Arc::new(StructuredGuardedDoWhilePass),
            "StructuredGuardedDoWhilePass",
            false,
        ),
        entry(
            Arc::new(StructuredInductionCopyMergePass),
            "StructuredInductionCopyMergePass",
            false,
        ),
        entry(
            Arc::new(StructuredGotoLatchLoopPass),
            "StructuredGotoLatchLoopPass",
            true,
        ),
        entry(
            Arc::new(StructuredLatchReloadPass),
            "StructuredLatchReloadPass",
            false,
        ),
        entry(
            Arc::new(StructuredMidTestLoopPass),
            "StructuredMidTestLoopPass",
            false,
        ),
        entry(
            Arc::new(StructuredExitHeadLoopPass::default()),
            "StructuredExitHeadLoopPass",
            false,
        ),
        entry(
            Arc::new(StructuredHoistedExitStatementPass),
            "StructuredHoistedExitStatementPass",
            false,
        ),
        entry(
            Arc::new(StructuredHeadReadLoopPass),
            "StructuredHeadReadLoopPass",
            false,
        ),
        entry(
            Arc::new(StructuredLoopReturnExitPass),
            "StructuredLoopReturnExitPass",
            true,
        ),
        entry(
            Arc::new(StructuredReloadedReadPass::default()),
            "StructuredReloadedReadPass",
            false,
        ),
        entry(
            Arc::new(ForLoopResugaringPass),
            "ForLoopResugaringPass",
            false,
        ),
        entry(
            Arc::new(StructuredEntryTestedDoWhilePass),
            "StructuredEntryTestedDoWhilePass",
            false,
        ),
        entry(
            Arc::new(StructuredSharedGotoTailPass),
            "StructuredSharedGotoTailPass",
            true,
        ),
        entry(
            Arc::new(StructuredSelfGotoWhilePass),
            "StructuredSelfGotoWhilePass",
            true,
        ),
        entry(
            Arc::new(StructuredPrologueLoopPass),
            "StructuredPrologueLoopPass",
            true,
        ),
        entry(
            Arc::new(StructuredValueWebSplitPass),
            "StructuredValueWebSplitPass",
            false,
        ),
        entry(
            Arc::new(StructuredValueRetypePass),
            "StructuredValueRetypePass",
            false,
        ),
        entry(
            Arc::new(StructuredZeroInitSinkPass),
            "StructuredZeroInitSinkPass",
            false,
        ),
        entry(
            Arc::new(StructuredZeroedFieldStorePass::default()),
            "StructuredZeroedFieldStorePass",
            false,
        ),
        entry(
            Arc::new(StructuredOverwrittenStorePass),
            "StructuredOverwrittenStorePass",
            false,
        ),
        entry(
            Arc::new(StructuredTrivialConstructionPass::default()),
            "StructuredTrivialConstructionPass",
            false,
        ),
        entry(
            Arc::new(StructuredConstructionOverwritePass::default()),
            "StructuredConstructionOverwritePass",
            false,
        ),
        entry(
            Arc::new(StructuredObjectInitializerPass),
            "StructuredObjectInitializerPass",
            false,
        ),
        entry(
            Arc::new(StructuredValueWebSplitPass),
            "StructuredValueWebSplitPass",
            false,
        ),
        entry(
            Arc::new(ExpressionInliningPass::new()),
            "ExpressionInliningPass",
            false,
        ),
        entry(
            Arc::new(StructuredIndexOffsetPass),
            "StructuredIndexOffsetPass",
            false,
        ),
        entry(Arc::new(InductionRebasePass), "InductionRebasePass", false),
        entry(
            Arc::new(StructuredPairedInductionPass),
            "StructuredPairedInductionPass",
            false,
        ),
        entry(
            Arc::new(StructuredScaledCounterPass),
            "StructuredScaledCounterPass",
            false,
        ),
        entry(
            Arc::new(StructuredGuardedLoopTestPass),
            "StructuredGuardedLoopTestPass",
            false,
        ),
        entry(Arc::new(TailMergePass), "TailMergePass", false),
        entry(Arc::new(IfJoinResugarPass), "IfJoinResugarPass", true),
        entry(
            Arc::new(NullCoalesceAssignPass),
            "NullCoalesceAssignPass",
            false,
        ),
        entry(
            Arc::new(ForLoopResugaringPass),
            "ForLoopResugaringPass",
            false,
        ),
        entry(
            Arc::new(StructuredGuardedLoopTestPass),
            "StructuredGuardedLoopTestPass",
            false,
        ),
        entry(
            Arc::new(StructuredZeroTripGuardPass),
            "StructuredZeroTripGuardPass",
            false,
        ),
        entry(
            Arc::new(StructuredUnknownLoadPass::default()),
            "StructuredUnknownLoadPass",
            false,
        ),
        entry(
            Arc::new(StructuredImplicitNullCheckPass),
            "StructuredImplicitNullCheckPass",
            false,
        ),
        entry(
            Arc::new(StructuredLostStackSlotPass),
            "StructuredLostStackSlotPass",
            false,
        ),
        entry(
            Arc::new(StructuredLandingPadCatchPass::default()),
            "StructuredLandingPadCatchPass",
            false,
        ),
        entry(
            Arc::new(StructuredByRefDirectionPass::default()),
            "StructuredByRefDirectionPass",
            false,
        ),
        entry(
            Arc::new(StructuredStraightConstantBranchPass),
            "StructuredStraightConstantBranchPass",
            false,
        ),
        entry(Arc::new(TryFinallyPass::default()), "TryFinallyPass", false),
        entry(Arc::new(SwitchJoinBreakPass), "SwitchJoinBreakPass", true),
        entry(Arc::new(GotoCleanupPass), "GotoCleanupPass", true),
        entry(
            Arc::new(StructuredDuplicatedCallPass),
            "StructuredDuplicatedCallPass",
            false,
        ),
        entry(
            Arc::new(StructuredEnumSwitchPass),
            "StructuredEnumSwitchPass",
            false,
        ),
        entry(Arc::new(SwitchGuardHoistPass), "SwitchGuardHoistPass", true),
        entry(
            Arc::new(SwitchBoundsGuardPass),
            "SwitchBoundsGuardPass",
            false,
        ),
        entry(
            Arc::new(StructuredForIteratorTypingPass),
            "StructuredForIteratorTypingPass",
            false,
        ),
        entry(
            Arc::new(StructuredIndexLocalTypingPass),
            "StructuredIndexLocalTypingPass",
            false,
        ),
        entry(
            Arc::new(StructuredExclusiveArmLocalSplitPass),
            "StructuredExclusiveArmLocalSplitPass",
            false,
        ),
        entry(
            Arc::new(ExpressionInliningPass::new()),
            "ExpressionInliningPass",
            false,
        ),
        entry(
            Arc::new(StructuredValueCtorReplayPass),
            "StructuredValueCtorReplayPass",
            false,
        ),
        entry(
            Arc::new(StructuredConstantLocalPropagationPass),
            "StructuredConstantLocalPropagationPass",
            false,
        ),
        entry(
            Arc::new(StructuredConstantConditionPass),
            "StructuredConstantConditionPass",
            false,
        ),
        entry(
            Arc::new(StructuredArrayInitializerPass),
            "StructuredArrayInitializerPass",
            false,
        ),
        entry(
            Arc::new(ExpressionInliningPass::new()),
            "ExpressionInliningPass",
            false,
        ),
        entry(
            Arc::new(StructuredSequentialTypeSplitPass::default()),
            "StructuredSequentialTypeSplitPass",
            false,
        ),
        entry(
            Arc::new(StructuredDiscardedValuePass),
            "StructuredDiscardedValuePass",
            false,
        ),
        entry(
            Arc::new(StructuredEnumBoxPass),
            "StructuredEnumBoxPass",
            false,
        ),
        entry(
            Arc::new(StructuredUnboundEnumArgumentPass),
            "StructuredUnboundEnumArgumentPass",
            false,
        ),
        entry(
            Arc::new(StructuredWidthMaskPass),
            "StructuredWidthMaskPass",
            false,
        ),
        entry(
            Arc::new(StructuredProjectedValueCopyPass),
            "StructuredProjectedValueCopyPass",
            false,
        ),
        entry(
            Arc::new(StructuredUnusedAssignPass),
            "StructuredUnusedAssignPass",
            false,
        ),
        entry(
            Arc::new(StructuredEmptyTryPass),
            "StructuredEmptyTryPass",
            false,
        ),
        entry(
            Arc::new(StructuredDeadStructLocalPass),
            "StructuredDeadStructLocalPass",
            false,
        ),
        entry(
            Arc::new(StructuredDeadFieldStorePass),
            "StructuredDeadFieldStorePass",
            false,
        ),
        entry(
            Arc::new(StructuredOverwrittenStorePass),
            "StructuredOverwrittenStorePass",
            false,
        ),
        entry(
            Arc::new(ExpressionInliningPass::new()),
            "ExpressionInliningPass",
            false,
        ),
        entry(
            Arc::new(StructuredUnityRoundingPass::default()),
            "StructuredUnityRoundingPass",
            false,
        ),
        entry(
            Arc::new(StructuredMathfPeriodicPass),
            "StructuredMathfPeriodicPass",
            false,
        ),
        entry(
            Arc::new(StructuredCopyCoalescePass),
            "StructuredCopyCoalescePass",
            false,
        ),
        entry(
            Arc::new(StructuredWidthMaskPass),
            "StructuredWidthMaskPass",
            false,
        ),
        entry(Arc::new(TailMergePass), "TailMergePass", false),
        entry(Arc::new(IfJoinResugarPass), "IfJoinResugarPass", true),
        entry(Arc::new(ConditionMergePass), "ConditionMergePass", true),
        entry(
            Arc::new(StructuredHasParentUnsafePass::default()),
            "StructuredHasParentUnsafePass",
            false,
        ),
        entry(
            Arc::new(StructuredContinueGuardInvertPass),
            "StructuredContinueGuardInvertPass",
            true,
        ),
        entry(
            Arc::new(StructuredSharedGotoTailPass),
            "StructuredSharedGotoTailPass",
            true,
        ),
        entry(
            Arc::new(StructuredSelfGotoWhilePass),
            "StructuredSelfGotoWhilePass",
            true,
        ),
        entry(
            Arc::new(StructuredEqualitySwitchPass),
            "StructuredEqualitySwitchPass",
            false,
        ),
        entry(
            Arc::new(StructuredPivotSwitchMergePass),
            "StructuredPivotSwitchMergePass",
            false,
        ),
        entry(
            Arc::new(StructuredDecisionTreeSwitchPass),
            "StructuredDecisionTreeSwitchPass",
            false,
        ),
        entry(
            Arc::new(StructuredExclusiveArmLocalSplitPass),
            "StructuredExclusiveArmLocalSplitPass",
            false,
        ),
        entry(
            Arc::new(ExpressionInliningPass::new()),
            "ExpressionInliningPass",
            false,
        ),
        entry(
            Arc::new(StructuredDominatedIdentityAssignPass),
            "StructuredDominatedIdentityAssignPass",
            false,
        ),
        entry(
            Arc::new(StructuredUnusedAssignPass),
            "StructuredUnusedAssignPass",
            false,
        ),
        entry(
            Arc::new(StructuredConstructorChainArgumentPass),
            "StructuredConstructorChainArgumentPass",
            false,
        ),
        entry(
            Arc::new(StructuredDelegateMethodChoicePass),
            "StructuredDelegateMethodChoicePass",
            false,
        ),
        entry(
            Arc::new(StructuredNullablePackedComparePass),
            "StructuredNullablePackedComparePass",
            false,
        ),
        entry(
            Arc::new(StructuredIntegerJoinTypingPass),
            "StructuredIntegerJoinTypingPass",
            false,
        ),
        entry(
            Arc::new(StructuredWidenedCounterPass),
            "StructuredWidenedCounterPass",
            false,
        ),
        entry(
            Arc::new(StructuredConstantOffsetFoldPass),
            "StructuredConstantOffsetFoldPass",
            false,
        ),
        entry(
            Arc::new(StructuredBooleanValuePass),
            "StructuredBooleanValuePass",
            false,
        ),
        entry(
            Arc::new(StructuredEnumLocalTypingPass),
            "StructuredEnumLocalTypingPass",
            false,
        ),
        entry(
            Arc::new(StructuredEnumRangeCheckPass),
            "StructuredEnumRangeCheckPass",
            false,
        ),
        entry(
            Arc::new(StructuredZeroInitSinkPass),
            "StructuredZeroInitSinkPass",
            false,
        ),
    ])
}
