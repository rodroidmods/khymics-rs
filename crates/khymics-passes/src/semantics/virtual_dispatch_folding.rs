//! Port of `Khymics.Decompiler/Semantics/VirtualDispatchFolding.cs` (central file).
//!
//! 已移植：`InterfaceSlotMethod` / `VtableSlotMethod` / `VtableSlotMethodMerged`
//! （C# 2429–2606）连同其支撑助手 `TryTraceInterfaceResolve` /
//! `TryCommonResolve` / `TryFastPathSlot` 链（C# 3752–3834、4035–4129、4848–5120、
//! 8002–8059）、`IsKlassOf` / `SameReceiver` / `ReceiverObject` / `TryMemoryOffset` /
//! `UnwrapInvokeDataHalf` / `VtableSlot`（C# 2608–2812）、`ResolveVirtualOnReceiver` /
//! `ResolveVirtualOnType` / `Inflate`（C# 1897–1956、4270–4298）、
//! `ReceiverDeclaredType` 及助手（C# 2152–2415）、`SingleAssignments`（C# 4301–4368）、
//! `ReceiverKey` / `SmallConstant` / `SignedDisplacement` / `SameExpression` /
//! `Unwrap` / `IsMetadataUsage`（C# 5131–5194、6599–6661）、
//! `BindNativeCall` / `TryExtractByRegisters`（C# 5322–5545），及
//! `RegisterValueParameters` / `IsFirstRegisterWord`（C# 97–125）。
//! `Apply` / `ApplyCore` 子步链（C# 50–217）、`FoldInterfaceInvokers`（250–362）、
//! `FoldDirectVirtualCalls` 全链（372–1882：拆分类型测试汇合尾块、
//! `RewriteDirectVirtual`、`TryFoldDirectVirtualCall` 及其三路回退）、实参绑定簇
//! （5208–6661：`TryExtractUserArguments` / `BindPackedUserArguments` /
//! `BindByAapcs64` / `CollectFramePassedAggregates` 等，栈形参经
//! `StackArgumentSite` → `OutgoingArea`/`StackArgumentBinding`）、计划机器
//! （2814–4003：`FoldPlan` / `TryPlanInterfaceDispatch` /
//! `TryPlanSlowPathByInvokeData` / `DeadBookkeeping` / 区域收集簇 6663–6950 /
//! 快路径目标簇 4133–4182、4615–4846）。
//! 委托/方法指针簇（6958–8089：`FoldDelegateMethodGroups` /
//! `FoldInterfaceMethodPointers` / `SkipDeadMethodGroupDispatch` 及
//! `TryFindFoldedDelegate` / `RewriteDelegateGroup` / `TryFoldDelegateGroup`
//! 等）；SharedTail 子步见 virtual_dispatch_folding_shared_tail.rs。
//! NOTE(port): 仍延迟——`TryPlanGenericVirtualDispatch` 已接全签名
//! `name_generic_virtual_call`，但 `resolver_named` 恒 `None` 且 lookup 传
//! `None`（`IVirtualDispatchResolver`  trait 无静态字段 / 具名方法访问器，
//! `IStaticFieldLookup`、`INamedMethodResolver` 向下转型均缺失，见
//! `hierarchy_layout`、`try_plan_generic_virtual_dispatch` 注释）。
//! `NarrowedReceiverOf` 身份表已移植：见 `narrowed_receivers` 字段与
//! `narrowed_receiver_of`（键为 intrinsic 的 `Arc` 指针，近似见该处）。
//! NOTE(port): `Inflate` 的 `t_instanceFields as IMethodReturnTypeLookup` 在 Rust
//! 里是 `IInstanceFieldLookup` 的默认方法（`method_return_type` 等），
//! C# 的 `is IMethodReturnTypeLookup` 守卫降级为恒真——签名取不到时原样返回。

use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, ManagedArrayType, SemanticBlock,
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::address_form::AddressForm;
use super::allocation_ctor_folding::{try_parse_type_usage_name, type_key_from_full_name};
use super::async_state_machine_graph::AsyncStateMachineGraph;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::generic_virtual_lookup_normalization::GenericVirtualLookupNormalization;
use super::hfa_value_packing::HfaValuePacking;
use super::indirect_result_abi::IndirectResultAbi;
use super::inlined_accessors::InlinedAccessorPurity;
use super::integer_aggregate_argument_packing::IntegerAggregateArgumentPacking;
use super::known_pure_calls::KnownPureCalls;
use super::late_hfa_return_element_folding::LateHfaReturnElementFolding;
use super::method_info_call_folding::MethodInfoCallFolding;
use super::register_value_construction_folding::RegisterValueConstructionFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    AbiLayoutClassifier, DispatchMethodInfo, IInstanceFieldLookup, IMethodReturnTypeLookup,
    INamedMethodResolver, IVirtualDispatchResolver, InterfaceDispatchFacts,
    is_two_register_aggregate,
};
use super::virtual_dispatch_folding_stack_arguments::StackArgumentSite;
use super::virtual_dispatch_folding_type_flow::NarrowedReceiverTable;

type ExprRef = Arc<SemanticExpression>;
type SingleAssignmentsMap = IndexMap<i32, ExprRef>;
type AllAssignmentsMap = IndexMap<i32, Vec<ExprRef>>;

const SYSTEM_OBJECT_ASSEMBLY: &str = "mscorlib.dll";
const SYSTEM_OBJECT_NAMESPACE: &str = "System";
const SYSTEM_OBJECT_NAME: &str = "Object";
const SYSTEM_ARRAY_ASSEMBLY: &str = "mscorlib.dll";
const SYSTEM_ARRAY_NAMESPACE: &str = "System";
const SYSTEM_ARRAY_NAME: &str = "Array";
const METADATA_METHOD_PREFIX: &str = "metadata.method:";

#[derive(Clone, Debug)]
pub struct VirtualDispatchFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 虚/接口分发折叠的运行上下文（C# `sealed partial class VirtualDispatchFolding`）。
pub struct VirtualDispatchFolding {
    pub(crate) context_type: Option<TypeKey>,
    pub(crate) instance_fields: Option<Arc<dyn IInstanceFieldLookup>>,
    pub(crate) register_definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    pub(crate) register_parameters: IndexSet<i32>,
    /// C# `t_abiGaveUp`（5279）：最近一次按寄存器绑定放弃的原因类别。
    pub(crate) abi_gave_up: Option<String>,
    /// C# `t_floatRegisters`（5571）：正在绑定的那次间接调用旁路上的 v0、v1… 现场值。
    pub(crate) float_registers: Arc<[SemanticExpression]>,
    /// C# 静态 `s_narrowedReceivers`（TypeFlow.cs 78）：`call.indirect` 结点
    /// Arc 指针 → 收窄接收者类型。C# 是跨调用的静态弱表；此处随单次
    /// `FoldDirectVirtualCalls` 运行存活（每次类型流后整体替换，见
    /// `narrowed_receiver_of` 的近似说明）。
    pub(crate) narrowed_receivers: NarrowedReceiverTable,
}

const METADATA_TYPE_PREFIX: &str = "metadata.type:";

impl VirtualDispatchFolding {
    pub fn new() -> Self {
        Self {
            context_type: None,
            instance_fields: None,
            register_definitions: IndexMap::new(),
            register_parameters: IndexSet::new(),
            abi_gave_up: None,
            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
            narrowed_receivers: HashMap::default(),
        }
    }

    /// C# `Apply`（50–84）。
    pub fn apply(
        method: SemanticMethod,
        resolver: Option<&dyn IVirtualDispatchResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> VirtualDispatchFoldingResult {
        let Some(resolver) = resolver else {
            return VirtualDispatchFoldingResult { method, folded: 0 };
        };
        let _ = METADATA_TYPE_PREFIX;
        let mut run = VirtualDispatchFolding {
            context_type: Some(method.method.declaring_type.clone()),
            instance_fields: resolver.instance_fields(),
            register_definitions: Self::collect_register_definitions(&method),
            register_parameters: Self::register_value_parameters(&method, abi).unwrap_or_default(),
            abi_gave_up: None,
            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
            narrowed_receivers: HashMap::default(),
        };
        // 接口槽查询（慢路径）的结果会被当 invoke data 读；invoker 的结果就是方法返回值。invoker 要先定名：
        // 同一 (对象, 接口, 槽) 的内联派发折叠时，会把「实参相同的查询」当成它自己的簿记删掉。
        let invokers = run.fold_interface_invokers(method, resolver, abi);
        let core = run.apply_core(invokers.method, resolver, abi);
        VirtualDispatchFoldingResult {
            method: core.method,
            folded: core.folded + invokers.folded,
        }
    }

    /// C# `ApplyCore`（130–217）。子步顺序与 C# 一致；尚未移植的子步是保持
    /// 签名形状的 NOTE 桩（见各桩注释），不改变方法、不计折叠数。
    fn apply_core(
        &mut self,
        mut method: SemanticMethod,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> VirtualDispatchFoldingResult {
        let direct = self.fold_direct_virtual_calls(method, resolver, abi);
        method = direct.method;
        let mut folded = direct.folded;

        // 两个接口方法共用一段 `+vtable; ldp; blr` 时，先按到达槽拆开再收。
        let shared = self.specialize_shared_interface_tails(method, Some(resolver), abi);
        method = shared.method;
        folded += shared.folded;
        // 普通虚调用的同一种尾部合并：各臂从 vtable 取不同的槽、跳进同一个 blr。
        let shared_virtual = self.specialize_shared_virtual_tails(method, resolver, abi);
        method = shared_virtual.method;
        folded += shared_virtual.folded;

        let blocks: HashMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = Self::build_predecessors(&method);
        let assignments = Self::all_assignments(&method);
        let single_assignments = Self::single_assignments_from_all(&assignments);
        let readers = Self::local_readers(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();

        for call_block in &method.blocks {
            if rewritten.contains_key(&call_block.id) {
                continue;
            }
            // 两个规划器都以 `find_indirect_call` 开头；没有间接调用就都不必进。
            if Self::find_indirect_call(call_block).is_none() {
                continue;
            }
            let plan = self
                .try_plan_generic_virtual_dispatch(
                    &method,
                    call_block,
                    &blocks,
                    &predecessors,
                    &single_assignments,
                    &readers,
                    resolver,
                    abi,
                )
                .or_else(|| {
                    self.try_plan_interface_dispatch(
                        &method,
                        call_block,
                        &blocks,
                        &predecessors,
                        &single_assignments,
                        &assignments,
                        &readers,
                        resolver,
                        abi,
                    )
                });
            let Some(plan) = plan else {
                continue;
            };
            if plan.rewrites.keys().any(|id| rewritten.contains_key(id)) {
                continue;
            }
            for (id, block) in plan.rewrites {
                rewritten.insert(id, block);
            }
            folded += 1;
        }

        let current = if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        let current = self.fold_interface_method_pointers(current, resolver);
        let groups = self.fold_delegate_method_groups(current, resolver);
        folded += groups.folded;
        let skipped = self.skip_dead_method_group_dispatch(groups.method);
        folded += skipped.folded;
        let invokers = self.fold_interface_invokers(skipped.method, resolver, abi);
        folded += invokers.folded;
        let leftover = self.skip_remaining_offset_searches(invokers.method, resolver);
        folded += leftover.folded;
        let collapsed = self.collapse_reconverged_interface_searches(leftover.method, resolver);
        folded += collapsed.folded;
        VirtualDispatchFoldingResult {
            method: collapsed.method,
            folded,
        }
    }

    /// C# `FoldDelegateMethodGroups`（6958–7019）。
    fn fold_delegate_method_groups(
        &mut self,
        method: SemanticMethod,
        resolver: &dyn IVirtualDispatchResolver,
    ) -> VirtualDispatchFoldingResult {
        let Some(layout) = resolver.dispatch_layout() else {
            return VirtualDispatchFoldingResult { method, folded: 0 };
        };

        let assignments = Self::all_assignments(&method);
        let single_assignments = Self::single_assignments_from_all(&assignments);
        let interface_name =
            Self::find_fast_path_interface(&method.blocks, &single_assignments, &assignments)
                .map(|named| named.0);

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            let mut reaching: HashMap<i32, ExprRef> = HashMap::default();
            for (index, original) in block.statements.iter().enumerate() {
                // 当前语句始终是 `original`：`statements` 里只保存了 `[..index]` 前缀。
                let next = self.rewrite_delegate_group_statement(
                    original,
                    interface_name.as_deref(),
                    layout,
                    resolver,
                    &method.method.declaring_type,
                    &single_assignments,
                    &assignments,
                    &reaching,
                    &mut folded,
                );
                if next != *original {
                    let out = statements.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..index].iter().cloned());
                        prefix
                    });
                    out.push(next);
                } else if let Some(out) = statements.as_mut() {
                    out.push(original.clone());
                }
                let current = statements.as_ref().map(|out| &out[index]).unwrap_or(original);
                if let SemanticStatementKind::Assign { target, value } = &current.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    reaching.insert(*id, value.clone());
                }
            }
            if let Some(statements) = statements {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if folded == 0 {
            VirtualDispatchFoldingResult { method, folded: 0 }
        } else {
            VirtualDispatchFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    /// C# `FoldInterfaceMethodPointers`（7026–7112）。
    fn fold_interface_method_pointers(
        &mut self,
        method: SemanticMethod,
        resolver: &dyn IVirtualDispatchResolver,
    ) -> SemanticMethod {
        fn is_method_pointer_read(expression: &SemanticExpression) -> Option<i32> {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "load.unknown"
                && arguments.len() == 2
                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                && SemanticConstants::try_int64(&arguments[1]) == Some(8)
            {
                return Some(*id);
            }
            None
        }

        fn visit(
            expression: &SemanticExpression,
            reads: &mut HashSet<i32>,
            others: &mut HashSet<i32>,
        ) {
            if let Some(id) = is_method_pointer_read(expression) {
                reads.insert(id);
                return;
            }
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                others.insert(*id);
            }
            SemanticExpressionWalk::for_each_child(expression, &mut |child| {
                visit(child, &mut *reads, &mut *others);
            });
        }

        let assignments = Self::all_assignments(&method);
        let mut reads: HashSet<i32> = HashSet::default();
        let mut others: HashSet<i32> = HashSet::default();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let target_ref: Option<&SemanticExpression> = match &statement.kind {
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    Some(target.as_ref())
                }
                _ => None,
            };
            SemanticExpressionWalk::for_each_root(statement, &mut |root| {
                let is_target = target_ref.is_some_and(|target| std::ptr::eq(target, root));
                if !is_target {
                    visit(root, &mut reads, &mut others);
                }
            });
        }

        reads.retain(|id| !others.contains(id));
        let single_assignments = Self::single_assignments(&method);
        let mut resolved: HashMap<i32, DispatchMethodInfo> = HashMap::default();
        for id in &reads {
            let Some(values) = assignments.get(id) else {
                continue;
            };
            if values.len() <= 1 {
                continue;
            }
            let Some(receiver_key) = values
                .iter()
                .find(|value| {
                    matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                        && Self::is_interface_resolve_call(value)
                })
                .and_then(|value| match &value.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                        if !arguments.is_empty() =>
                    {
                        Self::receiver_key(&arguments[0])
                    }
                    _ => None,
                })
            else {
                continue;
            };
            let mut visiting: HashSet<i32> = HashSet::from_iter([*id]);
            let Some(target) = Self::try_common_resolve(
                values,
                receiver_key,
                &single_assignments,
                &assignments,
                resolver.dispatch_layout(),
                &mut visiting,
            ) else {
                continue;
            };
            if let Some(info) = resolver.resolve_interface_method_ctx(
                &target.0,
                target.1,
                Some(&method.method.declaring_type),
            ) {
                resolved.insert(*id, self.inflate(info, target.2.as_ref()));
            }
        }

        if resolved.is_empty() {
            return method;
        }

        // 查到的地址没人读了；慢路径 helper 留着会被认成接口调用（结果没人当 invoke data 用的就是 invoker）。
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let removable = |statement: &SemanticStatement| -> bool {
                matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if resolved.contains_key(id)))
            };
            if !block.statements.iter().any(removable) {
                continue;
            }
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| !removable(statement))
                .cloned()
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(kept),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        let kept_method = SemanticReachability::keep_reachable(&method, &rewritten);
        SemanticExpressionMap::map_method(&kept_method, &|expression| {
            if let Some(id) = is_method_pointer_read(&expression)
                && let Some(info) = resolved.get(&id)
            {
                return Self::method_usage_intrinsic(info, &expression.ty, &expression.evidence);
            }
            expression
        })
    }

    /// C# `SkipDeadMethodGroupDispatch`（7119–7204）。
    fn skip_dead_method_group_dispatch(
        &mut self,
        method: SemanticMethod,
    ) -> VirtualDispatchFoldingResult {
        let blocks: HashMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = Self::build_predecessors(&method);
        let single_assignments = Self::single_assignments(&method);
        let readers = Self::local_readers(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;

        for block in &method.blocks {
            let Some((action_id, receiver_key, assign_index)) =
                self.try_find_folded_delegate(block)
            else {
                continue;
            };

            if let Some(same_index) = Self::find_klass_load_index(block, receiver_key)
                && same_index > assign_index
            {
                let Some((same_exit, same_region)) = Self::try_skip_from_klass(
                    block.id,
                    block.id,
                    block.id,
                    action_id,
                    receiver_key,
                    &blocks,
                    &predecessors,
                ) else {
                    continue;
                };
                // 跳过的只能是派发协议：这一段里别的代码、后面还要读的值照样留在跳转之前（见 ArgumentDefinitionsAfterKlassLoad）。
                // C# 传 callIndex=-1（没有调用语句）；Rust 传 usize::MAX 使 Live() 里 `index == call_index` 恒假。
                let Some(same_kept) = Self::argument_definitions_after_klass_load(
                    block,
                    same_index,
                    &same_region,
                    same_exit,
                    usize::MAX,
                    receiver_key,
                    &blocks,
                    &single_assignments,
                    None,
                    &readers,
                    &[],
                ) else {
                    continue;
                };
                let mut prefix: Vec<SemanticStatement> =
                    block.statements[..same_index].iter().cloned().collect();
                prefix.extend(same_kept);
                prefix.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: same_exit,
                    },
                    evidence: block.statements[same_index].evidence.clone(),
                });
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(prefix),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
                folded += 1;
                continue;
            }

            let mut successors = SemanticReachability::successors(block);
            successors.dedup_by(|a, b| a == b);
            let mut distinct_successors: Vec<i32> = Vec::new();
            for successor in successors {
                if !distinct_successors.contains(&successor) {
                    distinct_successors.push(successor);
                }
            }
            if distinct_successors.len() != 1 {
                continue;
            }
            let successor = distinct_successors[0];

            let Some((_klass_id, region, exit)) = (|| {
                let klass_id =
                    Self::follow_trivial_to_klass_load(successor, receiver_key, &blocks)?;
                if klass_id == block.id {
                    return None;
                }
                let (exit, region) = Self::try_skip_from_klass(
                    klass_id,
                    block.id,
                    successor,
                    action_id,
                    receiver_key,
                    &blocks,
                    &predecessors,
                )?;
                // 整块（连同它前面只做拷贝的几块）都绕过去：里面有一句留得住的代码 / 后面还要读的值，就不绕。
                let klass_block = blocks.get(&klass_id)?;
                let kept = Self::argument_definitions_after_klass_load(
                    klass_block,
                    0,
                    &region,
                    exit,
                    usize::MAX,
                    receiver_key,
                    &blocks,
                    &single_assignments,
                    None,
                    &readers,
                    &[],
                )?;
                if !kept.is_empty() {
                    return None;
                }
                Some((klass_id, region, exit))
            })() else {
                continue;
            };
            let _ = region;
            let Some(next) = Self::retarget_terminal_branch(block, successor, exit) else {
                continue;
            };
            rewritten.insert(block.id, next);
            folded += 1;
        }

        if folded == 0 {
            VirtualDispatchFoldingResult { method, folded: 0 }
        } else {
            VirtualDispatchFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    /// C# `TrySkipFromKlass`（7206–7235）。
    fn try_skip_from_klass(
        klass_id: i32,
        expected_entry: i32,
        path_successor: i32,
        action_id: i32,
        receiver_key: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, Vec<i32>>,
    ) -> Option<(i32, HashSet<i32>)> {
        let region = Self::collect_open_slot_region(klass_id, receiver_key, blocks)?;
        let exit = Self::find_unique_exit(&region, blocks)?;
        let exit_block = blocks.get(&exit)?;
        if !Self::block_uses_local(exit_block, action_id)
            || Self::has_side_entry(klass_id, &region, predecessors)
        {
            return None;
        }
        if klass_id != expected_entry {
            let entry = Self::find_external_entry(klass_id, &region, predecessors);
            if entry.is_none()
                || entry.is_some_and(|entry| {
                    entry != expected_entry
                        && !Self::is_on_trivial_path(path_successor, klass_id, entry, blocks)
                })
            {
                return None;
            }
        }
        Some((exit, region))
    }

    /// C# `FindExternalEntry`（6895–6907）。
    fn find_external_entry(
        klass_block_id: i32,
        region: &HashSet<i32>,
        predecessors: &HashMap<i32, Vec<i32>>,
    ) -> Option<i32> {
        let preds = predecessors.get(&klass_block_id)?;
        let mut external: Vec<i32> = Vec::new();
        for pred in preds {
            if !region.contains(pred) && !external.contains(pred) {
                external.push(*pred);
            }
        }
        (external.len() == 1).then(|| external[0])
    }

    /// C# `FollowTrivialToKlassLoad`（7241–7270）。
    fn follow_trivial_to_klass_load(
        start_id: i32,
        receiver_key: i32,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Option<i32> {
        let mut current = start_id;
        let mut seen: HashSet<i32> = HashSet::default();
        while seen.insert(current) {
            let block = blocks.get(&current)?;
            if Self::find_klass_load_index(block, receiver_key).is_some() {
                return Some(current);
            }
            if !Self::is_trivial_goto_block(block) {
                return None;
            }
            let mut successors: Vec<i32> = Vec::new();
            for successor in SemanticReachability::successors(block) {
                if !successors.contains(&successor) {
                    successors.push(successor);
                }
            }
            if successors.len() != 1 {
                return None;
            }
            current = successors[0];
        }
        None
    }

    /// C# `IsOnTrivialPath`（7272–7302）。
    fn is_on_trivial_path(
        start_id: i32,
        klass_id: i32,
        node_id: i32,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> bool {
        let mut current = start_id;
        let mut seen: HashSet<i32> = HashSet::default();
        while seen.insert(current) {
            let Some(block) = blocks.get(&current) else {
                return false;
            };
            if current == node_id {
                return true;
            }
            if current == klass_id || !Self::is_trivial_goto_block(block) {
                return false;
            }
            let mut successors: Vec<i32> = Vec::new();
            for successor in SemanticReachability::successors(block) {
                if !successors.contains(&successor) {
                    successors.push(successor);
                }
            }
            if successors.len() != 1 {
                return false;
            }
            current = successors[0];
        }
        false
    }

    /// C# `IsTrivialGotoBlock`（7304–7308）。
    fn is_trivial_goto_block(block: &SemanticBlock) -> bool {
        !block.statements.is_empty()
            && block.exception_successors.is_empty()
            && matches!(
                block.statements.last().map(|s| &s.kind),
                Some(SemanticStatementKind::Branch { .. })
            )
            && block.statements[..block.statements.len() - 1]
                .iter()
                .all(Self::is_copy_assign)
    }

    /// C# `IsCopyAssign`（7310–7315）。
    fn is_copy_assign(statement: &SemanticStatement) -> bool {
        matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
            if matches!(target.kind, SemanticExpressionKind::Local { .. })
                && matches!(value.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }))
    }

    /// C# `CollectOpenSlotRegion`（7317–7357）。
    fn collect_open_slot_region(
        entry_block_id: i32,
        receiver_id: i32,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Option<HashSet<i32>> {
        let mut region: HashSet<i32> = HashSet::default();
        let mut pending: Vec<i32> = vec![entry_block_id];
        while let Some(current) = pending.pop() {
            if !region.insert(current) {
                continue;
            }
            if region.len() > 48
                || !blocks.get(&current).is_some_and(|block| {
                    Self::is_leftover_region_block(block, current == entry_block_id, receiver_id)
                })
            {
                return None;
            }
            let block = &blocks[&current];
            for successor in SemanticReachability::statement_successors(block) {
                let Some(next) = blocks.get(&successor) else {
                    continue;
                };
                if !Self::is_leftover_slot_computation(next, 0)
                    && Self::find_klass_load_index(next, receiver_id).is_none()
                {
                    continue;
                }
                pending.push(successor);
            }
        }
        (!region.is_empty()).then_some(region)
    }

    /// C# `FindUniqueExit`（7359–7381）。
    fn find_unique_exit(
        region: &HashSet<i32>,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Option<i32> {
        let mut exits: HashSet<i32> = HashSet::default();
        for id in region {
            let Some(block) = blocks.get(id) else {
                continue;
            };
            for successor in SemanticReachability::statement_successors(block) {
                if !region.contains(&successor) {
                    exits.insert(successor);
                }
            }
        }
        (exits.len() == 1).then(|| *exits.iter().next().unwrap())
    }

    /// C# `IsLeftoverRegionBlock`（7383–7392）。
    fn is_leftover_region_block(block: &SemanticBlock, is_entry: bool, receiver_id: i32) -> bool {
        if !is_entry {
            return Self::is_leftover_slot_computation(block, 0);
        }
        Self::find_klass_load_index(block, receiver_id)
            .is_some_and(|index| Self::is_leftover_slot_computation(block, index))
    }

    /// C# `IsLeftoverSlotComputation`（7394–7414）。
    fn is_leftover_slot_computation(block: &SemanticBlock, start: usize) -> bool {
        for statement in block.statements.iter().skip(start) {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && !Self::is_non_slot_effect(value) => {}
                SemanticStatementKind::Branch { .. }
                | SemanticStatementKind::ConditionalBranch { .. } => {}
                SemanticStatementKind::Expression { value }
                    if Self::is_interface_resolve_call(value) => {}
                _ => return false,
            }
        }
        true
    }

    /// C# `IsNonSlotEffect`（7416–7419）。
    fn is_non_slot_effect(value: &SemanticExpression) -> bool {
        matches!(
            value.kind,
            SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
        ) || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.indirect")
    }

    /// C# `TryFindFoldedDelegate`（7428–7458）。
    fn try_find_folded_delegate(&self, block: &SemanticBlock) -> Option<(i32, i32, usize)> {
        let mut found: Option<(i32, i32, usize)> = None;
        for (index, statement) in block.statements.iter().enumerate() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } = &value.kind
            else {
                continue;
            };
            if !self.is_delegate_type(object_type)
                || arguments.len() < 2
                || !Self::is_metadata_usage(&arguments[1])
            {
                continue;
            }
            let Some(key) = Self::receiver_key(&arguments[0]) else {
                continue;
            };
            found = Some((*id, key, index));
        }
        found
    }

    /// C# `RetargetTerminalBranch`（7460–7475）。
    fn retarget_terminal_branch(
        block: &SemanticBlock,
        from: i32,
        to: i32,
    ) -> Option<SemanticBlock> {
        let last = block.statements.last()?;
        let SemanticStatementKind::Branch { target_block } = &last.kind else {
            return None;
        };
        if *target_block != from {
            return None;
        }
        let mut statements: Vec<SemanticStatement> = block.statements.iter().cloned().collect();
        let last_index = statements.len() - 1;
        statements[last_index] = SemanticStatement {
            kind: SemanticStatementKind::Branch { target_block: to },
            evidence: statements[last_index].evidence.clone(),
        };
        Some(SemanticBlock {
            id: block.id,
            statements: Arc::from(statements),
            exception_successors: block.exception_successors.clone(),
        })
    }

    /// C# `BlockUsesLocal`（7477–7478）。
    fn block_uses_local(block: &SemanticBlock, local_id: i32) -> bool {
        block
            .statements
            .iter()
            .any(|statement| Self::statement_uses_local(statement, local_id))
    }

    /// C# `StatementUsesLocal`（7480–7496）。
    fn statement_uses_local(statement: &SemanticStatement, local_id: i32) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::expression_uses_local(value, local_id)
                    || (!matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && Self::expression_uses_local(target, local_id))
            }
            SemanticStatementKind::Expression { value } => {
                Self::expression_uses_local(value, local_id)
            }
            SemanticStatementKind::Return {
                value: Some(value), ..
            } => Self::expression_uses_local(value, local_id),
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                Self::expression_uses_local(condition, local_id)
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|argument| Self::expression_uses_local(argument, local_id)),
            _ => false,
        }
    }

    /// C# `ExpressionUsesLocal`（7498–7530）。
    fn expression_uses_local(expression: &SemanticExpression, local_id: i32) -> bool {
        if matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id) {
            return true;
        }
        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                receiver
                    .as_ref()
                    .is_some_and(|r| Self::expression_uses_local(r, local_id))
                    || arguments
                        .iter()
                        .any(|a| Self::expression_uses_local(a, local_id))
            }
            SemanticExpressionKind::Field { receiver, .. } => receiver
                .as_ref()
                .is_some_and(|r| Self::expression_uses_local(r, local_id)),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::expression_uses_local(left, local_id)
                    || Self::expression_uses_local(right, local_id)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::expression_uses_local(operand, local_id)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|a| Self::expression_uses_local(a, local_id)),
            SemanticExpressionKind::NewObject { arguments, .. } => arguments
                .iter()
                .any(|a| Self::expression_uses_local(a, local_id)),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::expression_uses_local(array, local_id)
                    || Self::expression_uses_local(index, local_id)
                    || second
                        .as_ref()
                        .is_some_and(|s| Self::expression_uses_local(s, local_id))
            }
            _ => false,
        }
    }

    /// C# `RewriteDelegateGroup`（语句版，7532–7584）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_delegate_group_statement(
        &self,
        statement: &SemanticStatement,
        interface_name: Option<&str>,
        layout: InterfaceDispatchFacts,
        resolver: &dyn IVirtualDispatchResolver,
        declaring_type: &TypeKey,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        reaching: &HashMap<i32, ExprRef>,
        folded: &mut i32,
    ) -> SemanticStatement {
        let evidence = statement.evidence.clone();
        let kind = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatementKind::Assign {
                target: target.clone(),
                value: self.rewrite_delegate_group_expr(
                    value,
                    interface_name,
                    layout,
                    resolver,
                    declaring_type,
                    single_assignments,
                    assignments,
                    reaching,
                    folded,
                ),
            },
            SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
                value: self.rewrite_delegate_group_expr(
                    value,
                    interface_name,
                    layout,
                    resolver,
                    declaring_type,
                    single_assignments,
                    assignments,
                    reaching,
                    folded,
                ),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatementKind::Return {
                value: Some(self.rewrite_delegate_group_expr(
                    value,
                    interface_name,
                    layout,
                    resolver,
                    declaring_type,
                    single_assignments,
                    assignments,
                    reaching,
                    folded,
                )),
            },
            _ => return statement.clone(),
        };
        SemanticStatement { kind, evidence }
    }

    /// C# `RewriteDelegateGroup`（表达式版，7586–7666）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_delegate_group_expr(
        &self,
        expression: &Arc<SemanticExpression>,
        interface_name: Option<&str>,
        layout: InterfaceDispatchFacts,
        resolver: &dyn IVirtualDispatchResolver,
        declaring_type: &TypeKey,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        reaching: &HashMap<i32, ExprRef>,
        folded: &mut i32,
    ) -> ExprRef {
        if let Some(folded_group) = self.try_fold_delegate_group(
            expression,
            interface_name,
            layout,
            resolver,
            declaring_type,
            single_assignments,
            assignments,
            reaching,
        ) {
            *folded += 1;
            return folded_group;
        }
        let mut copy = (**expression).clone();
        match &mut copy.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let new_receiver = receiver.as_ref().map(|r| {
                    self.rewrite_delegate_group_expr(
                        r,
                        interface_name,
                        layout,
                        resolver,
                        declaring_type,
                        single_assignments,
                        assignments,
                        reaching,
                        folded,
                    )
                });
                *receiver = new_receiver;
                *arguments = self.rewrite_delegate_group_exprs(
                    arguments,
                    interface_name,
                    layout,
                    resolver,
                    declaring_type,
                    single_assignments,
                    assignments,
                    reaching,
                    folded,
                );
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                *arguments = self.rewrite_delegate_group_exprs(
                    arguments,
                    interface_name,
                    layout,
                    resolver,
                    declaring_type,
                    single_assignments,
                    assignments,
                    reaching,
                    folded,
                );
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                *arguments = self.rewrite_delegate_group_exprs(
                    arguments,
                    interface_name,
                    layout,
                    resolver,
                    declaring_type,
                    single_assignments,
                    assignments,
                    reaching,
                    folded,
                );
            }
            _ => return expression.clone(),
        }
        Arc::new(copy)
    }

    /// C# `RewriteDelegateGroup`（表达式数组版，7668–7700）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_delegate_group_exprs(
        &self,
        expressions: &Arc<[SemanticExpression]>,
        interface_name: Option<&str>,
        layout: InterfaceDispatchFacts,
        resolver: &dyn IVirtualDispatchResolver,
        declaring_type: &TypeKey,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        reaching: &HashMap<i32, ExprRef>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions.clone();
        }
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(expressions.len());
        for expression in expressions.iter() {
            let rewritten = self.rewrite_delegate_group_expr(
                &Arc::new(expression.clone()),
                interface_name,
                layout,
                resolver,
                declaring_type,
                single_assignments,
                assignments,
                reaching,
                folded,
            );
            builder.push((*rewritten).clone());
        }
        Arc::from(builder)
    }

    /// C# `TryFoldDelegateGroup`（7702–7777）。
    #[allow(clippy::too_many_arguments)]
    fn try_fold_delegate_group(
        &self,
        expression: &Arc<SemanticExpression>,
        interface_name: Option<&str>,
        layout: InterfaceDispatchFacts,
        resolver: &dyn IVirtualDispatchResolver,
        declaring_type: &TypeKey,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        reaching: &HashMap<i32, ExprRef>,
    ) -> Option<ExprRef> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !self.is_delegate_type(object_type)
            || !(arguments.len() == 2 || arguments.len() == 3)
            || (arguments.len() == 3 && !Self::is_zero_expr(&arguments[2]))
        {
            return None;
        }
        let method_arg = Arc::new(arguments[1].clone());
        if Self::is_metadata_usage(&method_arg) {
            return (arguments.len() == 3)
                .then(|| Self::with_new_object_arguments(expression, arguments[..2].to_vec()));
        }

        // 虚方法的方法组：codegen 从目标的 klass->vtable[slot] 取出 VirtualInvokeData 里的 MethodInfo*。
        let target = Arc::new(arguments[0].clone());
        if let Some(virtual_slot) =
            Self::try_direct_virtual_slot(&method_arg, &target, layout, single_assignments)
        {
            let declared = Self::boxed_type(&target, single_assignments).or_else(|| {
                Self::receiver_declared_type(
                    &target,
                    declaring_type,
                    single_assignments,
                    self.instance_fields.as_deref(),
                    resolver_named(resolver),
                )
            });
            if let Some(virtual_info) =
                self.resolve_virtual_on_receiver(&target, declared.as_ref(), virtual_slot, resolver)
            {
                let usage = Self::method_usage_intrinsic(
                    &virtual_info,
                    &method_arg.ty,
                    &method_arg.evidence,
                );
                return Some(Self::with_new_object_arguments(
                    expression,
                    vec![arguments[0].clone(), (*usage).clone()],
                ));
            }
        }

        let slot = Self::find_interface_relative_slot(
            &method_arg,
            layout,
            single_assignments,
            assignments,
            reaching,
        )?;
        let resolved_name = Self::find_interface_from_method_arg(
            &method_arg,
            single_assignments,
            assignments,
            reaching,
        )
        .or_else(|| interface_name.map(str::to_string))?;
        let info =
            resolver.resolve_interface_method_ctx(&resolved_name, slot, Some(declaring_type))?;
        let usage = Self::method_usage_intrinsic(&info, &method_arg.ty, &method_arg.evidence);
        Some(Self::with_new_object_arguments(
            expression,
            vec![arguments[0].clone(), (*usage).clone()],
        ))
    }

    /// C# `BoxedType`（7780–7786）。
    /// NOTE(port): `Operation: RuntimeOperation.Box` 无 IR 字段，降级为
    /// `RuntimeOperation::try_parse_intrinsic(name) == Box`（与其它族一致）。
    fn boxed_type(
        target: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> Option<TypeKey> {
        let unwrapped = Self::unwrap(target, assignments);
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &unwrapped.kind else {
            return None;
        };
        if unwrapped.runtime_operation()
            != Some(super::runtime_operations::RuntimeOperation::Box)
            || arguments.is_empty()
        {
            return None;
        }
        Self::type_key_of(&arguments[0]).filter(|key| !key.name.is_empty())
    }

    /// C# `FindInterfaceFromMethodArg`（7788–7810）。
    fn find_interface_from_method_arg(
        expression: &Arc<SemanticExpression>,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        reaching: &HashMap<i32, ExprRef>,
    ) -> Option<String> {
        for candidate in
            Self::reachable_definitions(expression, single_assignments, assignments, reaching, 0)
        {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &candidate.kind
            else {
                continue;
            };
            if name.as_ref() == "call.unknown"
                && arguments.len() >= 2
                && let Some(named) = Self::interface_name_of(
                    &Arc::new(arguments[1].clone()),
                    single_assignments,
                    Some(assignments),
                )
                && !Self::is_delegate_full_name(&named)
            {
                return Some(named);
            }
        }
        None
    }

    /// C# `FindInterfaceRelativeSlot`（7812–7836）。
    fn find_interface_relative_slot(
        expression: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        reaching: &HashMap<i32, ExprRef>,
    ) -> Option<i32> {
        let mut slow: HashSet<i32> = HashSet::default();
        let mut any: HashSet<i32> = HashSet::default();
        Self::collect_interface_slots(
            expression,
            layout,
            single_assignments,
            assignments,
            reaching,
            &mut slow,
            &mut any,
            0,
        );
        if slow.len() == 1 {
            return slow.into_iter().next();
        }
        (any.len() == 1).then(|| any.into_iter().next().unwrap())
    }

    /// C# `CollectInterfaceSlots`（7838–7936）。
    #[allow(clippy::too_many_arguments)]
    fn collect_interface_slots(
        expression: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        reaching: &HashMap<i32, ExprRef>,
        slow_slots: &mut HashSet<i32>,
        slots: &mut HashSet<i32>,
        depth: i32,
    ) {
        if depth > 12 {
            return;
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(reached) = reaching.get(id) {
                    Self::collect_interface_slots(
                        reached,
                        layout,
                        single_assignments,
                        assignments,
                        reaching,
                        slow_slots,
                        slots,
                        depth + 1,
                    );
                } else if let Some(definition) = single_assignments.get(id) {
                    Self::collect_interface_slots(
                        definition,
                        layout,
                        single_assignments,
                        assignments,
                        reaching,
                        slow_slots,
                        slots,
                        depth + 1,
                    );
                } else if let Some(values) = assignments.get(id) {
                    for value in values.clone() {
                        Self::collect_interface_slots(
                            &value,
                            layout,
                            single_assignments,
                            assignments,
                            reaching,
                            slow_slots,
                            slots,
                            depth + 1,
                        );
                    }
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "call.unknown" && arguments.len() >= 3 => {
                if let Some(resolved) = Self::small_constant(&arguments[2])
                    && let Some(named) = Self::interface_name_of(
                        &Arc::new(arguments[1].clone()),
                        single_assignments,
                        Some(assignments),
                    )
                    && !Self::is_delegate_full_name(&named)
                {
                    slow_slots.insert(resolved);
                    slots.insert(resolved);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "load.unknown" | "load.compound" | "load.compound_part"
            ) && !arguments.is_empty() =>
            {
                if let Some(from_address) = Self::find_relative_slot_in_sum(
                    &Arc::new(arguments[0].clone()),
                    layout,
                    single_assignments,
                ) {
                    slots.insert(from_address);
                }
                Self::collect_interface_slots(
                    &Arc::new(arguments[0].clone()),
                    layout,
                    single_assignments,
                    assignments,
                    reaching,
                    slow_slots,
                    slots,
                    depth + 1,
                );
            }
            _ => {
                if let Some(from_sum) =
                    Self::find_relative_slot_in_sum(expression, layout, single_assignments)
                {
                    slots.insert(from_sum);
                }
            }
        }
    }

    /// C# `ReachableDefinitions`（7938–8000）。
    fn reachable_definitions(
        expression: &Arc<SemanticExpression>,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        reaching: &HashMap<i32, ExprRef>,
        depth: i32,
    ) -> Vec<ExprRef> {
        if depth > 10 {
            return Vec::new();
        }
        let mut result: Vec<ExprRef> = vec![expression.clone()];
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(reached) = reaching.get(id) {
                    result.extend(Self::reachable_definitions(
                        reached,
                        single_assignments,
                        assignments,
                        reaching,
                        depth + 1,
                    ));
                } else if let Some(definition) = single_assignments.get(id) {
                    result.extend(Self::reachable_definitions(
                        definition,
                        single_assignments,
                        assignments,
                        reaching,
                        depth + 1,
                    ));
                } else if let Some(values) = assignments.get(id) {
                    for value in values.clone() {
                        result.extend(Self::reachable_definitions(
                            &value,
                            single_assignments,
                            assignments,
                            reaching,
                            depth + 1,
                        ));
                    }
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "load.unknown" | "load.compound" | "load.compound_part"
            ) && !arguments.is_empty() =>
            {
                result.extend(Self::reachable_definitions(
                    &Arc::new(arguments[0].clone()),
                    single_assignments,
                    assignments,
                    reaching,
                    depth + 1,
                ));
            }
            _ => {}
        }
        result
    }

    /// C# `IsDelegateType`（8063–8065）。
    fn is_delegate_type(&self, ty: &TypeKey) -> bool {
        (ty.namespace.as_ref() == "System" && Self::is_delegate_simple_name(&ty.name))
            || self.instance_fields.as_ref().is_some_and(|fields| {
                fields.is_assignable_to(
                    ty,
                    &TypeKey::new("mscorlib.dll", "System", "MulticastDelegate"),
                    None,
                ) == Some(true)
            })
    }

    /// C# `IsZero`（8079–8080）。
    fn is_zero_expr(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0)
    }

    /// C# `MethodUsage(DispatchMethodInfo)`（8082–8088）。
    fn method_usage(info: &DispatchMethodInfo) -> String {
        let ty = &info.method.declaring_type;
        if ty.assembly.is_empty() {
            format!("metadata.method::{}::{}", ty.full_name(), info.name)
        } else {
            format!(
                "metadata.method:{}:{}::{}",
                ty.assembly,
                ty.full_name(),
                info.name
            )
        }
    }

    /// 按 C# `new SemanticExpression.RuntimeIntrinsic(MethodUsage(info), [], ty, evidence)` 构造。
    fn method_usage_intrinsic(
        info: &DispatchMethodInfo,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> ExprRef {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(Self::method_usage(info)),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: ty.clone(),
            evidence: evidence.clone(),
        })
    }

    /// C# `created with { Arguments = .. }`（NewObject 其它字段原样保留）。
    fn with_new_object_arguments(
        created: &SemanticExpression,
        arguments: Vec<SemanticExpression>,
    ) -> ExprRef {
        let mut copy = created.clone();
        if let SemanticExpressionKind::NewObject {
            arguments: copy_arguments,
            ..
        } = &mut copy.kind
        {
            *copy_arguments = Arc::from(arguments);
        }
        Arc::new(copy)
    }

    /// C# `FoldDirectVirtualCalls`（372–451）。
    pub fn fold_direct_virtual_calls(
        &mut self,
        method: SemanticMethod,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> VirtualDispatchFoldingResult {
        let Some(layout) = resolver
            .dispatch_layout()
            .filter(|layout| layout.vtable > 0 && layout.interface_offset_pair_size > 0)
        else {
            return VirtualDispatchFoldingResult { method, folded: 0 };
        };

        // 多条经不同类型测试进入的公共虚调用尾块先按进入边拆开（C# 385）。
        let method = self.split_type_tested_virtual_joins(method, layout, resolver);

        let fields = resolver.instance_fields();
        let (method, narrowed_receivers) = Self::apply_type_flow_with_narrowed(
            method,
            fields.as_deref(),
            Self::hierarchy_layout(resolver),
        );
        self.narrowed_receivers = narrowed_receivers;

        let all_assignments = Self::all_assignments(&method);
        let mut assignments = Self::single_assignments_from_all(&all_assignments);
        Self::add_agreed_multi_assignments(&all_assignments, &mut assignments);
        let clobber_receivers = Self::clobber_local_to_prior_receiver(&method);
        let joined_locals = Self::collect_joined_locals(&method);
        let declaring = method.method.declaring_type.clone();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        let mut site = StackArgumentSite::default();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            let mut changed = false;
            for index in 0..block.statements.len() {
                let original = &block.statements[index];
                let statement = original.clone();
                // 帧上按值传的聚合只在折 call.indirect 时用得上。
                let has_indirect = SemanticExpressionWalk::any_statement(&statement, &mut |node| {
                    matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.indirect")
                });
                let (extras, statement_site): (
                    Vec<SemanticExpression>,
                    Option<&StackArgumentSite>,
                ) = if has_indirect {
                    let extras = self.collect_frame_passed_aggregates(
                        &mut site,
                        &method,
                        Some(block),
                        index,
                        &assignments,
                        abi,
                    );
                    (extras, Some(&site))
                } else {
                    (Vec::new(), None)
                };
                let next = self.rewrite_direct_virtual_statement(
                    &statement,
                    &declaring,
                    layout,
                    &assignments,
                    resolver,
                    abi,
                    &extras,
                    statement_site,
                    &clobber_receivers,
                    &joined_locals,
                    &mut folded,
                );
                if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(value.kind, SemanticExpressionKind::Call { .. })
                {
                    assignments.insert(*id, value.clone());
                }
                if next != *original {
                    let out = statements.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..index].iter().cloned());
                        prefix
                    });
                    out.push(next);
                    changed = true;
                } else if let Some(out) = statements.as_mut() {
                    out.push(original.clone());
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements.unwrap_or_default()),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if folded == 0 {
            VirtualDispatchFoldingResult { method, folded: 0 }
        } else {
            VirtualDispatchFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    /// C# `HierarchyLayout`（1959–1966）：`resolver.InstanceFields is
    /// IStaticFieldLookup` 时取层级表/深度位移，否则 `null`。Rust 经
    /// `IVirtualDispatchResolver::static_fields` 默认方法等价面（trait 对象
    /// 无法向下转型；实现方兼实现静态字段查询时返回自身）。
    fn hierarchy_layout(resolver: &dyn IVirtualDispatchResolver) -> Option<(i64, i64)> {
        // C# `resolver.InstanceFields is IStaticFieldLookup { TypeHierarchyDisplacement, TypeHierarchyDepthDisplacement }`；
        // Rust 经 `static_fields()` 默认方法等价面（实现方返回自身当兼实现静态字段查询时）。
        let statics = resolver.static_fields()?;
        Some((
            statics.type_hierarchy_displacement()?,
            statics.type_hierarchy_depth_displacement()?,
        ))
    }

    /// C# `SplitTypeTestedVirtualJoins`（453–621）。
    fn split_type_tested_virtual_joins(
        &self,
        method: SemanticMethod,
        layout: InterfaceDispatchFacts,
        resolver: &dyn IVirtualDispatchResolver,
    ) -> SemanticMethod {
        if method.blocks.len() < 3
            || method.blocks.iter().any(|block| {
                matches!(
                    block.statements.last().map(|s| &s.kind),
                    Some(SemanticStatementKind::IndirectBranch { .. })
                )
            })
        {
            return method;
        }

        let blocks: HashMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = method.compute_predecessors();
        let mut exception_targets: HashSet<i32> = HashSet::default();
        for block in &method.blocks {
            exception_targets.extend(block.exception_successors.iter().copied());
        }
        let assignments = Self::single_assignments(&method);
        let mut next_block_id = method
            .blocks
            .iter()
            .map(|block| block.id)
            .max()
            .unwrap_or(0)
            + 1;
        let mut next_local_id = Self::next_local_id(&method);
        let declaring = method.method.declaring_type.clone();
        let fields = resolver.instance_fields();

        let mut updated_blocks: HashMap<i32, SemanticBlock> = HashMap::default();
        let mut appended_blocks: Vec<SemanticBlock> = Vec::new();

        for join in &method.blocks {
            let last_kind = join.statements.last().map(|s| &s.kind);
            if exception_targets.contains(&join.id)
                || join.statements.is_empty()
                || join.statements.len() > 8
                || !matches!(
                    last_kind,
                    Some(
                        SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                    )
                )
            {
                continue;
            }
            let Some(incoming) = predecessors.get(&join.id) else {
                continue;
            };
            let mut preds: Vec<i32> = Vec::new();
            for id in incoming {
                if !preds.contains(id) {
                    preds.push(*id);
                }
            }
            if preds.len() < 2 {
                continue;
            }
            if preds
                .iter()
                .any(|pred_id| updated_blocks.contains_key(pred_id))
            {
                continue;
            }

            // 寻找块内无法在声明类型上解出的直接虚表调用。
            let mut target_receiver: Option<ExprRef> = None;
            let mut target_slot = -1;
            'search: for statement in join.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments: call_arguments,
                        ..
                    } = &node.kind
                    else {
                        continue;
                    };
                    if name.as_ref() != "call.indirect" || call_arguments.len() < 2 {
                        continue;
                    }
                    let receiver_arg = &call_arguments[0];
                    if !matches!(
                        receiver_arg.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) {
                        continue;
                    }
                    let Some(slot) = Self::try_direct_virtual_slot(
                        &Arc::new(call_arguments[call_arguments.len() - 1].clone()),
                        &Arc::new(receiver_arg.clone()),
                        layout,
                        &assignments,
                    ) else {
                        continue;
                    };
                    let declared = Self::receiver_declared_type(
                        &Arc::new(receiver_arg.clone()),
                        &declaring,
                        &assignments,
                        fields.as_deref(),
                        resolver_named(resolver),
                    );
                    if self
                        .resolve_virtual_on_receiver(
                            &Arc::new(receiver_arg.clone()),
                            declared.as_ref(),
                            slot,
                            resolver,
                        )
                        .is_some()
                    {
                        continue;
                    }
                    target_receiver = Some(Arc::new(receiver_arg.clone()));
                    target_slot = slot;
                    break 'search;
                }
            }
            let Some(target_receiver) = target_receiver else {
                continue;
            };
            if target_slot < 0 {
                continue;
            }

            let mut tested_types: Vec<TypeKey> = Vec::new();
            let mut ok = true;
            for pred_id in &preds {
                let Some(pred) = blocks.get(pred_id) else {
                    ok = false;
                    break;
                };
                let Some(SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                }) = pred.statements.last().map(|s| &s.kind)
                else {
                    ok = false;
                    break;
                };
                let Some(tested_type) = Self::try_type_tested_edge(
                    condition,
                    *true_block,
                    *false_block,
                    join.id,
                    &target_receiver,
                    &assignments,
                ) else {
                    ok = false;
                    break;
                };
                if resolver
                    .resolve_virtual_method_along_chain(&tested_type, target_slot)
                    .is_none()
                {
                    ok = false;
                    break;
                }
                tested_types.push(tested_type);
            }
            if !ok {
                continue;
            }
            let mut distinct_tested: Vec<TypeKey> = Vec::new();
            for tested in &tested_types {
                if !distinct_tested.contains(tested) {
                    distinct_tested.push(tested.clone());
                }
            }
            if distinct_tested.len() < 2 {
                continue;
            }

            // 保留第一条进入边直连原 join 块，其余进入边各自克隆一份带全新局部编号的 join 尾块。
            let mut defined_inside_join: HashSet<i32> = HashSet::default();
            for statement in join.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    defined_inside_join.insert(*id);
                }
            }

            for pred_id in preds.iter().skip(1) {
                let pred = blocks[pred_id].clone();
                let (branch_true, branch_false, branch_evidence) =
                    match &pred.statements.last().unwrap().kind {
                        SemanticStatementKind::ConditionalBranch {
                            condition: _,
                            true_block,
                            false_block,
                        } => (
                            *true_block,
                            *false_block,
                            pred.statements.last().unwrap().evidence.clone(),
                        ),
                        _ => unreachable!(),
                    };
                let clone_id = next_block_id;
                next_block_id += 1;
                let mut renames: HashMap<i32, i32> = HashMap::default();
                for local_id in &defined_inside_join {
                    renames.insert(*local_id, next_local_id);
                    next_local_id += 1;
                }
                let cloned_statements: Vec<SemanticStatement> = if renames.is_empty() {
                    join.statements.iter().cloned().collect()
                } else {
                    join.statements
                        .iter()
                        .map(|statement| {
                            SemanticExpressionMap::map_statement(statement, &|expr| {
                                if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                                    && let Some(renamed) = renames.get(id)
                                {
                                    let mut local = (*expr).clone();
                                    if let SemanticExpressionKind::Local { id: local_id, .. } =
                                        &mut local.kind
                                    {
                                        *local_id = *renamed;
                                    }
                                    return Arc::new(local);
                                }
                                expr
                            })
                        })
                        .collect()
                };
                appended_blocks.push(SemanticBlock {
                    id: clone_id,
                    statements: Arc::from(cloned_statements),
                    exception_successors: join.exception_successors.clone(),
                });

                let (new_true, new_false) = if branch_true == join.id {
                    (clone_id, branch_false)
                } else {
                    (branch_true, clone_id)
                };
                let mut statements: Vec<SemanticStatement> =
                    pred.statements.iter().cloned().collect();
                let last_index = statements.len() - 1;
                statements[last_index] = SemanticStatement {
                    kind: SemanticStatementKind::ConditionalBranch {
                        condition: match &pred.statements[last_index].kind {
                            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                                condition.clone()
                            }
                            _ => unreachable!(),
                        },
                        true_block: new_true,
                        false_block: new_false,
                    },
                    evidence: branch_evidence,
                };
                updated_blocks.insert(
                    pred.id,
                    SemanticBlock {
                        id: pred.id,
                        statements: Arc::from(statements),
                        exception_successors: pred.exception_successors.clone(),
                    },
                );
            }
        }

        if appended_blocks.is_empty() {
            return method;
        }

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(&method, true);
        for block in &method.blocks {
            result.add_block(
                updated_blocks
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone()),
            );
        }
        for added in appended_blocks {
            result.add_block(added);
        }
        result
    }

    /// C# `TryTypeTestedEdge`（623–713）。
    /// NOTE(port): IsInst 分支的 `Operation: RuntimeOperation.IsInst` 无 IR 字段，
    /// 降级为 `RuntimeOperation::try_parse_intrinsic`（名字 `il2cpp.isinst`）。
    fn try_type_tested_edge(
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        target_block_id: i32,
        receiver: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> Option<TypeKey> {
        let is_true_edge = true_block == target_block_id && false_block != target_block_id;
        let is_false_edge = false_block == target_block_id && true_block != target_block_id;
        if !is_true_edge && !is_false_edge {
            return None;
        }

        let mut cond = condition.clone();
        let mut expect_non_null = is_true_edge;
        while let SemanticExpressionKind::Unary { operator, operand } = &cond.kind
            && operator.as_ref() == "!"
        {
            cond = operand.clone();
            expect_non_null = !expect_non_null;
        }

        let mut tested_expr: Option<ExprRef> = None;
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &cond.kind
            && matches!(operator.as_ref(), "!=" | "==")
        {
            let cmp_non_null = operator.as_ref() == "!=";
            if Self::is_null_or_zero(right) {
                tested_expr = Some(left.clone());
                expect_non_null = if expect_non_null {
                    cmp_non_null
                } else {
                    !cmp_non_null
                };
            } else if Self::is_null_or_zero(left) {
                tested_expr = Some(right.clone());
                expect_non_null = if expect_non_null {
                    cmp_non_null
                } else {
                    !cmp_non_null
                };
            }
        } else {
            tested_expr = Some(cond.clone());
        }

        if !expect_non_null {
            return None;
        }
        let tested_expr = tested_expr?;
        let resolved = Self::unwrap(&tested_expr, assignments);

        if let SemanticExpressionKind::Unary { operator, operand } = &resolved.kind
            && operator.as_ref() == "as"
            && let TypeConstraint::ManagedReference {
                ty: Some(as_type), ..
            } = &resolved.ty
            && !as_type.name.is_empty()
            && Self::same_tested_receiver(operand, receiver, assignments)
        {
            return Some(as_type.clone());
        }

        if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &resolved.kind
            && resolved.runtime_operation()
                == Some(super::runtime_operations::RuntimeOperation::IsInst)
            && arguments.len() >= 2
            && Self::same_tested_receiver(&Arc::new(arguments[0].clone()), receiver, assignments)
            && let Some(inst_type) =
                Self::type_key_of(&Self::unwrap(&Arc::new(arguments[1].clone()), assignments))
                    .filter(|key| !key.name.is_empty())
        {
            return Some(inst_type);
        }

        None
    }

    /// `TryTypeTestedEdge` 内的局部 `IsNullOrZero`（699–701）。
    fn is_null_or_zero(expression: &Arc<SemanticExpression>) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0)
    }

    /// `TryTypeTestedEdge` 内的局部 `SameReceiver`（703–711）——与主文件
    /// `SameReceiver`（2709）不同：只比局部/形参 id，其余解引用后结构等价。
    fn same_tested_receiver(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => SemanticDefinitions::structurally_equal(
                &Self::unwrap(left, assignments),
                &Self::unwrap(right, assignments),
            ),
        }
    }

    /// C# `AddAgreedMultiAssignments`（4377–4440）。
    fn add_agreed_multi_assignments(
        all: &AllAssignmentsMap,
        assignments: &mut SingleAssignmentsMap,
    ) {
        for _round in 0..3 {
            let mut changed = false;
            for (id, values) in all {
                if values.len() < 2 || assignments.contains_key(id) {
                    continue;
                }
                let mut agree = true;
                for other in &values[1..] {
                    agree = Self::same_resolved(&values[0], other, assignments, 0);
                    if !agree {
                        break;
                    }
                }
                if agree {
                    assignments.insert(*id, values[0].clone());
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // 结构不完全相同、但每条路径都是同一种返回类型的调用时，汇合局部仍按这个类型查 vtable。
        for (id, values) in all {
            if values.len() < 2 || assignments.contains_key(id) {
                continue;
            }
            let mut agreed_type: Option<TypeKey> = None;
            let mut same_type = true;
            for value in values {
                let Some(typed) = Self::type_key_of(&Self::unwrap(value, assignments)) else {
                    same_type = false;
                    break;
                };
                if let Some(seen) = &agreed_type
                    && !TypeKey::same_definition(seen, &typed)
                {
                    same_type = false;
                    break;
                }
                agreed_type = Some(typed);
            }
            if same_type && agreed_type.is_some() {
                assignments.insert(*id, values[0].clone());
            }
        }
    }

    /// C# `SameResolved`（4505–4584）。
    fn same_resolved(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
        depth: i32,
    ) -> bool {
        if depth > 6 {
            return false;
        }
        if let (
            SemanticExpressionKind::Local { id: left_id, .. },
            SemanticExpressionKind::Local { id: right_id, .. },
        ) = (&left.kind, &right.kind)
            && left_id == right_id
        {
            return true;
        }
        let left = Self::unwrap(left, assignments);
        let right = Self::unwrap(right, assignments);
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => {
                a == b
                    || (assignments.get(a).is_some_and(|left_def| {
                        assignments.get(b).is_some_and(|right_def| {
                            Self::same_resolved(left_def, right_def, assignments, depth + 1)
                        })
                    }))
            }
            (
                SemanticExpressionKind::Call {
                    display_name: a_name,
                    method: a_method,
                    receiver: a_receiver,
                    arguments: a_arguments,
                    ..
                },
                SemanticExpressionKind::Call {
                    display_name: b_name,
                    method: b_method,
                    receiver: b_receiver,
                    arguments: b_arguments,
                    ..
                },
            ) => {
                a_name == b_name
                    && match (a_method, b_method) {
                        (None, None) => true,
                        (Some(lm), Some(rm)) => {
                            lm.name == rm.name
                                && TypeKey::same_definition(&lm.declaring_type, &rm.declaring_type)
                        }
                        _ => false,
                    }
                    && Self::same_maybe_resolved(a_receiver, b_receiver, assignments, depth)
                    && a_arguments.len() == b_arguments.len()
                    && a_arguments.iter().zip(b_arguments.iter()).all(|(x, y)| {
                        Self::same_resolved(
                            &Arc::new(x.clone()),
                            &Arc::new(y.clone()),
                            assignments,
                            depth + 1,
                        )
                    })
            }
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    receiver: a_receiver,
                    is_static: a_static,
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    receiver: b_receiver,
                    is_static: b_static,
                },
            ) => {
                a_key == b_key
                    && a_static == b_static
                    && Self::same_maybe_resolved(a_receiver, b_receiver, assignments, depth)
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: a_name,
                    arguments: a_arguments,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: b_name,
                    arguments: b_arguments,
                    ..
                },
            ) => {
                a_name == b_name
                    && a_arguments.len() == b_arguments.len()
                    && a_arguments.iter().zip(b_arguments.iter()).all(|(x, y)| {
                        Self::same_resolved(
                            &Arc::new(x.clone()),
                            &Arc::new(y.clone()),
                            assignments,
                            depth + 1,
                        )
                    })
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: a_array,
                    index: a_index,
                    second: a_second,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: b_array,
                    index: b_index,
                    second: b_second,
                    ..
                },
            ) => {
                Self::same_resolved(a_array, b_array, assignments, depth + 1)
                    && Self::same_resolved(a_index, b_index, assignments, depth + 1)
                    && Self::same_maybe_resolved(a_second, b_second, assignments, depth)
            }
            _ => false,
        }
    }

    fn same_maybe_resolved(
        left: &Option<Arc<SemanticExpression>>,
        right: &Option<Arc<SemanticExpression>>,
        assignments: &SingleAssignmentsMap,
        depth: i32,
    ) -> bool {
        match (left, right) {
            (None, None) => true,
            (Some(a), Some(b)) => Self::same_resolved(a, b, assignments, depth + 1),
            _ => false,
        }
    }

    /// C# `CollectJoinedLocals`（4446–4485）。
    fn collect_joined_locals(method: &SemanticMethod) -> HashMap<i32, ExprRef> {
        let mut claims: HashMap<i32, ExprRef> = HashMap::default();
        let mut ambiguous: HashSet<i32> = HashSet::default();
        let mut copies: HashMap<i32, i32> = HashMap::default();
        let mut pending: Vec<(ExprRef, ExprRef)> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            if !matches!(target.kind, SemanticExpressionKind::Local { .. })
                || !matches!(value.kind, SemanticExpressionKind::Local { .. })
            {
                continue;
            }
            let SemanticExpressionKind::Local { id: phi_id, .. } = &target.kind else {
                unreachable!()
            };
            *copies.entry(*phi_id).or_insert(0) += 1;
            pending.push((target.clone(), value.clone()));
        }

        for (phi, source) in pending {
            let SemanticExpressionKind::Local { id: phi_id, .. } = &phi.kind else {
                unreachable!()
            };
            let SemanticExpressionKind::Local { id: source_id, .. } = &source.kind else {
                unreachable!()
            };
            if copies.get(phi_id).copied().unwrap_or(0) < 2 || ambiguous.contains(source_id) {
                continue;
            }
            if let Some(existing) = claims.get(source_id)
                && let SemanticExpressionKind::Local {
                    id: existing_id, ..
                } = &existing.kind
                && existing_id != phi_id
            {
                claims.remove(source_id);
                ambiguous.insert(*source_id);
                continue;
            }
            claims.insert(*source_id, phi);
        }
        claims
    }

    /// C# `PreferJoinedReceiver`（4490–4503）。
    fn prefer_joined_receiver(
        receiver: &Arc<SemanticExpression>,
        arguments: &[SemanticExpression],
        joined_locals: &HashMap<i32, ExprRef>,
    ) -> ExprRef {
        if let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            && let Some(phi) = joined_locals.get(id)
            && let SemanticExpressionKind::Local { id: phi_id, .. } = &phi.kind
            && arguments.iter().any(|argument| {
                matches!(&argument.kind, SemanticExpressionKind::Local { id: arg_id, .. } if arg_id == phi_id)
            })
        {
            return phi.clone();
        }
        receiver.clone()
    }

    /// C# `ClobberLocalToPriorReceiver`（1733–1760）。
    fn clobber_local_to_prior_receiver(method: &SemanticMethod) -> HashMap<i32, ExprRef> {
        let mut map: HashMap<i32, ExprRef> = HashMap::default();
        for block in &method.blocks {
            let mut last_receiver: Option<ExprRef> = None;
            for statement in block.statements.iter() {
                if let Some(receiver) =
                    Self::try_statement_call(statement).and_then(|call| match &call.kind {
                        SemanticExpressionKind::Call {
                            receiver: Some(receiver),
                            ..
                        } => Some(receiver.clone()),
                        _ => None,
                    })
                {
                    last_receiver = Some(receiver);
                }
                if let (Some(last_receiver), SemanticStatementKind::Assign { target, value }) =
                    (&last_receiver, &statement.kind)
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let SemanticExpressionKind::Unknown { reason, .. } = &value.kind
                    && Self::is_caller_saved_x0(reason)
                {
                    map.insert(*id, last_receiver.clone());
                }
            }
        }
        map
    }

    /// C# `TryStatementCall`（1762–1768）。
    fn try_statement_call(statement: &SemanticStatement) -> Option<ExprRef> {
        let value = match &statement.kind {
            SemanticStatementKind::Assign { value, .. }
            | SemanticStatementKind::Expression { value } => value,
            _ => return None,
        };
        matches!(value.kind, SemanticExpressionKind::Call { .. }).then(|| value.clone())
    }

    /// C# `IsCallerSavedX0`（1770–1787）。
    fn is_caller_saved_x0(reason: &str) -> bool {
        const PREFIX: &str = "调用破坏了 caller-saved 寄存器";
        let Some(rest) = reason.strip_prefix(PREFIX) else {
            return false;
        };
        let name = rest.trim();
        let name = match name.find('#') {
            Some(hash) => &name[..hash],
            None => name,
        }
        .trim();
        matches!(name, "x0" | "w0")
    }

    /// C# `RewriteDirectVirtual`（语句版，715–761）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_direct_virtual_statement(
        &mut self,
        statement: &SemanticStatement,
        declaring: &TypeKey,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
        stack_site: Option<&StackArgumentSite>,
        clobber_receivers: &HashMap<i32, ExprRef>,
        joined_locals: &HashMap<i32, ExprRef>,
        folded: &mut i32,
    ) -> SemanticStatement {
        let evidence = statement.evidence.clone();
        let kind = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatementKind::Assign {
                target: target.clone(),
                value: self.rewrite_direct_virtual_expr(
                    value,
                    declaring,
                    layout,
                    assignments,
                    resolver,
                    abi,
                    extras,
                    stack_site,
                    clobber_receivers,
                    joined_locals,
                    folded,
                ),
            },
            SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
                value: self.rewrite_direct_virtual_expr(
                    value,
                    declaring,
                    layout,
                    assignments,
                    resolver,
                    abi,
                    extras,
                    stack_site,
                    clobber_receivers,
                    joined_locals,
                    folded,
                ),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatementKind::Return {
                value: Some(self.rewrite_direct_virtual_expr(
                    value,
                    declaring,
                    layout,
                    assignments,
                    resolver,
                    abi,
                    extras,
                    stack_site,
                    clobber_receivers,
                    joined_locals,
                    folded,
                )),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatementKind::Throw {
                value: self.rewrite_direct_virtual_expr(
                    value,
                    declaring,
                    layout,
                    assignments,
                    resolver,
                    abi,
                    extras,
                    stack_site,
                    clobber_receivers,
                    joined_locals,
                    folded,
                ),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatementKind::ConditionalBranch {
                condition: self.rewrite_direct_virtual_expr(
                    condition,
                    declaring,
                    layout,
                    assignments,
                    resolver,
                    abi,
                    extras,
                    stack_site,
                    clobber_receivers,
                    joined_locals,
                    folded,
                ),
                true_block: *true_block,
                false_block: *false_block,
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: self.rewrite_direct_virtual_exprs(
                    arguments,
                    declaring,
                    layout,
                    assignments,
                    resolver,
                    abi,
                    extras,
                    stack_site,
                    clobber_receivers,
                    joined_locals,
                    folded,
                ),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            },
            _ => return statement.clone(),
        };
        SemanticStatement { kind, evidence }
    }

    /// C# `RewriteDirectVirtual`（表达式数组版，763–788）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_direct_virtual_exprs(
        &mut self,
        expressions: &[SemanticExpression],
        declaring: &TypeKey,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
        stack_site: Option<&StackArgumentSite>,
        clobber_receivers: &HashMap<i32, ExprRef>,
        joined_locals: &HashMap<i32, ExprRef>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::<SemanticExpression>::new());
        }
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(expressions.len());
        for expression in expressions {
            let rewritten = self.rewrite_direct_virtual_expr(
                &Arc::new(expression.clone()),
                declaring,
                layout,
                assignments,
                resolver,
                abi,
                extras,
                stack_site,
                clobber_receivers,
                joined_locals,
                folded,
            );
            builder.push((*rewritten).clone());
        }
        Arc::from(builder)
    }

    /// C# `RewriteDirectVirtual`（表达式版，790–901）。C# 884–890 把窄化接收者
    /// 按结点身份搬到改写后的副本上（`s_narrowedReceivers`）；Rust 按 Arc 指针
    /// 搬运（见下方拷贝回写，近似见 `narrowed_receiver_of`）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_direct_virtual_expr(
        &mut self,
        expression: &ExprRef,
        declaring: &TypeKey,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
        stack_site: Option<&StackArgumentSite>,
        clobber_receivers: &HashMap<i32, ExprRef>,
        joined_locals: &HashMap<i32, ExprRef>,
        folded: &mut i32,
    ) -> ExprRef {
        macro_rules! rec {
            ($child:expr) => {
                self.rewrite_direct_virtual_expr(
                    $child,
                    declaring,
                    layout,
                    assignments,
                    resolver,
                    abi,
                    extras,
                    stack_site,
                    clobber_receivers,
                    joined_locals,
                    folded,
                )
            };
        }
        macro_rules! rec_list {
            ($children:expr) => {
                self.rewrite_direct_virtual_exprs(
                    $children,
                    declaring,
                    layout,
                    assignments,
                    resolver,
                    abi,
                    extras,
                    stack_site,
                    clobber_receivers,
                    joined_locals,
                    folded,
                )
            };
        }
        let new_kind: Option<SemanticExpressionKind> = match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let mut copy = expression.kind.clone();
                if let SemanticExpressionKind::Call {
                    receiver: copy_receiver,
                    arguments: copy_arguments,
                    ..
                } = &mut copy
                {
                    *copy_receiver = receiver.as_ref().map(|nested| rec!(nested));
                    *copy_arguments = rec_list!(arguments);
                }
                Some(copy)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let mut copy = expression.kind.clone();
                if let SemanticExpressionKind::Field {
                    receiver: copy_receiver,
                    ..
                } = &mut copy
                {
                    *copy_receiver = Some(rec!(receiver));
                }
                Some(copy)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let mut copy = expression.kind.clone();
                if let SemanticExpressionKind::Binary {
                    left: copy_left,
                    right: copy_right,
                    ..
                } = &mut copy
                {
                    *copy_left = rec!(left);
                    *copy_right = rec!(right);
                }
                Some(copy)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut copy = expression.kind.clone();
                if let SemanticExpressionKind::Unary {
                    operand: copy_operand,
                    ..
                } = &mut copy
                {
                    *copy_operand = rec!(operand);
                }
                Some(copy)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut copy = expression.kind.clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: copy_arguments,
                    ..
                } = &mut copy
                {
                    *copy_arguments = rec_list!(arguments);
                }
                Some(copy)
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                let mut copy = expression.kind.clone();
                if let SemanticExpressionKind::NewArray {
                    length: copy_length,
                    extra_lengths: copy_extra,
                    elements: copy_elements,
                    ..
                } = &mut copy
                {
                    *copy_length = rec!(length);
                    *copy_extra = rec_list!(extra_lengths);
                    *copy_elements = rec_list!(elements);
                }
                Some(copy)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let mut copy = expression.kind.clone();
                if let SemanticExpressionKind::ArrayElement {
                    array: copy_array,
                    index: copy_index,
                    second: copy_second,
                    ..
                } = &mut copy
                {
                    *copy_array = rec!(array);
                    *copy_index = rec!(index);
                    *copy_second = second.as_ref().map(|trailing| rec!(trailing));
                }
                Some(copy)
            }
            SemanticExpressionKind::Lambda { body, .. } => {
                let mut copy = expression.kind.clone();
                if let SemanticExpressionKind::Lambda {
                    body: copy_body, ..
                } = &mut copy
                {
                    *copy_body = self.rewrite_lambda_body(
                        body,
                        declaring,
                        layout,
                        assignments,
                        resolver,
                        abi,
                        extras,
                        clobber_receivers,
                        joined_locals,
                        folded,
                    );
                }
                Some(copy)
            }
            SemanticExpressionKind::Await { expression: inner } => {
                let mut copy = expression.kind.clone();
                if let SemanticExpressionKind::Await {
                    expression: copy_inner,
                } = &mut copy
                {
                    *copy_inner = rec!(inner);
                }
                Some(copy)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut copy = expression.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: copy_arguments,
                    ..
                } = &mut copy
                {
                    *copy_arguments = rec_list!(arguments);
                }
                Some(copy)
            }
            _ => None,
        };
        let rewritten = match new_kind {
            Some(kind) => Arc::new(SemanticExpression {
                kind,
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            None => expression.clone(),
        };

        // 实参改写会造出新的调用结点：类型流按结点记下的形参接收者收窄跟着它走
        // （C# 884–890：original 非空、与 copy 非同一对象时 AddOrUpdate(copy, …)）。
        if matches!(
            expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) && matches!(
            rewritten.kind,
            SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) && !Arc::ptr_eq(expression, &rewritten)
            && let Some(narrowed) = self.narrowed_receiver_of(expression)
        {
            self.narrowed_receivers.insert(
                Arc::as_ptr(&rewritten) as usize,
                (rewritten.clone(), narrowed),
            );
        }

        if matches!(&rewritten.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.indirect")
            && let Some(folded_call) = self.try_fold_direct_virtual_call(
                &rewritten,
                declaring,
                layout,
                assignments,
                resolver,
                abi,
                extras,
                stack_site,
                clobber_receivers,
                joined_locals,
            )
        {
            *folded += 1;
            return folded_call;
        }
        rewritten
    }

    /// C# `RewriteLambdaBody`（904–927）：lambda 体有自己的帧，外层栈实参表在里面不算数。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_lambda_body(
        &mut self,
        body: &[SemanticStatement],
        declaring: &TypeKey,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
        clobber_receivers: &HashMap<i32, ExprRef>,
        joined_locals: &HashMap<i32, ExprRef>,
        folded: &mut i32,
    ) -> Arc<[SemanticStatement]> {
        self.rewrite_direct_virtual_body(
            body,
            declaring,
            layout,
            assignments,
            resolver,
            abi,
            extras,
            None,
            clobber_receivers,
            joined_locals,
            folded,
        )
    }

    /// C# `RewriteDirectVirtualBody`（929–954）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_direct_virtual_body(
        &mut self,
        body: &[SemanticStatement],
        declaring: &TypeKey,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
        stack_site: Option<&StackArgumentSite>,
        clobber_receivers: &HashMap<i32, ExprRef>,
        joined_locals: &HashMap<i32, ExprRef>,
        folded: &mut i32,
    ) -> Arc<[SemanticStatement]> {
        if body.is_empty() {
            return Arc::from(Vec::<SemanticStatement>::new());
        }
        let mut builder: Vec<SemanticStatement> = Vec::with_capacity(body.len());
        for statement in body {
            builder.push(self.rewrite_direct_virtual_statement(
                statement,
                declaring,
                layout,
                assignments,
                resolver,
                abi,
                extras,
                stack_site,
                clobber_receivers,
                joined_locals,
                folded,
            ));
        }
        Arc::from(builder)
    }

    /// C# `TryFoldDirectVirtualCall`（956–1070）。
    /// NOTE(port): `MethodInfoCallFolding.IsInvokerProtocolCall(call, assignments,
    /// resolver.InstanceFields as IStaticFieldLookup)` 的 lookup 参数无 Rust 等价
    /// （`IInstanceFieldLookup` 不继承 `IStaticFieldLookup`，见 `hierarchy_layout`）；
    /// 传 `None`（静态字段查不到时保守）。
    #[allow(clippy::too_many_arguments)]
    fn try_fold_direct_virtual_call(
        &mut self,
        call: &ExprRef,
        declaring: &TypeKey,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
        stack_site: Option<&StackArgumentSite>,
        clobber_receivers: &HashMap<i32, ExprRef>,
        joined_locals: &HashMap<i32, ExprRef>,
    ) -> Option<ExprRef> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: call_arguments,
            structure_return: call_structure_return,
            ..
        } = &call.kind
        else {
            return None;
        };
        if call_arguments.len() < 2 {
            return None;
        }
        let receiver_arg = Arc::new(call_arguments[0].clone());
        if Self::is_metadata_usage(&receiver_arg) {
            return None;
        }
        let target_arg = Arc::new(call_arguments[call_arguments.len() - 1].clone());

        if MethodInfoCallFolding::is_invoker_protocol_call_in(call, assignments, None) {
            return None;
        }
        if Self::is_interface_lookup_invoke_target(&target_arg, assignments) {
            return None;
        }

        let fields = resolver.instance_fields();
        let make_call = |info: &DispatchMethodInfo,
                         receiver: ExprRef,
                         user_arguments: Arc<[SemanticExpression]>,
                         run: &Self|
         -> ExprRef {
            let ty = info.return_type.clone().unwrap_or_else(|| call.ty.clone());
            let structure_return = IndirectResultAbi::admit(
                info.return_type.as_ref(),
                call_structure_return.clone(),
                abi,
            );
            let _ = run;
            Self::named_call(
                info,
                Some(receiver),
                user_arguments,
                CallDispatch::Virtual,
                ty,
                &call.evidence,
                structure_return,
            )
        };

        if let Some(slot) =
            Self::try_direct_virtual_slot(&target_arg, &receiver_arg, layout, assignments)
        {
            let declared = Self::receiver_declared_type(
                &receiver_arg,
                declaring,
                assignments,
                fields.as_deref(),
                resolver_named(resolver),
            );
            if let Some(info) =
                self.resolve_virtual_on_receiver(&receiver_arg, declared.as_ref(), slot, resolver)
                && !Self::is_leftover_array_this(&receiver_arg, &info.method.declaring_type)
                && let Some(user_arguments) = self.try_extract_user_arguments(
                    call,
                    &info,
                    assignments,
                    abi,
                    extras,
                    stack_site,
                )
            {
                return Some(make_call(&info, receiver_arg.clone(), user_arguments, self));
            }
        }

        // 密封类的 `x is T` 成功之后 klass(x) 已知就是 T：直接从 T 的 TypeInfo 上取 vtable 槽。
        let slot_read = Self::unwrap(
            &Self::unwrap_invoke_data_half(&target_arg, assignments),
            assignments,
        );
        if let Some((basis, offset)) = Self::try_memory_offset(&slot_read, assignments)
            && let Some(literal_type) = Self::type_key_of(&Self::unwrap(&basis, assignments))
                .filter(|key| !key.name.is_empty())
            && matches!(&Self::unwrap(&basis, assignments).kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("metadata.type:"))
            && let Some(literal_slot) = Self::vtable_slot(offset, layout)
            && let Some(literal_info) =
                resolver.resolve_virtual_method_along_chain(&literal_type, literal_slot)
            && let Some(literal_arguments) = self.try_extract_user_arguments(
                call,
                &literal_info,
                assignments,
                abi,
                extras,
                stack_site,
            )
        {
            return Some(make_call(
                &literal_info,
                receiver_arg.clone(),
                literal_arguments,
                self,
            ));
        }

        // 接收者在类型测试的成功边上：静态类型的链上没有这个槽，按收窄的类型定槽，
        // 接收者写成 `(T)x`（C# 1044–1062；`NarrowedReceiverOf` 见下）。
        if let Some(narrowed_slot) =
            Self::try_direct_virtual_slot(&target_arg, &receiver_arg, layout, assignments)
            && matches!(
                receiver_arg.kind,
                SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. }
            )
            && let Some(narrowed_type) = self.narrowed_receiver_of(call)
            && let Some(narrowed_info) =
                resolver.resolve_virtual_method_along_chain(&narrowed_type, narrowed_slot)
            && let Some(narrowed_arguments) = self.try_extract_user_arguments(
                call,
                &narrowed_info,
                assignments,
                abi,
                extras,
                stack_site,
            )
        {
            let converted = TypeConstraint::ManagedReference {
                ty: Some(narrowed_type),
                evidence: receiver_arg.evidence.clone(),
            };
            let cast_receiver = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: receiver_arg.clone(),
                },
                ty: converted,
                evidence: receiver_arg.evidence.clone(),
            });
            return Some(make_call(
                &narrowed_info,
                cast_receiver,
                narrowed_arguments,
                self,
            ));
        }

        self.try_fold_with_displaced_receiver(
            call,
            declaring,
            layout,
            assignments,
            resolver,
            abi,
            extras,
            stack_site,
            clobber_receivers,
            joined_locals,
        )
        .or_else(|| {
            self.try_fold_with_unique_typed_receiver(
                call,
                declaring,
                layout,
                assignments,
                resolver,
                abi,
                extras,
                stack_site,
                clobber_receivers,
                joined_locals,
            )
        })
        .or_else(|| {
            self.try_fold_selected_virtual_slots(
                call,
                declaring,
                layout,
                assignments,
                resolver,
                abi,
                extras,
                stack_site,
                joined_locals,
            )
        })
    }

    /// C# `NarrowedReceiverOf`（TypeFlow.cs 80–81）：读静态
    /// `ConditionalWeakTable<RuntimeIntrinsic, NarrowedReceiver>`（按结点对象
    /// 身份），取不到返回 `null`。
    /// Rust 等价：查实例字段 `narrowed_receivers`，键 =
    /// `Arc::as_ptr(call) as usize`，命中后以 `Arc::ptr_eq` 复核被钉住的
    /// 原 `Arc`（防指针回收复用误命中）。近似（见类型流文件头）：
    /// - 表随单次 `VirtualDispatchFolding` 运行存活、每次类型流整体替换，
    ///   不像 C# 弱表那样随结点回收（范围更窄，不残留到后续调用）；
    /// - 生活在 `Arc<[SemanticExpression]>` 切片元素里的 intrinsic 无稳定
    ///   `Arc` 身份（类型流与本文件改写都经临时 `Arc::new(clone)`），其收窄
    ///   记不下也搬不了；语句根部及 `Arc<SemanticExpression>` 子字段下的
    ///   `call.indirect` 保留真实身份，可命中。
    fn narrowed_receiver_of(&self, call: &Arc<SemanticExpression>) -> Option<TypeKey> {
        self.narrowed_receivers
            .get(&(Arc::as_ptr(call) as usize))
            .filter(|(pinned, _)| Arc::ptr_eq(pinned, call))
            .map(|(_, narrowed_type)| narrowed_type.clone())
    }

    /// C# `TryFoldWithUniqueTypedReceiver`（1079–1202）。
    #[allow(clippy::too_many_arguments)]
    fn try_fold_with_unique_typed_receiver(
        &mut self,
        call: &ExprRef,
        declaring: &TypeKey,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
        stack_site: Option<&StackArgumentSite>,
        clobber_receivers: &HashMap<i32, ExprRef>,
        joined_locals: &HashMap<i32, ExprRef>,
    ) -> Option<ExprRef> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: call_arguments,
            structure_return: call_structure_return,
            ..
        } = &call.kind
        else {
            return None;
        };
        let slot = Self::try_vtable_slot_from_arguments(call_arguments, layout, assignments)?;
        let fields = resolver.instance_fields();

        let mut receiver: Option<ExprRef> = None;
        let mut info: Option<DispatchMethodInfo> = None;

        if let Some(klass_object) = Self::recover_klass_object(
            Self::try_klass_object_from_arguments(call_arguments, layout, assignments).as_ref(),
            assignments,
            clobber_receivers,
        ) {
            let joined = Self::prefer_joined_receiver(&klass_object, call_arguments, joined_locals);
            let joined_is_phi_arg = matches!(&joined.kind, SemanticExpressionKind::Local { id: phi_id, .. }
                if call_arguments.iter().any(|argument| matches!(&argument.kind, SemanticExpressionKind::Local { id: arg_id, .. } if arg_id == phi_id)));
            if joined_is_phi_arg {
                let object_type = Self::receiver_declared_type(
                    &joined,
                    declaring,
                    assignments,
                    fields.as_deref(),
                    resolver_named(resolver),
                )?;
                let object_method =
                    self.resolve_virtual_on_type(&joined, &object_type, slot, resolver)?;
                if Self::is_leftover_array_this(&joined, &object_method.method.declaring_type) {
                    return None;
                }
                receiver = Some(joined);
                info = Some(object_method);
            }
        }

        let first_arg = Arc::new(call_arguments[0].clone());
        let first_resolved = if receiver.is_none()
            && !Self::is_literal_receiver(&first_arg, assignments)
            && !Self::is_vtable_invoke_payload_full(&first_arg, layout, assignments)
        {
            Self::receiver_declared_type(
                &first_arg,
                declaring,
                assignments,
                fields.as_deref(),
                resolver_named(resolver),
            )
            .and_then(|first_type| {
                self.resolve_virtual_on_type(&first_arg, &first_type, slot, resolver)
                    .filter(|resolved| {
                        !Self::is_leftover_array_this(&first_arg, &resolved.method.declaring_type)
                    })
            })
        } else {
            None
        };
        if let Some(first_resolved_method) = first_resolved {
            receiver = Some(first_arg.clone());
            info = Some(first_resolved_method);
        } else if receiver.is_none() {
            for argument in call_arguments.iter() {
                let argument_arc = Arc::new(argument.clone());
                if Self::is_literal_receiver(&argument_arc, assignments)
                    || Self::is_vtable_invoke_payload_full(&argument_arc, layout, assignments)
                    || Self::is_floating_register_local(&argument_arc)
                    || matches!(
                        argument.ty,
                        TypeConstraint::ManagedValue { .. } | TypeConstraint::Float { .. }
                    )
                    || matches!(
                        Self::unwrap(&argument_arc, assignments).kind,
                        SemanticExpressionKind::Unknown { .. }
                    )
                {
                    continue;
                }
                let Some(type_) = Self::receiver_declared_type(
                    &argument_arc,
                    declaring,
                    assignments,
                    fields.as_deref(),
                    resolver_named(resolver),
                ) else {
                    continue;
                };
                let Some(resolved) =
                    self.resolve_virtual_on_type(&argument_arc, &type_, slot, resolver)
                else {
                    continue;
                };
                if Self::is_leftover_array_this(&argument_arc, &resolved.method.declaring_type) {
                    continue;
                }
                if let Some(existing) = &receiver
                    && !Self::same_receiver(existing, &argument_arc, assignments)
                {
                    return None;
                }
                receiver = Some(argument_arc);
                info = Some(resolved);
            }
        }

        let receiver = receiver?;
        let info = info?;

        // vtable 从 A->klass 取出，现场 this 却是同类型的 B：不能把 B 收成这次调用。
        let receiver = Self::prefer_joined_receiver(&receiver, call_arguments, joined_locals);
        if let Some(owner) = Self::recover_klass_object(
            Self::try_klass_object_from_arguments(call_arguments, layout, assignments).as_ref(),
            assignments,
            clobber_receivers,
        ) && !Self::is_literal_receiver(&owner, assignments)
            && Self::receiver_declared_type(
                &owner,
                declaring,
                assignments,
                fields.as_deref(),
                resolver_named(resolver),
            )
            .is_some()
            && !Self::same_receiver(&owner, &receiver, assignments)
        {
            return None;
        }

        let synthetic = if Self::same_receiver(&first_arg, &receiver, assignments) {
            call.clone()
        } else {
            let mut synthetic_arguments: Vec<SemanticExpression> =
                Vec::with_capacity(call_arguments.len() + 1);
            synthetic_arguments.push((*receiver).clone());
            synthetic_arguments.extend(call_arguments.iter().cloned());
            Self::with_runtime_arguments(call, Arc::from(synthetic_arguments))
        };
        let user_arguments = self.try_extract_user_arguments(
            &synthetic,
            &info,
            assignments,
            abi,
            extras,
            stack_site,
        )?;
        let ty = info.return_type.clone().unwrap_or_else(|| call.ty.clone());
        let structure_return = IndirectResultAbi::admit(
            info.return_type.as_ref(),
            call_structure_return.clone(),
            abi,
        );
        Some(Self::named_call(
            &info,
            Some(receiver),
            user_arguments,
            CallDispatch::Virtual,
            ty,
            &call.evidence,
            structure_return,
        ))
    }

    /// C# `TryFoldWithDisplacedReceiver`（1821–1882）。
    #[allow(clippy::too_many_arguments)]
    fn try_fold_with_displaced_receiver(
        &mut self,
        call: &ExprRef,
        declaring: &TypeKey,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
        stack_site: Option<&StackArgumentSite>,
        clobber_receivers: &HashMap<i32, ExprRef>,
        joined_locals: &HashMap<i32, ExprRef>,
    ) -> Option<ExprRef> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: call_arguments,
            structure_return: call_structure_return,
            ..
        } = &call.kind
        else {
            return None;
        };
        let slot = Self::try_vtable_slot_from_arguments(call_arguments, layout, assignments)?;
        let recovered = Self::recover_klass_object(
            Self::try_klass_object_from_arguments(call_arguments, layout, assignments).as_ref(),
            assignments,
            clobber_receivers,
        )?;
        let fields = resolver.instance_fields();
        let receiver = Self::prefer_joined_receiver(&recovered, call_arguments, joined_locals);
        let in_place = self.is_first_register_word(
            &Arc::new(call_arguments[0].clone()),
            &Self::receiver_object(&receiver, assignments),
            declaring,
        );
        if Self::same_receiver(&Arc::new(call_arguments[0].clone()), &receiver, assignments) {
            return None;
        }
        let receiver_type = Self::receiver_declared_type(
            &receiver,
            declaring,
            assignments,
            fields.as_deref(),
            resolver_named(resolver),
        )?;
        if !in_place
            && let Some(first_type) = Self::type_key_of(&Self::unwrap(
                &Arc::new(call_arguments[0].clone()),
                assignments,
            ))
            && TypeKey::same_definition(&first_type, &receiver_type)
        {
            return None;
        }
        let info = self.resolve_virtual_on_type(&receiver, &receiver_type, slot, resolver)?;
        let synthetic_arguments: Vec<SemanticExpression> = if in_place {
            let mut replaced: Vec<SemanticExpression> = call_arguments.iter().cloned().collect();
            replaced[0] = (*receiver).clone();
            replaced
        } else {
            let mut inserted: Vec<SemanticExpression> =
                Vec::with_capacity(call_arguments.len() + 1);
            inserted.push((*receiver).clone());
            inserted.extend(call_arguments.iter().cloned());
            inserted
        };
        let synthetic = Self::with_runtime_arguments(call, Arc::from(synthetic_arguments));
        let user_arguments = self.try_extract_user_arguments(
            &synthetic,
            &info,
            assignments,
            abi,
            extras,
            stack_site,
        )?;
        let ty = info.return_type.clone().unwrap_or_else(|| call.ty.clone());
        let structure_return = IndirectResultAbi::admit(
            info.return_type.as_ref(),
            call_structure_return.clone(),
            abi,
        );
        Some(Self::named_call(
            &info,
            Some(receiver),
            user_arguments,
            CallDispatch::Virtual,
            ty,
            &call.evidence,
            structure_return,
        ))
    }

    /// 换实参表的 intrinsic 副本（C# `call with { Arguments = ... }`）。
    fn with_runtime_arguments(call: &ExprRef, arguments: Arc<[SemanticExpression]>) -> ExprRef {
        let mut copy = (**call).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: copy_arguments,
            ..
        } = &mut copy.kind
        {
            *copy_arguments = arguments;
        }
        Arc::new(copy)
    }

    /// C# `TryFoldSelectedVirtualSlots`（1210–1331）。
    #[allow(clippy::too_many_arguments)]
    fn try_fold_selected_virtual_slots(
        &mut self,
        call: &ExprRef,
        declaring: &TypeKey,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
        stack_site: Option<&StackArgumentSite>,
        joined_locals: &HashMap<i32, ExprRef>,
    ) -> Option<ExprRef> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: call_arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        if call_arguments.len() < 3 {
            return None;
        }
        let _ = stack_site;

        let mut first: Option<SelectedVtable> = None;
        let mut second: Option<SelectedVtable> = None;
        let mut payloads: HashSet<usize> = HashSet::default();
        let mut saw_fixed_slot = false;
        for index in 0..call_arguments.len() {
            let argument_arc = Arc::new(call_arguments[index].clone());
            if let Some(selected) = Self::try_selected_vtable(&argument_arc, layout, assignments) {
                payloads.insert(index);
                if first.is_none() {
                    first = Some(selected);
                } else if second.is_none() {
                    second = Some(selected);
                } else {
                    return None;
                }
                continue;
            }
            let current = Self::unwrap_invoke_data_half(&argument_arc, assignments);
            if let Some((_, offset)) = Self::try_memory_offset(&current, assignments)
                && Self::vtable_slot(offset, layout).is_some()
            {
                saw_fixed_slot = true;
            }
        }

        let first = first?;
        let mut second = second?;
        if saw_fixed_slot || !Self::same_receiver(&first.basis, &second.basis, assignments) {
            return None;
        }

        if !SemanticDefinitions::structurally_equal(&first.condition, &second.condition) {
            if !Self::same_inverted(&first.condition, &second.condition) {
                return None;
            }
            std::mem::swap(&mut second.true_offset, &mut second.false_offset);
        }

        let true_slot = Self::vtable_slot(first.true_offset, layout)?;
        if Self::vtable_slot(second.true_offset, layout) != Some(true_slot) {
            return None;
        }
        let false_slot = Self::vtable_slot(first.false_offset, layout)?;
        if Self::vtable_slot(second.false_offset, layout) != Some(false_slot) {
            return None;
        }

        let fields = resolver.instance_fields();
        let receiver = Self::receiver_of_selected_slots(
            call_arguments,
            &payloads,
            &first.basis,
            assignments,
            joined_locals,
        )?;
        let receiver_type = Self::receiver_declared_type(
            &receiver,
            declaring,
            assignments,
            fields.as_deref(),
            resolver_named(resolver),
        )?;
        let true_info =
            self.resolve_virtual_on_receiver(&receiver, Some(&receiver_type), true_slot, resolver)?;
        let false_info = self.resolve_virtual_on_receiver(
            &receiver,
            Some(&receiver_type),
            false_slot,
            resolver,
        )?;
        if Self::is_leftover_array_this(&receiver, &true_info.method.declaring_type)
            || Self::is_leftover_array_this(&receiver, &false_info.method.declaring_type)
            || true_info.returns_void != false_info.returns_void
            || true_info.parameter_count != false_info.parameter_count
        {
            return None;
        }

        let remaining =
            Self::remaining_user_arguments(call_arguments, &payloads, &receiver, assignments);
        let true_arguments =
            self.bind_selected_users(&true_info, &remaining, assignments, abi, extras)?;
        let false_arguments =
            self.bind_selected_users(&false_info, &remaining, assignments, abi, extras)?;
        if true_arguments.len() != false_arguments.len() {
            return None;
        }

        let return_type = if true_info.returns_void {
            Self::void_type(&call.evidence)
        } else {
            true_info
                .return_type
                .clone()
                .or_else(|| false_info.return_type.clone())
                .unwrap_or_else(|| call.ty.clone())
        };
        let when_true = Self::virtual_call(
            &true_info,
            receiver.clone(),
            true_arguments,
            &return_type,
            &call.evidence,
        );
        if true_slot == false_slot {
            return Some(when_true);
        }
        let when_false = Self::virtual_call(
            &false_info,
            receiver,
            false_arguments,
            &return_type,
            &call.evidence,
        );
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("ssa.select"),
                arguments: Arc::from(vec![
                    (*first.condition).clone(),
                    (*when_true).clone(),
                    (*when_false).clone(),
                ]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: return_type,
            evidence: call.evidence.clone(),
        }))
    }

    /// C# `BindSelectedUsers`（1493–1508）。
    fn bind_selected_users(
        &self,
        info: &DispatchMethodInfo,
        remaining: &[SemanticExpression],
        assignments: &SingleAssignmentsMap,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
    ) -> Option<Arc<[SemanticExpression]>> {
        if info.parameter_count == 0 {
            return Some(Arc::from(Vec::<SemanticExpression>::new()));
        }
        self.bind_packed_user_arguments(remaining, info, assignments, abi, extras)
    }

    /// C# `VirtualCall`（1510–1524）。
    fn virtual_call(
        info: &DispatchMethodInfo,
        receiver: ExprRef,
        arguments: Arc<[SemanticExpression]>,
        return_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> ExprRef {
        let ty = if info.returns_void {
            Self::void_type(evidence)
        } else {
            info.return_type
                .clone()
                .unwrap_or_else(|| return_type.clone())
        };
        Self::named_call(
            info,
            Some(receiver),
            arguments,
            CallDispatch::Virtual,
            ty,
            evidence,
            None,
        )
    }

    /// C# `VoidType`（1526–1527）。
    fn void_type(evidence: &EvidenceSet) -> TypeConstraint {
        TypeConstraint::ManagedValue {
            ty: TypeKey::new("mscorlib.dll", "System", "Void"),
            evidence: evidence.clone(),
        }
    }

    /// C# `TrySelectedVtable`（1339–1378）。
    fn try_selected_vtable(
        expression: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
    ) -> Option<SelectedVtable> {
        let current = Self::unwrap_invoke_data_half(expression, assignments);
        if let Some(selected) = Self::try_selected_address(&current, layout, assignments) {
            return Some(selected);
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: load_arguments,
            ..
        } = &current.kind
        else {
            return None;
        };
        if load_arguments.len() != 2 || !Self::is_memory_load(name) {
            return None;
        }
        let index = Self::unwrap(&Arc::new(load_arguments[1].clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: select_name,
            arguments: select_arguments,
            ..
        } = &index.kind
        else {
            return None;
        };
        if select_name.as_ref() != "ssa.select" || select_arguments.len() != 3 {
            return None;
        }
        let true_offset = SemanticConstants::try_int64(&Self::unwrap(
            &Arc::new(select_arguments[1].clone()),
            assignments,
        ))?;
        let false_offset = SemanticConstants::try_int64(&Self::unwrap(
            &Arc::new(select_arguments[2].clone()),
            assignments,
        ))?;
        if Self::vtable_slot(true_offset, layout).is_none()
            || Self::vtable_slot(false_offset, layout).is_none()
        {
            return None;
        }
        Some(SelectedVtable {
            condition: Self::unwrap(&Arc::new(select_arguments[0].clone()), assignments),
            true_offset,
            false_offset,
            basis: Arc::new(load_arguments[0].clone()),
        })
    }

    /// C# `TrySelectedAddress`（1385–1420）。
    fn try_selected_address(
        current: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
    ) -> Option<SelectedVtable> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: load_arguments,
            ..
        } = &current.kind
        else {
            return None;
        };
        if !(load_arguments.len() == 1 || load_arguments.len() == 2) || !Self::is_memory_load(name)
        {
            return None;
        }
        let mut extra: i64 = 0;
        if load_arguments.len() == 2 {
            extra = SemanticConstants::try_int64(&Self::unwrap(
                &Arc::new(load_arguments[1].clone()),
                assignments,
            ))?;
        }
        let address = Self::unwrap(&Arc::new(load_arguments[0].clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: select_name,
            arguments: select_arguments,
            ..
        } = &address.kind
        else {
            return None;
        };
        if select_name.as_ref() != "ssa.select" || select_arguments.len() != 3 {
            return None;
        }
        let (true_basis, true_offset) = Self::try_base_plus_constant(&Self::unwrap(
            &Arc::new(select_arguments[1].clone()),
            assignments,
        ))?;
        let (false_basis, false_offset) = Self::try_base_plus_constant(&Self::unwrap(
            &Arc::new(select_arguments[2].clone()),
            assignments,
        ))?;
        if !Self::same_receiver(&true_basis, &false_basis, assignments)
            || Self::vtable_slot(true_offset + extra, layout).is_none()
            || Self::vtable_slot(false_offset + extra, layout).is_none()
        {
            return None;
        }
        Some(SelectedVtable {
            condition: Self::unwrap(&Arc::new(select_arguments[0].clone()), assignments),
            true_offset: true_offset + extra,
            false_offset: false_offset + extra,
            basis: true_basis,
        })
    }

    /// C# `TryBasePlusConstant`（1422–1443）。
    fn try_base_plus_constant(address: &Arc<SemanticExpression>) -> Option<(ExprRef, i64)> {
        match &address.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if let Some(offset) = SemanticConstants::try_int64(right) {
                    return Some((left.clone(), offset));
                }
                if let Some(offset) = SemanticConstants::try_int64(left) {
                    return Some((right.clone(), offset));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                let offset = SemanticConstants::try_int64(&arguments[1])?;
                Some((Arc::new(arguments[0].clone()), offset))
            }
            _ => None,
        }
    }

    /// C# `ReceiverOfSelectedSlots`（1445–1471）。
    fn receiver_of_selected_slots(
        arguments: &[SemanticExpression],
        payloads: &HashSet<usize>,
        basis: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
        joined_locals: &HashMap<i32, ExprRef>,
    ) -> Option<ExprRef> {
        let mut receiver: Option<ExprRef> = None;
        for (index, argument) in arguments.iter().enumerate() {
            let argument_arc = Arc::new(argument.clone());
            if payloads.contains(&index) || !Self::is_klass_of(basis, &argument_arc, assignments) {
                continue;
            }
            if let Some(existing) = &receiver
                && !Self::same_receiver(existing, &argument_arc, assignments)
            {
                return None;
            }
            receiver = Some(argument_arc);
        }
        receiver.map(|found| Self::prefer_joined_receiver(&found, arguments, joined_locals))
    }

    /// C# `RemainingUserArguments`（1473–1491）。
    fn remaining_user_arguments(
        arguments: &[SemanticExpression],
        payloads: &HashSet<usize>,
        receiver: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> Vec<SemanticExpression> {
        let mut builder: Vec<SemanticExpression> = Vec::new();
        for (index, argument) in arguments.iter().enumerate() {
            let argument_arc = Arc::new(argument.clone());
            if payloads.contains(&index)
                || Self::same_receiver(&argument_arc, receiver, assignments)
            {
                continue;
            }
            builder.push(argument.clone());
        }
        builder
    }

    /// C# `TryVtableSlotFromArguments`（1529–1571）。
    fn try_vtable_slot_from_arguments(
        arguments: &[SemanticExpression],
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
    ) -> Option<i32> {
        let mut found: Option<i32> = None;
        for argument in arguments {
            let argument_arc = Arc::new(argument.clone());
            if Self::is_floating_register_local(&argument_arc) {
                continue;
            }
            let current = Self::unwrap_invoke_data_half(&argument_arc, assignments);
            let Some((basis, offset)) = Self::try_memory_offset(&current, assignments) else {
                continue;
            };
            if !Self::can_be_vtable_klass_base(&basis, assignments) {
                continue;
            }
            let Some(resolved) = Self::vtable_slot(offset, layout) else {
                continue;
            };
            match found {
                None => found = Some(resolved),
                Some(seen) if seen != resolved => return None,
                _ => {}
            }
        }
        found
    }

    /// C# `TryKlassObjectFromArguments`（1573–1621）。
    fn try_klass_object_from_arguments(
        arguments: &[SemanticExpression],
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
    ) -> Option<ExprRef> {
        for argument in arguments {
            let argument_arc = Arc::new(argument.clone());
            if Self::is_floating_register_local(&argument_arc) {
                continue;
            }
            let current = Self::unwrap_invoke_data_half(&argument_arc, assignments);
            let Some((basis, offset)) = Self::try_memory_offset(&current, assignments) else {
                continue;
            };
            if !Self::can_be_vtable_klass_base(&basis, assignments)
                || Self::vtable_slot(offset, layout).is_none()
            {
                continue;
            }
            let klass = Self::unwrap(&basis, assignments);
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments: load_arguments,
                ..
            } = &klass.kind
                && matches!(name.as_ref(), "load.unknown" | "load.compound")
            {
                if load_arguments.len() == 1 {
                    return Some(Arc::new(load_arguments[0].clone()));
                }
                if load_arguments.len() == 2 && Self::small_constant(&load_arguments[1]) == Some(0)
                {
                    return Some(Arc::new(load_arguments[0].clone()));
                }
            }
            // klass = obj->klass 被前向代换成 obj 之后，vtable 位移直接加在实例上。
            if !Self::is_metadata_usage(&klass) {
                return Some(klass);
            }
        }
        None
    }

    /// C# `IsFloatingRegisterLocal`（1627–1630）。
    fn is_floating_register_local(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. }
            if name.len() > 1
                && matches!(name.as_bytes()[0], b'v' | b'q' | b'd' | b's')
                && name.as_bytes()[1].is_ascii_digit())
    }

    /// C# `IsInterfaceLookupInvokeTarget`（1633–1644）。
    fn is_interface_lookup_invoke_target(
        target: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        let current = Self::unwrap_invoke_data_half(target, assignments);
        Self::try_memory_offset(&current, assignments).is_some_and(|(basis, _)| {
            let basis = Self::unwrap(&basis, assignments);
            matches!(&basis.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, calls_resolved_method: true, .. }
                if name.as_ref() == "call.unknown")
                || basis.runtime_operation()
                    == Some(super::runtime_operations::RuntimeOperation::Interface)
        })
    }

    /// C# `CanBeVtableKlassBase`（1652–1678），Operation 判据同上降级。
    fn can_be_vtable_klass_base(
        basis: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        let klass = Self::unwrap(basis, assignments);
        if Self::is_stack_pointer_address(&klass, assignments, 0)
            || Self::is_floating_register_local(&klass)
            || matches!(klass.kind, SemanticExpressionKind::Constant { .. })
            || matches!(&klass.kind, SemanticExpressionKind::RuntimeIntrinsic { name, calls_resolved_method: true, .. } if name.as_ref() == "call.unknown")
            || klass.runtime_operation()
                == Some(super::runtime_operations::RuntimeOperation::Interface)
            || matches!(
                klass.ty,
                TypeConstraint::ManagedValue { .. } | TypeConstraint::Float { .. }
            )
        {
            return false;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: load_arguments,
            ..
        } = &klass.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
        {
            if load_arguments.len() == 1 {
                return !Self::is_stack_pointer_address(
                    &Self::unwrap(&Arc::new(load_arguments[0].clone()), assignments),
                    assignments,
                    0,
                );
            }
            if load_arguments.len() == 2 && Self::small_constant(&load_arguments[1]) == Some(0) {
                return !Self::is_stack_pointer_address(
                    &Self::unwrap(&Arc::new(load_arguments[0].clone()), assignments),
                    assignments,
                    0,
                );
            }
        }
        true
    }

    /// C# `IsStackPointerAddress`（1680–1702）。
    fn is_stack_pointer_address(
        expression: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
        depth: i32,
    ) -> bool {
        if depth > 4 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Local {
                preferred_name: Some(name),
                ..
            } => {
                matches!(name.as_ref(), "sp" | "fp") || (name.len() > 2 && name.starts_with("sp#"))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                Self::is_stack_pointer_address(
                    &Self::unwrap(left, assignments),
                    assignments,
                    depth + 1,
                ) || Self::is_stack_pointer_address(
                    &Self::unwrap(right, assignments),
                    assignments,
                    depth + 1,
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && !arguments.is_empty() => {
                Self::is_stack_pointer_address(
                    &Self::unwrap(&Arc::new(arguments[0].clone()), assignments),
                    assignments,
                    depth + 1,
                )
            }
            _ => false,
        }
    }

    /// C# `RecoverKlassObject`（1710–1731）。
    fn recover_klass_object(
        owner: Option<&ExprRef>,
        assignments: &SingleAssignmentsMap,
        clobber_receivers: &HashMap<i32, ExprRef>,
    ) -> Option<ExprRef> {
        let owner = owner?;
        if let SemanticExpressionKind::Local { id, .. } = &owner.kind
            && let Some(recovered) = clobber_receivers.get(id)
        {
            return Some(recovered.clone());
        }
        let current = Self::unwrap(owner, assignments);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(recovered) = clobber_receivers.get(id)
        {
            return Some(recovered.clone());
        }
        Some(owner.clone())
    }

    /// C# `IsVtableInvokePayload`（1789–1797）。
    fn is_vtable_invoke_payload_full(
        expression: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        let current = Self::unwrap_invoke_data_half(expression, assignments);
        Self::try_memory_offset(&current, assignments)
            .is_some_and(|(_, offset)| Self::vtable_slot(offset, layout).is_some())
    }

    /// C# `IsLiteralReceiver`（1799–1802）。
    fn is_literal_receiver(
        expression: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        matches!(
            Self::unwrap(expression, assignments).kind,
            SemanticExpressionKind::Constant { .. }
        )
    }

    /// C# `IsLeftoverArrayThis`（1808–1812）。
    pub(crate) fn is_leftover_array_this(
        receiver: &Arc<SemanticExpression>,
        declaring: &TypeKey,
    ) -> bool {
        ManagedArrayType::is_leftover_array_this(&receiver.ty, declaring)
            || Self::type_key_of(receiver).is_some_and(|type_key| {
                ManagedArrayType::is_array_key(&type_key)
                    && !ManagedArrayType::is_array_api(declaring)
            })
    }

    /// `StructuredEquality.SameInverted` 的本地镜像（条件互为相反数）。
    /// NOTE(port): `Negate` 的 Call 等值算子分支（`CSharpOperators.InvertEquality`，
    /// 需运算符方法解析）未移植；Unary `!`、比较算子互换（浮点守卫同 C#）与
    /// De Morgan 已移植。缺失签名：`StructuredStatementFactory::negate` 的
    /// Call 分支需 `CSharpOperators::invert_equality(call) -> Option<Expr>`。
    fn same_inverted(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        SemanticDefinitions::structurally_equal(left, &Self::negate_expr(right))
            || SemanticDefinitions::structurally_equal(&Self::negate_expr(left), right)
    }

    fn negate_expr(expression: &Arc<SemanticExpression>) -> ExprRef {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                operand.clone()
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let inverted = match operator.as_ref() {
                    "==" => Some("!="),
                    "!=" => Some("=="),
                    "<" => Some(">="),
                    "<=" => Some(">"),
                    ">" => Some("<="),
                    ">=" => Some("<"),
                    _ => None,
                };
                if let Some(inverted) = inverted
                    && !matches!(left.ty, TypeConstraint::Float { .. })
                    && !matches!(right.ty, TypeConstraint::Float { .. })
                    && (matches!(operator.as_ref(), "==" | "!=")
                        || Self::can_invert_order_comparison(&left.ty, &right.ty))
                {
                    let mut copy = (**expression).clone();
                    if let SemanticExpressionKind::Binary {
                        operator: copy_operator,
                        ..
                    } = &mut copy.kind
                    {
                        *copy_operator = Arc::from(inverted);
                    }
                    return Arc::new(copy);
                }
                let wrapped = Self::wrap_not(expression);
                // De Morgan：`!(a || b)` 就是 `!a && !b`；摊开后 `!` 不比包一层多时才换。
                if matches!(operator.as_ref(), "&&" | "||") {
                    let distributed = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from(if operator.as_ref() == "&&" {
                                "||"
                            } else {
                                "&&"
                            }),
                            left: Self::negate_expr(left),
                            right: Self::negate_expr(right),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                    if Self::count_negations(&distributed) <= Self::count_negations(&wrapped) {
                        return distributed;
                    }
                }
                wrapped
            }
            _ => Self::wrap_not(expression),
        }
    }

    /// C# `Negate` 里的 `Negations` 计数。
    fn count_negations(expression: &Arc<SemanticExpression>) -> usize {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .filter(|node| {
                matches!(&node.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!")
            })
            .count()
    }

    fn wrap_not(expression: &Arc<SemanticExpression>) -> ExprRef {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("!"),
                operand: expression.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    /// C# `CanInvertOrderComparison`（StructuredStatementFactory 190–201）。
    fn can_invert_order_comparison(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        if Self::is_forbidden_order_type(left) || Self::is_forbidden_order_type(right) {
            return false;
        }
        (Self::is_ordered_scalar(left) && Self::is_ordered_scalar(right))
            || (matches!(
                left,
                TypeConstraint::Integer { .. } | TypeConstraint::NativePointer { .. }
            ) && matches!(right, TypeConstraint::Unknown { .. }))
            || (matches!(
                right,
                TypeConstraint::Integer { .. } | TypeConstraint::NativePointer { .. }
            ) && matches!(left, TypeConstraint::Unknown { .. }))
    }

    fn is_forbidden_order_type(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Float { .. } | TypeConstraint::Conflict { .. }
        ) || Self::is_nullable_value(ty)
            || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Single" | "Double" | "Half" | "NFloat"))
    }

    fn is_ordered_scalar(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::Enum { .. }
        ) || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System"
                && matches!(key.name.as_ref(),
                    "Boolean" | "Byte" | "SByte" | "Int16" | "UInt16" | "Int32" | "UInt32"
                        | "Int64" | "UInt64" | "Char" | "IntPtr" | "UIntPtr" | "Decimal"
                        | "DateTime" | "TimeSpan" | "DateTimeOffset"))
    }

    fn is_nullable_value(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System"
                && matches!(key.name.as_ref(), "Nullable`1" | "Nullable"))
    }

    /// C# `TryPlanGenericVirtualDispatch`（2822–2924）。
    /// NOTE(port): `t_instanceFields as IStaticFieldLookup` 在 Rust 无向下转型
    /// （`IInstanceFieldLookup` 不继承 `IStaticFieldLookup`，同 `hierarchy_layout`），
    /// 给 `name_generic_virtual_call` 的 lookup 传 `None`；C# 的
    /// `resolver is not INamedMethodResolver named` 守卫走 `resolver_named`
    /// （恒 `None`：`IVirtualDispatchResolver` 不继承 `INamedMethodResolver`、
    /// 无具名访问器/向下转型，故本函数实际恒不折，直到 resolver 层次补上该转型）。
    /// `entryDef.Operation: RuntimeOperation.Interface` 降级为名字判据
    /// `il2cpp.interface` / 含 `generic_interface`（与 `IsGenericVirtualLookup` 一致）。
    #[allow(clippy::too_many_arguments)]
    fn try_plan_generic_virtual_dispatch(
        &mut self,
        method: &SemanticMethod,
        call_block: &SemanticBlock,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, Vec<i32>>,
        single_assignments: &SingleAssignmentsMap,
        readers: &HashMap<i32, Vec<(i32, usize)>>,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Option<FoldPlan> {
        let (indirect_index, indirect) = Self::find_indirect_call(call_block)?;
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &indirect.kind else {
            return None;
        };
        if arguments.len() < 3 {
            return None;
        }
        let receiver_key = Self::receiver_key(&arguments[0])?;
        if GenericVirtualLookupNormalization::looked_up_method(&indirect, single_assignments)
            .is_none()
        {
            return None;
        }
        let named = resolver_named(resolver)?;

        let klass_plan = (|| {
            let klass_block =
                Self::find_closest_klass_load(call_block.id, receiver_key, blocks, predecessors)?;
            let klass_load_index = Self::find_klass_load_index(&klass_block, receiver_key)?;
            let region = Self::collect_region(klass_block.id, call_block.id, receiver_key, blocks)?;
            if Self::has_side_entry(klass_block.id, &region, predecessors) {
                return None;
            }
            Some((klass_block, klass_load_index, region))
        })();

        // 接口快路径可能已被折叠成单条 call.unknown，此时不存在前置 klassLoad 块；
        // 直接为该泛型虚/接口调用定名，前奏查表语句交由死局部清理。
        if klass_plan.is_none() {
            let direct_call = MethodInfoCallFolding::name_generic_virtual_call(
                method.clone(),
                indirect.clone(),
                Some(named),
                abi,
                None,
            )?;

            let mut statements_of: HashMap<i32, Vec<SemanticStatement>> = method
                .blocks
                .iter()
                .map(|block| (block.id, block.statements.iter().cloned().collect()))
                .collect();
            statements_of.get_mut(&call_block.id)?[indirect_index] =
                Self::replace_indirect_call_statement(
                    &call_block.statements[indirect_index],
                    &direct_call,
                );
            let mut candidates: HashSet<(i32, usize)> = HashSet::default();
            let mut entry_locals: HashSet<i32> = HashSet::default();
            if let Some(lookup_id) = GenericVirtualLookupNormalization::is_loaded_from_hidden(
                &indirect,
                single_assignments,
            ) && let Some(lookup_def) = single_assignments.get(&lookup_id)
                && matches!(&lookup_def.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if name.as_ref() == "call.unknown" && !arguments.is_empty())
            {
                let slot_method = match &lookup_def.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                        Arc::new(arguments[0].clone())
                    }
                    _ => unreachable!(),
                };
                let unwrapped = Self::unwrap(&slot_method, single_assignments);
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments: load_arguments,
                    ..
                } = &unwrapped.kind
                    && name.as_ref() == "load.unknown"
                    && !load_arguments.is_empty()
                    && let SemanticExpressionKind::Local { id: entry_id, .. } =
                        &load_arguments[0].kind
                    && let Some(entry_def) = single_assignments.get(entry_id)
                    && matches!(&entry_def.kind, SemanticExpressionKind::RuntimeIntrinsic { name: entry_name, .. }
                        if entry_name.as_ref() == "il2cpp.interface"
                            || entry_name.as_ref().contains("generic_interface"))
                {
                    entry_locals.insert(*entry_id);
                }
                for block in &method.blocks {
                    if let Some(stmts) = statements_of.get(&block.id) {
                        for (idx, statement) in stmts.iter().enumerate() {
                            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                                && (*id == lookup_id || entry_locals.contains(id))
                            {
                                candidates.insert((block.id, idx));
                            }
                        }
                    }
                }
            }

            let removed = Self::dead_bookkeeping(method, &statements_of, &candidates);
            let mut direct_rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            for block in &method.blocks {
                if block.id != call_block.id
                    && !removed
                        .iter()
                        .any(|(removed_block, _)| *removed_block == block.id)
                {
                    continue;
                }
                let mut stmts = statements_of[&block.id].clone();
                for idx in (0..stmts.len()).rev() {
                    if removed.contains(&(block.id, idx)) {
                        stmts.remove(idx);
                    }
                }
                direct_rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(stmts),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
            return Some(FoldPlan {
                rewrites: direct_rewritten,
            });
        }

        let (klass_block, klass_load_index, region) = klass_plan.unwrap();
        let call = MethodInfoCallFolding::name_generic_virtual_call(
            method.clone(),
            indirect.clone(),
            Some(named),
            abi,
            None,
        )?;
        let SemanticExpressionKind::Call {
            receiver,
            arguments: call_arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        let mut kept_arguments: Vec<SemanticExpression> = Vec::new();
        if let Some(instance) = receiver {
            kept_arguments.push((**instance).clone());
        }
        kept_arguments.extend(call_arguments.iter().cloned());
        let kept = Self::argument_definitions_after_klass_load(
            &klass_block,
            klass_load_index,
            &region,
            call_block.id,
            indirect_index,
            receiver_key,
            blocks,
            single_assignments,
            None,
            readers,
            &kept_arguments,
        )?;

        let mut prefix: Vec<SemanticStatement> = klass_block.statements[..klass_load_index]
            .iter()
            .cloned()
            .collect();
        prefix.extend(kept);
        prefix.push(SemanticStatement {
            kind: SemanticStatementKind::Branch {
                target_block: call_block.id,
            },
            evidence: klass_block.statements[klass_load_index].evidence.clone(),
        });
        let rewritten_klass = SemanticBlock {
            id: klass_block.id,
            statements: Arc::from(prefix),
            exception_successors: klass_block.exception_successors.clone(),
        };
        let new_call_block = Self::replace_statement(
            call_block,
            indirect_index,
            Self::replace_indirect_call_statement(&call_block.statements[indirect_index], &call),
        );
        let mut rewrites: IndexMap<i32, SemanticBlock> = IndexMap::new();
        rewrites.insert(klass_block.id, rewritten_klass);
        rewrites.insert(call_block.id, new_call_block);
        Some(FoldPlan { rewrites })
    }

    /// C# `TryPlanInterfaceDispatch`（3322–3463）。
    #[allow(clippy::too_many_arguments)]
    fn try_plan_interface_dispatch(
        &mut self,
        method: &SemanticMethod,
        call_block: &SemanticBlock,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, Vec<i32>>,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        readers: &HashMap<i32, Vec<(i32, usize)>>,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Option<FoldPlan> {
        let (call_index, indirect_call) = Self::find_indirect_call(call_block)?;
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: indirect_arguments,
            structure_return: indirect_structure_return,
            ..
        } = &indirect_call.kind
        else {
            return None;
        };
        if indirect_arguments.len() < 2 {
            return None;
        }
        let receiver = Arc::new(indirect_arguments[0].clone());
        let receiver_key = Self::receiver_key(&receiver)?;
        if Self::targets_resolved_method_info(&indirect_call, single_assignments) {
            return None;
        }

        // 慢路径经常被 try 拆开：resolve 在一个 catch 边块，blr 在另一个。
        if let Some(slow_path) = self.try_plan_slow_path_by_invoke_data(
            method,
            call_block,
            call_index,
            &indirect_call,
            receiver_key,
            single_assignments,
            assignments,
            resolver,
            abi,
        ) {
            return Some(slow_path);
        }

        let klass_block =
            Self::find_closest_klass_load(call_block.id, receiver_key, blocks, predecessors)?;
        let klass_load_index = Self::find_klass_load_index(&klass_block, receiver_key)?;
        let region = Self::collect_region(klass_block.id, call_block.id, receiver_key, blocks)?;

        // 只在这一段子图里定派发目标。
        let scoped = Self::scoped_blocks(&region, call_block.id, blocks);
        let mut target = match Self::find_interface_resolve(
            &scoped,
            receiver_key,
            single_assignments,
            assignments,
        ) {
            Some(resolve) => DispatchTarget {
                receiver: receiver.clone(),
                interface_full_name: resolve.0,
                slot: resolve.1,
                user_arguments: Arc::from(Vec::<SemanticExpression>::new()),
                closed: resolve.2,
            },
            None => Self::find_fast_path_target(
                &scoped,
                &receiver,
                receiver_key,
                resolver,
                single_assignments,
                assignments,
            )?,
        };

        let declaring = &method.method.declaring_type;
        let resolved = resolver.resolve_interface_method_ctx(
            &target.interface_full_name,
            target.slot,
            Some(declaring),
        )?;
        let info = self.inflate(resolved, target.closed.as_ref());
        let mut site = StackArgumentSite::default();
        let extras = self.collect_frame_passed_aggregates(
            &mut site,
            method,
            Some(call_block),
            call_index,
            single_assignments,
            abi,
        );
        let user_arguments = self.try_extract_user_arguments(
            &indirect_call,
            &info,
            single_assignments,
            abi,
            &extras,
            Some(&site),
        )?;
        target.user_arguments = user_arguments;

        // 区域中间不能有外来边——否则跳过前缀会丢掉那些入口。
        if Self::has_side_entry(klass_block.id, &region, predecessors) {
            return None;
        }

        let mut kept_arguments: Vec<SemanticExpression> = vec![(*receiver).clone()];
        kept_arguments.extend(target.user_arguments.iter().cloned());
        let kept = Self::argument_definitions_after_klass_load(
            &klass_block,
            klass_load_index,
            &region,
            call_block.id,
            call_index,
            receiver_key,
            blocks,
            single_assignments,
            Some(assignments),
            readers,
            &kept_arguments,
        )?;

        let skip_evidence = klass_block.statements[klass_load_index].evidence.clone();
        let mut prefix_statements: Vec<SemanticStatement> = klass_block.statements
            [..klass_load_index]
            .iter()
            .cloned()
            .collect();
        prefix_statements.extend(kept);
        prefix_statements.push(SemanticStatement {
            kind: SemanticStatementKind::Branch {
                target_block: call_block.id,
            },
            evidence: skip_evidence,
        });
        let rewritten_klass = SemanticBlock {
            id: klass_block.id,
            statements: Arc::from(prefix_statements),
            exception_successors: klass_block.exception_successors.clone(),
        };

        let ty = info
            .return_type
            .clone()
            .unwrap_or_else(|| indirect_call.ty.clone());
        let structure_return = IndirectResultAbi::admit(
            info.return_type.as_ref(),
            indirect_structure_return.clone(),
            abi,
        );
        let call_expr = Self::named_call(
            &info,
            Some(receiver),
            target.user_arguments.clone(),
            CallDispatch::Interface,
            ty,
            &indirect_call.evidence,
            structure_return,
        );
        let original_statement = call_block.statements[call_index].clone();
        let new_call_block = Self::replace_statement(
            call_block,
            call_index,
            Self::replace_indirect_call_statement(&original_statement, &call_expr),
        );

        let mut rewrites: IndexMap<i32, SemanticBlock> = IndexMap::new();
        rewrites.insert(klass_block.id, rewritten_klass);
        rewrites.insert(call_block.id, new_call_block);
        Some(FoldPlan { rewrites })
    }

    /// C# `TryPlanSlowPathByInvokeData`（3471–3598）。
    #[allow(clippy::too_many_arguments)]
    fn try_plan_slow_path_by_invoke_data(
        &mut self,
        method: &SemanticMethod,
        call_block: &SemanticBlock,
        call_index: usize,
        indirect_call: &ExprRef,
        receiver_key: i32,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Option<FoldPlan> {
        let layout = resolver.dispatch_layout();
        let (interface_name, slot, closed) = Self::try_trace_interface_resolve_from_call(
            indirect_call,
            receiver_key,
            single_assignments,
            assignments,
            layout,
        )?;

        let declaring = &method.method.declaring_type;
        let info = resolver
            .resolve_interface_method_ctx(&interface_name, slot, Some(declaring))
            .map(|resolved| self.inflate(resolved, closed.as_ref()))?;
        let mut site = StackArgumentSite::default();
        let extras = self.collect_frame_passed_aggregates(
            &mut site,
            method,
            Some(call_block),
            call_index,
            single_assignments,
            abi,
        );
        if self
            .try_extract_user_arguments(
                indirect_call,
                &info,
                single_assignments,
                abi,
                &extras,
                Some(&site),
            )
            .is_none()
        {
            return None;
        }

        // 先把同一 (接收者, 接口, 槽) 的各次 blr 改成具名调用，再删簿记。
        let mut statements_of: HashMap<i32, Vec<SemanticStatement>> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.statements.iter().cloned().collect()))
            .collect();
        let mut calls: HashSet<(i32, usize)> = HashSet::default();
        let mut candidates: HashSet<(i32, usize)> = HashSet::default();
        for block in &method.blocks {
            let block_id = block.id;
            for index in 0..statements_of[&block_id].len() {
                let statement = statements_of[&block_id][index].clone();
                if let Some(site_call) = Self::find_nested_indirect_call(&statement)
                    && let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: site_arguments,
                        structure_return: site_structure_return,
                        ..
                    } = &site_call.kind
                    && !site_arguments.is_empty()
                    && Self::receiver_key(&site_arguments[0])
                        == Some(receiver_key)
                    && let Some((site_name, site_slot, site_closed)) =
                        Self::try_trace_interface_resolve_from_call(
                            &site_call,
                            receiver_key,
                            single_assignments,
                            assignments,
                            layout,
                        )
                    && site_name == interface_name
                    && site_slot == slot
                    && same_option_key(&site_closed, &closed)
                {
                    let site_extras = self.collect_frame_passed_aggregates(
                        &mut site,
                        method,
                        Some(block),
                        index,
                        single_assignments,
                        abi,
                    );
                    if let Some(site_args) = self.try_extract_user_arguments(
                        &site_call,
                        &info,
                        single_assignments,
                        abi,
                        &site_extras,
                        Some(&site),
                    ) {
                        let ty = info
                            .return_type
                            .clone()
                            .unwrap_or_else(|| site_call.ty.clone());
                        let structure_return = IndirectResultAbi::admit(
                            info.return_type.as_ref(),
                            site_structure_return.clone(),
                            abi,
                        );
                        let site_call_expr = Self::named_call(
                            &info,
                            Some(Arc::new(site_arguments[0].clone())),
                            site_args,
                            CallDispatch::Interface,
                            ty,
                            &site_call.evidence,
                            structure_return,
                        );
                        statements_of.get_mut(&block_id).unwrap()[index] =
                            Self::replace_indirect_call_statement(&statement, &site_call_expr);
                        calls.insert((block_id, index));
                        continue;
                    }
                }

                if Self::is_invoke_data_bookkeeping(
                    &statement,
                    receiver_key,
                    &interface_name,
                    slot,
                    &closed,
                    single_assignments,
                    assignments,
                    layout,
                ) {
                    candidates.insert((block_id, index));
                }
            }
        }

        let removed = Self::dead_bookkeeping(method, &statements_of, &candidates);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            if !calls.iter().any(|(id, _)| *id == block.id)
                && !removed.iter().any(|(id, _)| *id == block.id)
            {
                continue;
            }
            let mut statements = statements_of[&block.id].clone();
            for index in (0..statements.len()).rev() {
                if removed.contains(&(block.id, index)) {
                    statements.remove(index);
                }
            }
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        if rewritten.is_empty() {
            None
        } else {
            Some(FoldPlan {
                rewrites: rewritten,
            })
        }
    }

    /// C# `DeadBookkeeping`（3605–3696）。`statements_of` 是改写后的语句表视图。
    /// NOTE(port): 读者收集里 C# 用 `ReferenceEquals(local, target)` 排除赋值目标本身；
    /// Rust 走查给的是克隆结点，按「跳过第一个与目标同 id 的读点」近似。
    fn dead_bookkeeping(
        method: &SemanticMethod,
        statements_of: &HashMap<i32, Vec<SemanticStatement>>,
        candidates: &HashSet<(i32, usize)>,
    ) -> HashSet<(i32, usize)> {
        if candidates.is_empty() {
            return candidates.clone();
        }
        let definitions = SemanticDefinitions::collect(method);
        let mut candidates = candidates.clone();

        // 簿记局部的纯拷贝也是簿记。
        loop {
            let mut grown = false;
            let mut bookkept: HashSet<i32> = HashSet::default();
            for (block_id, index) in &candidates {
                if let Some(statement) = statements_of
                    .get(block_id)
                    .and_then(|statements| statements.get(*index))
                    && let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    bookkept.insert(*id);
                }
            }
            for (block_id, statements) in statements_of {
                for (index, statement) in statements.iter().enumerate() {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && let SemanticExpressionKind::Local { id: source, .. } = &value.kind
                        && bookkept.contains(source)
                        && candidates.insert((*block_id, index))
                    {
                        grown = true;
                    }
                }
            }
            if !grown {
                break;
            }
        }

        let mut readers: HashMap<i32, Vec<(i32, usize)>> = HashMap::default();
        let mut targets: HashMap<(i32, usize), i32> = HashMap::default();
        for (block_id, statements) in statements_of {
            for (index, statement) in statements.iter().enumerate() {
                let target_id = match &statement.kind {
                    SemanticStatementKind::Assign {
                        target: target_expr,
                        ..
                    } if matches!(target_expr.kind, SemanticExpressionKind::Local { .. }) => {
                        let SemanticExpressionKind::Local { id, .. } = &target_expr.kind else {
                            unreachable!()
                        };
                        if candidates.contains(&(*block_id, index)) {
                            targets.insert((*block_id, index), *id);
                        }
                        Some(*id)
                    }
                    _ => None,
                };
                let mut skipped_target = false;
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        if Some(*id) == target_id && !skipped_target {
                            skipped_target = true;
                            continue;
                        }
                        readers.entry(*id).or_default().push((*block_id, index));
                    }
                }
            }
        }

        let mut removable: HashSet<(i32, usize)> = candidates
            .iter()
            .filter(|candidate| targets.contains_key(*candidate))
            .copied()
            .collect();
        loop {
            let mut changed = false;
            for candidate in removable.clone() {
                let local = targets[&candidate];
                let kept = readers.get(&local).is_some_and(|sites| {
                    sites.iter().any(|reader| {
                        !removable.contains(reader)
                            && !matches!(&statements_of[&reader.0][reader.1].kind,
                                SemanticStatementKind::StoreIntrinsic { arguments, .. }
                                if Self::is_frame_store(arguments, &definitions))
                    })
                });
                if kept {
                    removable.remove(&candidate);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        removable
    }

    /// C# `IsFrameStore`（3698–3713）。
    fn is_frame_store(
        arguments: &[SemanticExpression],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if arguments.len() < 2 {
            return false;
        }
        let address_count = if arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
        {
            2
        } else {
            1
        };
        let mut address = AddressForm::zero();
        for part in &arguments[arguments.len() - address_count..] {
            address = address.plus(&AddressForm::of(&Arc::new(part.clone()), definitions));
        }
        address.is_frame()
    }

    /// C# `TryTraceInterfaceResolveFromCall`（3715–3750）。
    fn try_trace_interface_resolve_from_call(
        call: &Arc<SemanticExpression>,
        receiver_key: i32,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        layout: Option<InterfaceDispatchFacts>,
    ) -> Option<(String, i32, Option<TypeKey>)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: call_arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        if call_arguments.is_empty() {
            return None;
        }
        for index in (1..call_arguments.len()).rev() {
            if let Some(found) = Self::try_trace_interface_resolve(
                &Arc::new(call_arguments[index].clone()),
                receiver_key,
                single_assignments,
                assignments,
                layout,
                &mut HashSet::default(),
            ) {
                return Some(found);
            }
        }
        None
    }

    /// C# `IsInvokeDataBookkeeping`（3836–3882）。
    #[allow(clippy::too_many_arguments)]
    fn is_invoke_data_bookkeeping(
        statement: &SemanticStatement,
        receiver_key: i32,
        interface_name: &str,
        slot: i32,
        closed: &Option<TypeKey>,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        layout: Option<InterfaceDispatchFacts>,
    ) -> bool {
        let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
            return false;
        };
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && name.as_ref() == "call.unknown"
            && arguments.len() >= 3
            && let Some(matched) =
                Self::match_interface_resolve(value, receiver_key, single_assignments, assignments)
            && matched.0 == interface_name
            && matched.1 == slot
            && same_option_key(&matched.2, closed)
        {
            return true;
        }
        matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "load.compound" | "load.compound_part") && !arguments.is_empty())
            && Self::try_trace_interface_resolve(
                value,
                receiver_key,
                single_assignments,
                assignments,
                layout,
                &mut HashSet::default(),
            )
            .is_some_and(|(traced_name, traced_slot, traced_closed)| {
                traced_name == interface_name
                    && traced_slot == slot
                    && same_option_key(&traced_closed, closed)
            })
    }

    /// C# `TargetsResolvedMethodInfo`（3889–3918）。
    fn targets_resolved_method_info(
        indirect_call: &ExprRef,
        single_assignments: &SingleAssignmentsMap,
    ) -> bool {
        if GenericVirtualLookupNormalization::is_loaded_from_hidden(
            indirect_call,
            single_assignments,
        )
        .is_some()
        {
            return true;
        }
        fn through(
            expression: &Arc<SemanticExpression>,
            single_assignments: &SingleAssignmentsMap,
        ) -> ExprRef {
            let mut current = expression.clone();
            for _ in 0..4 {
                if let SemanticExpressionKind::Local { id, .. } = &current.kind
                    && let Some(definition) = single_assignments.get(id)
                {
                    current = definition.clone();
                    continue;
                }
                break;
            }
            current
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: call_arguments,
            ..
        } = &indirect_call.kind
        else {
            return false;
        };
        if call_arguments.is_empty() {
            return false;
        }
        let last = through(
            &Arc::new(call_arguments[call_arguments.len() - 1].clone()),
            single_assignments,
        );
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: load_arguments,
            ..
        } = &last.kind
        else {
            return false;
        };
        if name.as_ref() != "load.unknown"
            || load_arguments.is_empty()
            || load_arguments.len() > 2
            || (load_arguments.len() == 2
                && SemanticConstants::try_int64(&load_arguments[1]) != Some(0))
        {
            return false;
        }
        matches!(&through(&Arc::new(load_arguments[0].clone()), single_assignments).kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("metadata.method:"))
    }

    /// C# `FindIndirectCall`（3920–3932）。
    pub(crate) fn find_indirect_call(block: &SemanticBlock) -> Option<(usize, ExprRef)> {
        for (index, statement) in block.statements.iter().enumerate() {
            if let Some(call) = Self::find_nested_indirect_call(statement) {
                return Some((index, call));
            }
        }
        None
    }

    /// C# `ReplaceStatement`（3956–3964）。
    fn replace_statement(
        block: &SemanticBlock,
        index: usize,
        replacement: SemanticStatement,
    ) -> SemanticBlock {
        let mut statements: Vec<SemanticStatement> = block.statements.iter().cloned().collect();
        statements[index] = replacement;
        SemanticBlock {
            id: block.id,
            statements: Arc::from(statements),
            exception_successors: block.exception_successors.clone(),
        }
    }

    /// C# `ReplaceIndirectCall`（语句版，3966–3990）。
    pub(crate) fn replace_indirect_call_statement(
        original: &SemanticStatement,
        call: &ExprRef,
    ) -> SemanticStatement {
        let evidence = original.evidence.clone();
        let kind = match &original.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatementKind::Assign {
                target: target.clone(),
                value: Self::replace_indirect_call_expr(value, call),
            },
            SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
                value: Self::replace_indirect_call_expr(value, call),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatementKind::Return {
                value: Some(Self::replace_indirect_call_expr(value, call)),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatementKind::Throw {
                value: Self::replace_indirect_call_expr(value, call),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatementKind::ConditionalBranch {
                condition: Self::replace_indirect_call_expr(condition, call),
                true_block: *true_block,
                false_block: *false_block,
            },
            _ => return original.clone(),
        };
        SemanticStatement { kind, evidence }
    }

    /// C# `ReplaceIndirectCall`（表达式版，3992–4003）。
    fn replace_indirect_call_expr(expression: &Arc<SemanticExpression>, call: &ExprRef) -> ExprRef {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "call.indirect" =>
            {
                call.clone()
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut copy = (**expression).clone();
                if let SemanticExpressionKind::Unary {
                    operator: _,
                    operand: copy_operand,
                } = &mut copy.kind
                {
                    *copy_operand = Self::replace_indirect_call_expr(operand, call);
                }
                Arc::new(copy)
            }
            _ => expression.clone(),
        }
    }

    /// C# `BuildPredecessors`（6933–6950）。
    pub(crate) fn build_predecessors(method: &SemanticMethod) -> HashMap<i32, Vec<i32>> {
        let mut result: HashMap<i32, Vec<i32>> = HashMap::default();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                result.entry(successor).or_default().push(block.id);
            }
        }
        result
    }

    /// C# `ArgumentDefinitionsAfterKlassLoad`（2941–3122）。
    /// NOTE(port): trace Kept 打印省略；`LocalReaders` 不走 ConditionalWeakTable 缓存，现算。
    #[allow(clippy::too_many_arguments)]
    fn argument_definitions_after_klass_load(
        klass_block: &SemanticBlock,
        klass_load_index: usize,
        region: &HashSet<i32>,
        call_block: i32,
        call_index: usize,
        receiver_key: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        single_assignments: &SingleAssignmentsMap,
        assignments: Option<&AllAssignmentsMap>,
        readers: &HashMap<i32, Vec<(i32, usize)>>,
        arguments: &[SemanticExpression],
    ) -> Option<Vec<SemanticStatement>> {
        let mut call_locals: HashSet<i32> = HashSet::default();
        for argument in arguments {
            SemanticExpressionWalk::for_each_ref(argument, &mut |node| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    call_locals.insert(*id);
                }
            });
        }
        let mut scan = ArgumentKeptScan {
            readers,
            blocks,
            single_assignments,
            assignments,
            receiver_key,
            region,
            klass_block_id: klass_block.id,
            klass_load_index,
            call_block,
            call_index,
            call_locals: &call_locals,
            liveness: HashMap::default(),
            needed: call_locals.clone(),
            kept: Vec::new(),
        };

        // 区域深处（不一定走到）的块里只能有协议。
        let must_execute =
            Self::collect_must_execute_region_blocks(klass_block.id, call_block, region, blocks);
        let must_execute_set: HashSet<i32> = must_execute.iter().copied().collect();
        for id in region {
            if *id == klass_block.id || *id == call_block || must_execute_set.contains(id) {
                continue;
            }
            let Some(block) = blocks.get(id) else {
                continue;
            };
            for statement in block.statements.iter() {
                let protocol = match &statement.kind {
                    SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. } => true,
                    SemanticStatementKind::Assign { target, value } => {
                        matches!(&target.kind, SemanticExpressionKind::Local { id, .. }
                            if (AsyncStateMachineGraph::is_side_effect_free(value.as_ref())
                                || scan.lookup(&value))
                                && !scan.live(*id))
                    }
                    SemanticStatementKind::Expression { value } => scan.lookup(&value),
                    _ => false,
                };
                if !protocol {
                    return None;
                }
            }
        }

        for i in (0..must_execute.len()).rev() {
            if !scan.scan_block_backwards(&blocks[&must_execute[i]], 0) {
                return None;
            }
        }
        if !scan.scan_block_backwards(klass_block, klass_load_index) {
            return None;
        }

        for id in region {
            if *id != klass_block.id
                && *id != call_block
                && !must_execute_set.contains(id)
                && let Some(block) = blocks.get(id)
                && block.statements.iter().any(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: local_id, .. } if scan.needed.contains(local_id)))
                })
            {
                return None;
            }
        }

        Some(scan.kept)
    }

    /// C# `CollectMustExecuteRegionBlocks`（3128–3224）。
    fn collect_must_execute_region_blocks(
        klass_id: i32,
        call_id: i32,
        region: &HashSet<i32>,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Vec<i32> {
        if klass_id == call_id || !blocks.contains_key(&klass_id) {
            return Vec::new();
        }
        fn can_reach(
            start: i32,
            target: i32,
            forbidden: i32,
            region: &HashSet<i32>,
            call_id: i32,
            blocks: &HashMap<i32, SemanticBlock>,
        ) -> bool {
            if start == forbidden {
                return false;
            }
            let mut seen: HashSet<i32> = HashSet::from_iter([start]);
            let mut queue: std::collections::VecDeque<i32> = std::collections::VecDeque::new();
            queue.push_back(start);
            while let Some(current) = queue.pop_front() {
                if current == target {
                    return true;
                }
                if !region.contains(&current) || current == call_id {
                    continue;
                }
                let Some(current_block) = blocks.get(&current) else {
                    continue;
                };
                for next in SemanticReachability::successors(current_block) {
                    if next == forbidden {
                        continue;
                    }
                    if (next == target || region.contains(&next)) && seen.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
            false
        }

        if !can_reach(klass_id, call_id, -1, region, call_id, blocks) {
            return Vec::new();
        }

        let mut cut_vertices: Vec<i32> = Vec::new();
        for id in region {
            if *id == klass_id || *id == call_id {
                continue;
            }
            let Some(candidate) = blocks.get(id) else {
                continue;
            };
            if !candidate.exception_successors.is_empty()
                || SemanticReachability::successors(candidate)
                    .iter()
                    .any(|next| *next != call_id && !region.contains(next))
            {
                continue;
            }
            if can_reach(klass_id, *id, call_id, region, call_id, blocks)
                && can_reach(*id, call_id, klass_id, region, call_id, blocks)
                && !can_reach(klass_id, call_id, *id, region, call_id, blocks)
            {
                cut_vertices.push(*id);
            }
        }

        if cut_vertices.len() <= 1 {
            return cut_vertices;
        }
        cut_vertices.sort_by(|a, b| {
            use std::cmp::Ordering;
            if a == b {
                return Ordering::Equal;
            }
            if can_reach(klass_id, *a, *b, region, call_id, blocks) {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        });
        cut_vertices
    }

    /// C# `IsDispatchLookup`（3234–3252）。
    /// NOTE(port): `Operation` 分支降级——`calls_resolved_method` 为真即 helper 绑定
    /// （Interface/Virtual 两种），按 C# 的 bound 分支返回 true。
    fn is_dispatch_lookup(
        value: &Arc<SemanticExpression>,
        receiver_key: i32,
        single_assignments: &SingleAssignmentsMap,
        assignments: Option<&AllAssignmentsMap>,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            calls_resolved_method,
            ..
        } = &value.kind
        else {
            return false;
        };
        if name.as_ref() != "call.unknown" {
            return false;
        }
        if let Some(bound) = value.runtime_operation() {
            return matches!(
                bound,
                super::runtime_operations::RuntimeOperation::Interface
                    | super::runtime_operations::RuntimeOperation::Virtual
            );
        }
        if *calls_resolved_method {
            return true;
        }
        Self::match_interface_resolve(
            value,
            receiver_key,
            single_assignments,
            assignments.unwrap_or(&indexmap::IndexMap::new()),
        )
        .is_some()
            || (arguments.len() >= 2
                && Self::is_generic_method_usage(
                    &Arc::new(arguments[1].clone()),
                    single_assignments,
                ))
    }

    /// C# `IsGenericMethodUsage`（3254–3262）。
    fn is_generic_method_usage(
        value: &Arc<SemanticExpression>,
        single_assignments: &SingleAssignmentsMap,
    ) -> bool {
        let mut current = value.clone();
        for _ in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(defined) = single_assignments.get(id)
            {
                current = defined.clone();
                continue;
            }
            break;
        }
        matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.method:"))
    }

    /// C# `LocalReaders`（3265–3300）：局部 → 读它的语句（块号、语句位置）。
    /// NOTE(port): 赋值目标排除按「跳过第一个同 id 读点」近似 `ReferenceEquals`。
    fn local_readers(method: &SemanticMethod) -> HashMap<i32, Vec<(i32, usize)>> {
        let mut readers: HashMap<i32, Vec<(i32, usize)>> = HashMap::default();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let target_id = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } => match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    },
                    _ => None,
                };
                let mut skipped_target = false;
                SemanticExpressionWalk::for_each_statement(statement, &mut |node| {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        if Some(*id) == target_id && !skipped_target {
                            skipped_target = true;
                            return;
                        }
                        let sites = readers.entry(*id).or_default();
                        if sites.last() != Some(&(block.id, index)) {
                            sites.push((block.id, index));
                        }
                    }
                });
            }
        }
        readers
    }

    /// C# `ScopedBlocks`（6663–6683）。
    fn scoped_blocks(
        region: &HashSet<i32>,
        call_block_id: i32,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Vec<SemanticBlock> {
        let mut scoped: Vec<SemanticBlock> = Vec::with_capacity(region.len() + 1);
        for id in region {
            if let Some(block) = blocks.get(id) {
                scoped.push(block.clone());
            }
        }
        if let Some(call) = blocks.get(&call_block_id) {
            scoped.push(call.clone());
        }
        scoped
    }

    /// C# `FindClosestKlassLoad`（6689–6714）。
    fn find_closest_klass_load(
        call_block_id: i32,
        receiver_id: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, Vec<i32>>,
    ) -> Option<SemanticBlock> {
        let mut seen: HashSet<i32> = HashSet::from_iter([call_block_id]);
        let mut pending: std::collections::VecDeque<i32> = std::collections::VecDeque::new();
        Self::enqueue_predecessors(call_block_id, predecessors, &mut seen, &mut pending);
        while let Some(id) = pending.pop_front() {
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if Self::find_klass_load_index(block, receiver_id).is_some() {
                return Some(block.clone());
            }
            Self::enqueue_predecessors(id, predecessors, &mut seen, &mut pending);
        }
        None
    }

    /// C# `EnqueuePredecessors`（6716–6734）。
    fn enqueue_predecessors(
        id: i32,
        predecessors: &HashMap<i32, Vec<i32>>,
        seen: &mut HashSet<i32>,
        pending: &mut std::collections::VecDeque<i32>,
    ) {
        let Some(preds) = predecessors.get(&id) else {
            return;
        };
        for pred in preds {
            if seen.insert(*pred) {
                pending.push_back(*pred);
            }
        }
    }

    /// C# `CollectRegion`（6742–6779）。
    fn collect_region(
        entry_block_id: i32,
        call_block_id: i32,
        receiver_id: i32,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Option<HashSet<i32>> {
        let mut region: HashSet<i32> = HashSet::default();
        let mut pending: Vec<i32> = vec![entry_block_id];
        while let Some(current) = pending.pop() {
            if current == call_block_id || !region.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                return None;
            };
            if !Self::is_region_block(block, current == entry_block_id, receiver_id) {
                return None;
            }
            for successor in SemanticReachability::statement_successors(block) {
                // 快慢两条路径各自一份 call.indirect：兄弟出口不是「区域被污染」。
                if successor == call_block_id
                    || Self::has_indirect_call(blocks, successor, receiver_id)
                {
                    continue;
                }
                pending.push(successor);
            }
        }
        if region.is_empty() {
            None
        } else {
            Some(region)
        }
    }

    /// C# `HasIndirectCall`（6781–6806）。
    fn has_indirect_call(
        blocks: &HashMap<i32, SemanticBlock>,
        block_id: i32,
        receiver_id: i32,
    ) -> bool {
        let Some(block) = blocks.get(&block_id) else {
            return false;
        };
        block.statements.iter().any(|statement| {
            let value = match &statement.kind {
                SemanticStatementKind::Assign { value, .. }
                | SemanticStatementKind::Expression { value } => value,
                _ => return false,
            };
            matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "call.indirect"
                    && !arguments.is_empty()
                    && Self::receiver_key(&arguments[0]) == Some(receiver_id))
        })
    }

    /// C# `IsRegionBlock`（6808–6817）。
    fn is_region_block(block: &SemanticBlock, is_entry: bool, receiver_id: i32) -> bool {
        if !is_entry {
            return Self::is_pure_slot_computation(block, 0, false);
        }
        Self::find_klass_load_index(block, receiver_id)
            .is_some_and(|index| Self::is_pure_slot_computation(block, index, true))
    }

    /// C# `FindKlassLoadIndex`（6819–6849）。
    pub(crate) fn find_klass_load_index(block: &SemanticBlock, receiver_id: i32) -> Option<usize> {
        for (index, statement) in block.statements.iter().enumerate() {
            let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments: load_arguments,
                ..
            } = &value.kind
            else {
                continue;
            };
            if name.as_ref() != "load.unknown" || load_arguments.is_empty() {
                continue;
            }
            if Self::receiver_key(&load_arguments[0]) != Some(receiver_id) {
                continue;
            }
            // obj->klass：load.unknown(obj) 或 load.unknown(obj, 0)。
            if load_arguments.len() == 1
                || Self::small_constant(&load_arguments[load_arguments.len() - 1]) == Some(0)
            {
                return Some(index);
            }
        }
        None
    }

    /// C# `IsPureSlotComputation`（6851–6888）。
    fn is_pure_slot_computation(
        block: &SemanticBlock,
        start: usize,
        allow_user_calls: bool,
    ) -> bool {
        for statement in block.statements.iter().skip(start) {
            match &statement.kind {
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {}
                SemanticStatementKind::Branch { .. }
                | SemanticStatementKind::ConditionalBranch { .. } => {}
                SemanticStatementKind::Expression { value }
                    if Self::is_interface_resolve_call(value) => {}
                SemanticStatementKind::Expression { value }
                    if matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
                {
                    if allow_user_calls {
                        continue;
                    }
                    return false;
                }
                _ => return false,
            }
        }
        true
    }

    /// C# `HasSideEntry`（6912–6931）。
    pub(crate) fn has_side_entry(
        klass_block_id: i32,
        region: &HashSet<i32>,
        predecessors: &HashMap<i32, Vec<i32>>,
    ) -> bool {
        for id in region {
            if *id == klass_block_id {
                continue;
            }
            let Some(preds) = predecessors.get(id) else {
                continue;
            };
            if preds.iter().any(|pred| !region.contains(pred)) {
                return true;
            }
        }
        false
    }

    /// C# `FindInterfaceResolve`（4133–4169）。
    fn find_interface_resolve(
        blocks: &[SemanticBlock],
        receiver_id: i32,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
    ) -> Option<(String, i32, Option<TypeKey>)> {
        let mut found: Option<(String, i32, Option<TypeKey>)> = None;
        for statement in blocks.iter().flat_map(|block| block.statements.iter()) {
            let value = match &statement.kind {
                SemanticStatementKind::Assign { value, .. }
                | SemanticStatementKind::Expression { value } => value,
                _ => continue,
            };
            if !matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.unknown")
            {
                continue;
            }
            let Some(matched) =
                Self::match_interface_resolve(value, receiver_id, single_assignments, assignments)
            else {
                continue;
            };
            if let Some((found_name, found_slot, _)) = &found
                && (*found_name != matched.0 || *found_slot != matched.1)
            {
                // 这一段子图里还有另一处 resolve，对不上是哪一次调用——不折叠。
                return None;
            }
            let closed = match &found {
                None => matched.2.clone(),
                Some((_, _, found_closed)) if same_option_key(found_closed, &matched.2) => {
                    matched.2.clone()
                }
                Some(_) => None,
            };
            found = Some((matched.0.clone(), matched.1, closed));
        }
        found
    }

    /// C# `InterfaceNameOf`（4171–4175）。当前无调用方（委托链 6958+ 未移植），保留端口。
    #[allow(dead_code)]
    pub(crate) fn interface_name_of(
        expression: &Arc<SemanticExpression>,
        single_assignments: &SingleAssignmentsMap,
        assignments: Option<&AllAssignmentsMap>,
    ) -> Option<String> {
        Self::interface_of(expression, single_assignments, assignments).map(|named| named.0)
    }

    /// C# `FindFastPathTarget`（4615–4649）。
    fn find_fast_path_target(
        blocks: &[SemanticBlock],
        receiver: &Arc<SemanticExpression>,
        receiver_key: i32,
        resolver: &dyn IVirtualDispatchResolver,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
    ) -> Option<DispatchTarget> {
        let layout = resolver.dispatch_layout()?;
        if !Self::has_layout_access(
            blocks,
            receiver_key,
            0,
            layout.interface_offsets_count,
            single_assignments,
        ) || !Self::has_layout_access(
            blocks,
            receiver_key,
            0,
            layout.interface_offsets,
            single_assignments,
        ) {
            return None;
        }
        let named = Self::find_fast_path_interface(blocks, single_assignments, assignments)?;
        let slot = Self::find_fast_path_slot(blocks, layout, single_assignments)?;
        Some(DispatchTarget {
            receiver: receiver.clone(),
            interface_full_name: named.0,
            slot,
            user_arguments: Arc::from(Vec::<SemanticExpression>::new()),
            closed: named.1,
        })
    }

    /// C# `HasLayoutAccess`（4652–4675）。
    fn has_layout_access(
        blocks: &[SemanticBlock],
        receiver_id: i32,
        klass_offset: i64,
        field_offset: i64,
        single_assignments: &SingleAssignmentsMap,
    ) -> bool {
        for statement in blocks.iter().flat_map(|block| block.statements.iter()) {
            let value = match &statement.kind {
                SemanticStatementKind::Assign { value, .. }
                | SemanticStatementKind::Expression { value } => Some(value),
                _ => None,
            };
            if Self::contains_layout_load(
                value,
                receiver_id,
                klass_offset,
                field_offset,
                single_assignments,
                0,
            ) {
                return true;
            }
        }
        false
    }

    /// C# `ContainsLayoutLoad`（4682–4741）。
    fn contains_layout_load(
        expression: Option<&Arc<SemanticExpression>>,
        receiver_id: i32,
        klass_offset: i64,
        field_offset: i64,
        single_assignments: &SingleAssignmentsMap,
        depth: i32,
    ) -> bool {
        let Some(expression) = expression else {
            return false;
        };
        if depth > 10 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => match single_assignments.get(id) {
                Some(definition) => Self::contains_layout_load(
                    Some(definition),
                    receiver_id,
                    klass_offset,
                    field_offset,
                    single_assignments,
                    depth + 1,
                ),
                None => false,
            },
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::contains_layout_load(
                    Some(left),
                    receiver_id,
                    klass_offset,
                    field_offset,
                    single_assignments,
                    depth + 1,
                ) || Self::contains_layout_load(
                    Some(right),
                    receiver_id,
                    klass_offset,
                    field_offset,
                    single_assignments,
                    depth + 1,
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.unknown"
                && arguments.len() >= 2
                && Self::small_constant(&arguments[arguments.len() - 1]).map(i64::from)
                    == Some(field_offset) =>
            {
                let basis = if arguments.len() == 2 {
                    &arguments[0]
                } else {
                    &arguments[arguments.len() - 2]
                };
                Self::resolves_to_receiver_klass(
                    &Arc::new(basis.clone()),
                    receiver_id,
                    klass_offset,
                    single_assignments,
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                arguments.iter().any(|argument| {
                    Self::contains_layout_load(
                        Some(&Arc::new(argument.clone())),
                        receiver_id,
                        klass_offset,
                        field_offset,
                        single_assignments,
                        depth + 1,
                    )
                })
            }
            _ => false,
        }
    }

    /// C# `ResolvesToReceiverKlass`（4744–4787）。`klass_offset` 在 C# 体内未用，原样保留。
    fn resolves_to_receiver_klass(
        expression: &Arc<SemanticExpression>,
        receiver_id: i32,
        _klass_offset: i64,
        single_assignments: &SingleAssignmentsMap,
    ) -> bool {
        let mut current = expression.clone();
        for _ in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if Self::receiver_key(&current) == Some(receiver_id) {
                        return true;
                    }
                    match single_assignments.get(id) {
                        Some(definition) => current = definition.clone(),
                        None => return false,
                    }
                }
                SemanticExpressionKind::Parameter { .. } => {
                    return Self::receiver_key(&current) == Some(receiver_id);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "load.unknown" && !arguments.is_empty() => {
                    let first = Arc::new(arguments[0].clone());
                    if Self::receiver_key(&first) == Some(receiver_id) {
                        return true;
                    }
                    current = first;
                }
                _ => return false,
            }
        }
        false
    }

    /// C# `FindFastPathInterface`（4790–4818）。
    pub(crate) fn find_fast_path_interface(
        blocks: &[SemanticBlock],
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
    ) -> Option<(String, Option<TypeKey>)> {
        let mut found: Option<(String, Option<TypeKey>)> = None;
        for statement in blocks.iter().flat_map(|block| block.statements.iter()) {
            let value = match &statement.kind {
                SemanticStatementKind::Assign { value, .. }
                | SemanticStatementKind::Expression { value } => value,
                _ => continue,
            };
            if let Some(named) = Self::interface_of(value, single_assignments, Some(assignments))
                && !Self::is_delegate_full_name(&named.0)
            {
                if let Some((seen_name, _)) = &found
                    && *seen_name != named.0
                {
                    return None;
                }
                found = Some(match &found {
                    Some((_, agreed_closed)) if !same_option_key(agreed_closed, &named.1) => {
                        (named.0.clone(), None)
                    }
                    _ => named,
                });
            }
        }
        found
    }

    /// C# `FindFastPathSlot`（4825–4846）。
    fn find_fast_path_slot(
        blocks: &[SemanticBlock],
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
    ) -> Option<i32> {
        for statement in blocks.iter().flat_map(|block| block.statements.iter()) {
            let value = match &statement.kind {
                SemanticStatementKind::Assign { value, .. }
                | SemanticStatementKind::Expression { value } => value,
                _ => continue,
            };
            if let Some(slot) = Self::try_fast_path_slot(value, layout, single_assignments) {
                return Some(slot);
            }
        }
        None
    }

    /// C# `IsDelegateFullName` / `IsDelegateSimpleName`（8067–8077）。
    pub(crate) fn is_delegate_full_name(name: &str) -> bool {
        let simple = match name.rfind('.') {
            Some(dot) => &name[dot + 1..],
            None => name,
        };
        Self::is_delegate_simple_name(simple)
    }

    fn is_delegate_simple_name(name: &str) -> bool {
        name.starts_with("Action") || name.starts_with("Func")
    }

    /// C# `FoldInterfaceInvokers`（250–362）。
    /// NOTE(port): C# 的 `Operation: RuntimeOperation.Interface` 判据在 Rust IR 里
    /// 没有对应字段（`RuntimeIntrinsic` 无 `operation`），降级为
    /// `calls_resolved_method`（C# 注释即以此为 invoker 身份）——与
    /// `bound_helper_folding::operation_of` 的降级一致。
    pub fn fold_interface_invokers(
        &mut self,
        method: SemanticMethod,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> VirtualDispatchFoldingResult {
        let assignments = Self::all_assignments(&method);
        let single_assignments = Self::single_assignments_from_all(&assignments);
        let declaring = method.method.declaring_type.clone();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        let mut site = StackArgumentSite::default();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            let mut changed = false;
            for index in 0..block.statements.len() {
                let original = &block.statements[index];
                let statement = original.clone();
                // 只在真有 invoker 形状的语句上备栈实参表（C# TryRewriteInvoker 内部才收集）。
                let has_invoker = SemanticExpressionWalk::any_statement(&statement, &mut |node| {
                    matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, calls_resolved_method: true, .. } if name.as_ref() == "call.unknown")
                });
                if !has_invoker {
                    if let Some(out) = statements.as_mut() {
                        out.push(original.clone());
                    }
                    continue;
                }
                let extras: Vec<SemanticExpression> = self.collect_frame_passed_aggregates(
                    &mut site,
                    &method,
                    Some(block),
                    index,
                    &single_assignments,
                    abi,
                );

                // 顶层 Assign / Expression 保持同步更新结果局部类型；Return 与被包裹的走嵌套映射。
                let top_value: Option<ExprRef> = match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        Some(value.clone())
                    }
                    SemanticStatementKind::Expression { value } => Some(value.clone()),
                    _ => None,
                };
                if let Some(top) = top_value
                    .as_ref()
                    .filter(|v| matches!(v.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }))
                    && let Some(top_call) = self.try_rewrite_invoker(
                        top,
                        &single_assignments,
                        &assignments,
                        resolver,
                        abi,
                        &extras,
                        &site,
                        &declaring,
                    )
                {
                    let next = match &statement.kind {
                        SemanticStatementKind::Assign { target, .. } => {
                            let new_target =
                                if !matches!(top_call.ty, TypeConstraint::Unknown { .. }) {
                                    let mut local = (**target).clone();
                                    local.ty = top_call.ty.clone();
                                    Arc::new(local)
                                } else {
                                    target.clone()
                                };
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: new_target,
                                    value: top_call,
                                },
                                evidence: statement.evidence.clone(),
                            }
                        }
                        SemanticStatementKind::Expression { .. } => SemanticStatement {
                            kind: SemanticStatementKind::Expression { value: top_call },
                            evidence: statement.evidence.clone(),
                        },
                        _ => statement.clone(),
                    };
                    let out = statements.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..index].iter().cloned());
                        prefix
                    });
                    out.push(next);
                    changed = true;
                    folded += 1;
                    continue;
                }

                let local_folded = std::cell::Cell::new(0);
                let mapped = SemanticExpressionMap::map_statement(&statement, &|expr| {
                    if matches!(expr.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                        && let Some(nested_call) = self.try_rewrite_invoker(
                            &expr,
                            &single_assignments,
                            &assignments,
                            resolver,
                            abi,
                            &extras,
                            &site,
                            &declaring,
                        )
                    {
                        local_folded.set(local_folded.get() + 1);
                        return nested_call;
                    }
                    expr
                });
                let local_folded = local_folded.get();
                if local_folded > 0 {
                    let out = statements.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..index].iter().cloned());
                        prefix
                    });
                    out.push(mapped);
                    changed = true;
                    folded += local_folded;
                } else if let Some(out) = statements.as_mut() {
                    out.push(original.clone());
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements.unwrap_or_default()),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if rewritten.is_empty() {
            VirtualDispatchFoldingResult { method, folded: 0 }
        } else {
            VirtualDispatchFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    /// C# `TryRewriteInvoker`（FoldInterfaceInvokers 266–309 的局部函数）。
    fn try_rewrite_invoker(
        &self,
        invoker: &ExprRef,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
        site: &StackArgumentSite,
        declaring: &TypeKey,
    ) -> Option<ExprRef> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            calls_resolved_method,
            structure_return,
            ..
        } = &invoker.kind
        else {
            return None;
        };
        if name.as_ref() != "call.unknown"
            || !calls_resolved_method
            || arguments.len() < 3
            || invoker.runtime_operation()
                != Some(super::runtime_operations::RuntimeOperation::Interface)
        {
            return None;
        }
        let named = Self::interface_of(
            &Arc::new(arguments[1].clone()),
            single_assignments,
            Some(assignments),
        )?;
        let slot = Self::small_constant(&arguments[2])?;
        let resolved = resolver.resolve_interface_method_ctx(&named.0, slot, Some(declaring))?;
        if resolved.is_static == Some(true) {
            return None;
        }
        let info = self.inflate(resolved, named.1.as_ref());
        let receiver = Arc::new(arguments[0].clone());
        let remaining: Vec<SemanticExpression> = arguments[3..].to_vec();
        let user_arguments =
            self.bind_packed_user_arguments(&remaining, &info, single_assignments, abi, extras)?;
        if user_arguments.len() as i32 != info.parameter_count {
            return None;
        }
        let ty = info
            .return_type
            .clone()
            .unwrap_or_else(|| invoker.ty.clone());
        let structure_return =
            IndirectResultAbi::admit(info.return_type.as_ref(), structure_return.clone(), abi);
        let _ = site;
        Some(Self::named_call(
            &info,
            Some(receiver),
            user_arguments,
            CallDispatch::Interface,
            ty,
            &invoker.evidence,
            structure_return,
        ))
    }

    /// 具名调用结点（C# `SemanticExpression.Call(...)` 构造，FoldInterfaceInvokers 及
    /// 各 TryFold* 共用）。
    pub(crate) fn named_call(
        info: &DispatchMethodInfo,
        receiver: Option<ExprRef>,
        arguments: Arc<[SemanticExpression]>,
        dispatch: CallDispatch,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
        structure_return: Option<ExprRef>,
    ) -> ExprRef {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(info.method.clone()),
                display_name: info.name.clone(),
                receiver,
                arguments,
                dispatch,
                parameter_types: info.parameter_types.clone(),
                structure_return,
                inlined_accessor: InlinedAccessorKind::None,
                inlined_field: None,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: false,
                instance_value_return: None,
                usage_instance: None,
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            },
            ty,
            evidence: evidence.clone(),
        })
    }

    /// C# `RegisterValueParameters`（97–108）：声明成按值传的值类型形参里，
    /// 整颗装在通用寄存器里的那些（AAPCS64 C.12–C.14）。
    pub fn register_value_parameters(
        method: &SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Option<IndexSet<i32>> {
        let abi = abi?;
        let mut set = IndexSet::new();
        for (index, parameter) in method.parameters.iter().enumerate() {
            let index = index as i32;
            if index < 0 {
                continue;
            }
            let TypeConstraint::ManagedValue { ty: key, .. } = &parameter.ty else {
                continue;
            };
            if !super::semantic_resolvers::AbiTypeKeys::is_fully_bound(key) {
                continue;
            }
            let Some(layout) = abi.try_classify_value_type_return(&parameter.ty) else {
                continue;
            };
            if layout.is_homogeneous_floating_aggregate() {
                continue;
            }
            if layout.size > 0 && layout.size <= 16 {
                set.insert(index);
            }
        }
        Some(set)
    }

    /// C# `IsFirstRegisterWord`（114–125）：形参寄存器里装的正是接收者
    /// （值类型形参第 0 字 = 其偏移 0 引用字段对应的寄存器）。
    /// NOTE(port): 已落地签名里 `register_parameters`/`instance_fields` 是实例字段；
    /// 本助手按当前实例的表判（C# 是实例方法）。
    pub fn is_first_register_word(
        &self,
        argument: &Arc<SemanticExpression>,
        receiver: &Arc<SemanticExpression>,
        context: &TypeKey,
    ) -> bool {
        let SemanticExpressionKind::Parameter { index, .. } = &argument.kind else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: structure, .. } = &argument.ty else {
            return false;
        };
        if !self.register_parameters.contains(index) {
            return false;
        }
        let SemanticExpressionKind::Field {
            key: field_key,
            receiver: Some(field_receiver),
            is_static: false,
        } = &receiver.kind
        else {
            return false;
        };
        if !matches!(receiver.ty, TypeConstraint::ManagedReference { .. }) {
            return false;
        }
        let SemanticExpressionKind::Parameter { index: holder, .. } = &field_receiver.kind else {
            return false;
        };
        if holder != index {
            return false;
        }
        let Some(fields) = &self.instance_fields else {
            return false;
        };
        match fields.find_instance_field(structure, 0, Some(context)) {
            Some(first) => first.key == *field_key,
            None => false,
        }
    }

    /// 寄存器定义表：局部 id → 写它的表达式（C# 供 DelegateInvoke / MethodInfo 共用）。
    pub fn collect_register_definitions(
        method: &SemanticMethod,
    ) -> IndexMap<i32, Vec<Arc<SemanticExpression>>> {
        let mut definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let khymics_core::ir::SemanticStatementKind::Assign { target, value } =
                &statement.kind
                && Self::is_simd_register(target)
                && let khymics_core::ir::SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                definitions.entry(*id).or_default().push(value.clone());
            }
        }
        definitions
    }

    pub(crate) fn unwrap(
        expression: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..8 {
            if let khymics_core::ir::SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = assignments.get(id)
            {
                current = definition.clone();
                continue;
            }
            return current;
        }
        current
    }

    fn holds_only_a_lane_somewhere(
        argument: &Arc<SemanticExpression>,
        registers: Option<&IndexMap<i32, Vec<Arc<SemanticExpression>>>>,
    ) -> bool {
        Self::is_simd_register(argument)
            && matches!(&argument.kind, khymics_core::ir::SemanticExpressionKind::Local { id, .. }
            if registers.is_some_and(|registers| registers.get(id).is_some_and(|values| {
                values.len() > 1
                    && values.iter().any(|value| {
                        !matches!(value.ty, khymics_core::ir::TypeConstraint::ManagedValue { .. })
                            && !matches!(value.kind, khymics_core::ir::SemanticExpressionKind::NewObject { .. })
                    })
            })))
    }

    /// C# `InterfaceSlotMethod(methodInfo, receiver, declaring, assignments, resolver)`.
    pub fn interface_slot_method_full(
        method_info: &Arc<SemanticExpression>,
        receiver: &Arc<SemanticExpression>,
        declaring: &TypeKey,
        assignments: &SingleAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
    ) -> Option<DispatchMethodInfo> {
        let receiver_key = Self::receiver_key(receiver)?;
        let read = Self::unwrap(method_info, assignments);
        let data: Option<ExprRef> = match &read.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.unknown" && arguments.len() == 2 => {
                if Self::small_constant(&arguments[1]) == Some(8) {
                    Some(Arc::new(arguments[0].clone()))
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part" && !arguments.is_empty() => {
                if arguments.len() >= 2 && Self::small_constant(&arguments[1]) == Some(1) {
                    let pair = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name: pair_name,
                        arguments: pair_arguments,
                        ..
                    } = &pair.kind
                        && pair_name.as_ref() == "load.compound"
                        && !pair_arguments.is_empty()
                        && (pair_arguments.len() == 1
                            || Self::small_constant(&pair_arguments[1]) == Some(0))
                    {
                        Some(Arc::new(pair_arguments[0].clone()))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        let data = data?;
        let empty_all: AllAssignmentsMap = IndexMap::new();
        let (interface_name, slot, closed) = Self::try_trace_interface_resolve(
            &data,
            receiver_key,
            assignments,
            &empty_all,
            resolver.dispatch_layout(),
            &mut HashSet::default(),
        )?;
        if interface_name.is_empty() {
            return None;
        }
        let resolved =
            resolver.resolve_interface_method_ctx(&interface_name, slot, Some(declaring))?;
        let mut run = VirtualDispatchFolding::new();
        run.instance_fields = resolver.instance_fields();
        Some(run.inflate(resolved, closed.as_ref()))
    }

    /// C# `VtableSlotMethod(methodInfo, receiver, declaring, assignments, resolver)`.
    pub fn vtable_slot_method_full(
        method_info: &Arc<SemanticExpression>,
        receiver: &Arc<SemanticExpression>,
        declaring: &TypeKey,
        assignments: &SingleAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
    ) -> Option<DispatchMethodInfo> {
        let layout = resolver.dispatch_layout()?;
        if !(layout.vtable > 0 && layout.interface_offset_pair_size > 0) {
            return None;
        }
        let mut read = Self::unwrap(method_info, assignments);
        let mut half: i64 = 0;
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &read.kind
            && name.as_ref() == "load.compound_part"
            && !arguments.is_empty()
        {
            if arguments.len() < 2 || Self::small_constant(&arguments[1]) != Some(1) {
                return None;
            }
            read = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
            half = 8;
        }
        let (basis, offset) = Self::try_memory_offset(&read, assignments)?;
        if !Self::is_klass_of(&basis, receiver, assignments) {
            return None;
        }
        let delta = offset + half - layout.vtable - 8;
        if delta < 0 || delta % layout.interface_offset_pair_size != 0 {
            return None;
        }
        let slot = delta / layout.interface_offset_pair_size;
        if slot >= u16::MAX as i64 {
            return None;
        }
        let mut run = VirtualDispatchFolding::new();
        run.instance_fields = resolver.instance_fields();
        let declared = Self::receiver_declared_type(
            receiver,
            declaring,
            assignments,
            resolver.instance_fields().as_deref(),
            resolver_named(resolver),
        );
        run.resolve_virtual_on_receiver(receiver, declared.as_ref(), slot as i32, resolver)
    }

    /// C# `VtableSlotMethodMerged(methodInfo, receiver, declaring, assignments, allAssignments, resolver)`.
    pub fn vtable_slot_method_merged_full(
        method_info: &Arc<SemanticExpression>,
        receiver: &Arc<SemanticExpression>,
        declaring: &TypeKey,
        assignments: &SingleAssignmentsMap,
        all_assignments: &AllAssignmentsMap,
        resolver: &dyn IVirtualDispatchResolver,
    ) -> Option<DispatchMethodInfo> {
        let layout = resolver.dispatch_layout()?;
        if !(layout.vtable > 0 && layout.interface_offset_pair_size > 0) {
            return None;
        }
        let SemanticExpressionKind::Local {
            id: method_local, ..
        } = &method_info.kind
        else {
            return None;
        };
        let method_defs = all_assignments.get(method_local)?;
        if method_defs.len() < 2 {
            return None;
        }
        let receiver_defs_owned: Vec<ExprRef>;
        let receiver_defs: &[ExprRef] = if let SemanticExpressionKind::Local {
            id: receiver_local,
            ..
        } = &receiver.kind
            && let Some(defs) = all_assignments.get(receiver_local)
            && !defs.is_empty()
        {
            defs.as_slice()
        } else {
            receiver_defs_owned = vec![receiver.clone()];
            &receiver_defs_owned
        };
        let mut common_slot: Option<i64> = None;
        for def in method_defs {
            let mut read = Self::unwrap(def, assignments);
            let mut half: i64 = 0;
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &read.kind
                && name.as_ref() == "load.compound_part"
                && !arguments.is_empty()
            {
                if arguments.len() < 2 || Self::small_constant(&arguments[1]) != Some(1) {
                    return None;
                }
                read = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
                half = 8;
            }
            let (basis, offset) = Self::try_memory_offset(&read, assignments)?;
            let delta = offset + half - layout.vtable - 8;
            if delta < 0 || delta % layout.interface_offset_pair_size != 0 {
                return None;
            }
            if !receiver_defs
                .iter()
                .any(|arm| Self::is_klass_of(&basis, arm, assignments))
            {
                return None;
            }
            let slot = delta / layout.interface_offset_pair_size;
            if slot >= u16::MAX as i64 {
                return None;
            }
            if let Some(prev) = common_slot
                && prev != slot
            {
                return None;
            }
            common_slot = Some(slot);
        }
        let resolved_slot = common_slot?;
        let mut common_type: Option<TypeKey> = None;
        for arm in receiver_defs {
            let arm_type = Self::receiver_declared_type(
                arm,
                declaring,
                assignments,
                resolver.instance_fields().as_deref(),
                resolver_named(resolver),
            )?;
            match &common_type {
                None => common_type = Some(arm_type),
                Some(seen) if !TypeKey::same_definition(seen, &arm_type) => return None,
                _ => {}
            }
        }
        let common_type = common_type?;
        let mut run = VirtualDispatchFolding::new();
        run.instance_fields = resolver.instance_fields();
        run.resolve_virtual_on_receiver(
            receiver,
            Some(&common_type),
            resolved_slot as i32,
            resolver,
        )
    }

    /// C# `BindNativeCall(call, info, abi, fields)`（5322–5346）：extern（icall）本机函数按寄存器绑定。
    pub fn bind_native_call(
        call: &Arc<SemanticExpression>,
        info: &DispatchMethodInfo,
        abi: Option<&dyn AbiLayoutClassifier>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<(Option<ExprRef>, Arc<[SemanticExpression]>)> {
        let is_static = info.is_static?;
        let mut run = VirtualDispatchFolding::new();
        let arguments =
            run.try_extract_by_registers(call, info, abi, !is_static, false, None, fields, None)?;
        if is_static {
            return Some((None, arguments));
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: call_arguments,
            argument_registers,
            ..
        } = &call.kind
        else {
            return None;
        };
        let at = argument_registers
            .iter()
            .position(|reg| reg.as_ref() == "x0")?;
        Some((Some(Arc::new(call_arguments[at].clone())), arguments))
    }

    /// C# `TryExtractByRegisters`（5348–5545）。栈形参经
    /// `StackArgumentSite`（`virtual_dispatch_folding_stack_arguments`，背后是
    /// `OutgoingArea`/`StackArgumentBinding`）取值；无 site 时与 C# 的
    /// `t_stackArguments == null` 一样放弃并记 `"stack"`。
    fn try_extract_by_registers(
        &mut self,
        call: &Arc<SemanticExpression>,
        info: &DispatchMethodInfo,
        abi: Option<&dyn AbiLayoutClassifier>,
        has_this: bool,
        has_runtime_method: bool,
        assignments: Option<&SingleAssignmentsMap>,
        fields_override: Option<&dyn IInstanceFieldLookup>,
        stack_site: Option<&StackArgumentSite>,
    ) -> Option<Arc<[SemanticExpression]>> {
        let abi = abi?;
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: _call_name,
            arguments: call_arguments,
            argument_registers,
            float_registers,
            ..
        } = &call.kind
        else {
            return None;
        };
        if argument_registers.is_empty()
            || argument_registers.len() != call_arguments.len()
            || info.parameter_types.len() as i32 != info.parameter_count
        {
            return None;
        }
        if info.parameter_types.iter().any(|ty| {
            matches!(
                ty,
                TypeConstraint::Unknown { .. } | TypeConstraint::ManagedReference { ty: None, .. }
            )
        }) {
            return None;
        }
        let mut by_register: HashMap<String, ExprRef> = HashMap::default();
        for (index, register) in argument_registers.iter().enumerate() {
            by_register
                .entry(register.to_string())
                .or_insert_with(|| Arc::new(call_arguments[index].clone()));
        }
        if !float_registers.is_empty() {
            for (index, hole) in float_registers.iter().enumerate() {
                let arc = Arc::new(hole.clone());
                if !SemanticExpression::is_float_register_hole(&arc) {
                    by_register.entry(format!("v{}", index)).or_insert(arc);
                }
            }
        }
        let parameters: Vec<khymics_frontend::disasm::aapcs64_models::Aapcs64Parameter> = info
            .parameter_types
            .iter()
            .enumerate()
            .map(|(index, ty)| {
                khymics_frontend::disasm::aapcs64_models::Aapcs64Parameter::new(
                    format!("p{}", index),
                    abi.classify_parameter(ty),
                )
            })
            .collect();
        let signature = khymics_frontend::disasm::aapcs64_models::Aapcs64MethodSignature {
            return_type: khymics_frontend::disasm::aapcs64_models::Aapcs64Type::void(),
            parameters,
            has_this,
            has_runtime_method,
            has_shared_generic_return: false,
        };
        let layout =
            khymics_frontend::disasm::call_abi::classify(&signature);
        let mut builder: Vec<SemanticExpression> =
            Vec::with_capacity(info.parameter_count.max(0) as usize);
        let mut user = 0usize;
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind
                != khymics_frontend::disasm::aapcs64_models::Aapcs64HiddenArgumentKind::None
            {
                continue;
            }
            let declared = info.parameter_types[user].clone();
            user += 1;
            let location = &parameter.location;
            use khymics_frontend::disasm::aapcs64_models::Aapcs64LocationKind;
            if matches!(
                location.kind,
                Aapcs64LocationKind::Stack | Aapcs64LocationKind::IndirectStack
            ) && location.stack_offset.is_some()
            {
                let slot_size = if location.kind == Aapcs64LocationKind::IndirectStack {
                    8
                } else {
                    location.size
                };
                let stacked = stack_site.and_then(|site| {
                    self.stack_argument(
                        site,
                        &declared,
                        location.stack_offset.unwrap(),
                        slot_size,
                        Some(abi),
                        &call.evidence,
                    )
                });
                match stacked {
                    Some(stacked) => {
                        builder.push(stacked);
                        continue;
                    }
                    None => return self.abi_give_up(info, "stack"),
                }
            }
            if !matches!(
                location.kind,
                Aapcs64LocationKind::GeneralRegisters
                    | Aapcs64LocationKind::VectorRegisters
                    | Aapcs64LocationKind::IndirectGeneralRegister
            ) || location.registers.is_empty()
            {
                return self.abi_give_up(info, "location");
            }
            let mut values: Vec<ExprRef> = Vec::with_capacity(location.registers.len());
            for register in &location.registers {
                let Some(value) = by_register.get(register.as_str()) else {
                    return self.abi_give_up(info, "missing");
                };
                // VirtualInvokeData.method（与 methodPtr 成对取出的隐藏 MethodInfo*）绝不能充当用户形参。
                if let Some(defs) = assignments
                    && call_arguments.len() >= 2
                    && Self::is_hidden_method_info(
                        value,
                        &Arc::new(call_arguments[call_arguments.len() - 1].clone()),
                        defs,
                    )
                {
                    return self.abi_give_up(info, "hidden-methodinfo");
                }
                values.push(value.clone());
            }
            if values.len() == 1 {
                builder.push((*values[0]).clone());
                continue;
            }
            if let TypeConstraint::ManagedValue { ty: value_type, .. } = &declared
                && let TypeConstraint::ManagedValue { ty: carried, .. } = &values[0].ty
                && TypeKey::same_definition(carried, value_type)
            {
                let is_single_lane = location.kind == Aapcs64LocationKind::VectorRegisters
                    && match assignments {
                        Some(defs) => Self::is_single_lane_register(&values[0], defs, None),
                        None => Self::holds_only_a_lane_somewhere(&values[0], None),
                    };
                if !is_single_lane {
                    builder.push((*values[0]).clone());
                    continue;
                }
            }
            if values.len() == 2
                && location.kind == Aapcs64LocationKind::GeneralRegisters
                && let TypeConstraint::ManagedValue { ty: pair_type, .. } = &declared
                && let Some(pair_fields) = fields_override.or(self.instance_fields.as_deref())
            {
                let context = self
                    .context_type
                    .clone()
                    .unwrap_or_else(|| info.method.declaring_type.clone());
                let whole = match assignments {
                    Some(defs) => {
                        RegisterValueConstructionFolding::whole_of_lane_pair_with_definitions(
                            &values[0],
                            &values[1],
                            pair_type,
                            pair_fields,
                            &context,
                            defs,
                        )
                    }
                    None => RegisterValueConstructionFolding::whole_of_lane_pair(
                        &values[0],
                        &values[1],
                        pair_type,
                        pair_fields,
                        &context,
                    ),
                };
                if let Some(whole) = whole {
                    builder.push((*whole).clone());
                    continue;
                }
            }
            if location.kind == Aapcs64LocationKind::VectorRegisters {
                if location.registers[0] == "v0"
                    && let Some(returned) = Self::returned_in_place(&values)
                {
                    if let TypeConstraint::ManagedValue { ty: wanted, .. } = &declared
                        && let Some(producers) =
                            self.register_definitions.get(&returned_id(&returned))
                        && producers.len() == 1
                        && producers[0].ty == declared
                        && matches!(&producers[0].kind, SemanticExpressionKind::Call { .. })
                        && let TypeConstraint::ManagedValue { ty: produced, .. } = &producers[0].ty
                        && TypeKey::same_definition(produced, wanted)
                    {
                        let mut local = (*returned).clone();
                        local.ty = declared.clone();
                        builder.push(local);
                        continue;
                    }
                    return self.abi_give_up(info, "producer");
                }
                let lanes: Vec<SemanticExpression> = values
                    .iter()
                    .map(|value| SemanticExpression::clone(value.as_ref()))
                    .collect();
                let Some(packed) = HfaValuePacking::try_pack_register_lanes(
                    &lanes,
                    &declared,
                    Some(abi),
                    &call.evidence,
                    true,
                ) else {
                    return self.abi_give_up(info, "hfa");
                };
                builder.push((*packed).clone());
                continue;
            }
            if values.len() != 2 {
                return self.abi_give_up(info, "pair");
            }
            let Some(fields) = fields_override.or(self.instance_fields.as_deref()) else {
                return self.abi_give_up(info, "pair");
            };
            let Some(packed) = IntegerAggregateArgumentPacking::try_pack(
                &declared,
                location.size,
                &values[0],
                &values[1],
                fields,
                None,
                &call.evidence,
            ) else {
                return self.abi_give_up(info, "pair");
            };
            builder.push((*packed).clone());
        }
        if builder.len() as i32 != info.parameter_count {
            return self.abi_give_up(info, "count");
        }
        Some(Arc::from(builder))
    }

    /// C# `ReturnedInPlace`（5551–5568）。
    fn returned_in_place(lanes: &[ExprRef]) -> Option<ExprRef> {
        if lanes.len() < 2 {
            return None;
        }
        let SemanticExpressionKind::Local { id, .. } = &lanes[0].kind else {
            return None;
        };
        let result_id = *id;
        for (index, lane) in lanes.iter().enumerate().skip(1) {
            let SemanticExpressionKind::Unknown { reason, .. } = &lane.kind else {
                return None;
            };
            if LateHfaReturnElementFolding::producer_element(reason)
                != Some((result_id, index as i32))
            {
                return None;
            }
        }
        Some(lanes[0].clone())
    }

    /// C# `ResolveVirtualOnReceiver`（1897–1914）。
    pub(crate) fn resolve_virtual_on_receiver(
        &self,
        receiver: &Arc<SemanticExpression>,
        receiver_type: Option<&TypeKey>,
        slot: i32,
        resolver: &dyn IVirtualDispatchResolver,
    ) -> Option<DispatchMethodInfo> {
        let system_object = TypeKey::new(
            SYSTEM_OBJECT_ASSEMBLY,
            SYSTEM_OBJECT_NAMESPACE,
            SYSTEM_OBJECT_NAME,
        );
        let system_array = TypeKey::new(
            SYSTEM_ARRAY_ASSEMBLY,
            SYSTEM_ARRAY_NAMESPACE,
            SYSTEM_ARRAY_NAME,
        );
        match receiver_type {
            Some(known) => self
                .resolve_virtual_on_type(receiver, known, slot, resolver)
                .or_else(|| {
                    if Self::is_generic_parameter(known)
                        && let Some(fields) = &self.instance_fields
                        && let Some(constraint) = fields.constraint_class_of(known)
                    {
                        return self.resolve_virtual_on_type(receiver, &constraint, slot, resolver);
                    }
                    None
                })
                .or_else(|| {
                    if Self::is_generic_parameter(known) {
                        resolver.resolve_virtual_method(&system_object, slot)
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    if ManagedArrayType::is_array_key(known) {
                        resolver.resolve_virtual_method(&system_array, slot)
                    } else {
                        None
                    }
                }),
            None => resolver.resolve_virtual_method(&system_object, slot),
        }
    }

    /// C# `ResolveVirtualOnType`（1923–1948）。
    fn resolve_virtual_on_type(
        &self,
        receiver: &Arc<SemanticExpression>,
        static_type: &TypeKey,
        slot: i32,
        resolver: &dyn IVirtualDispatchResolver,
    ) -> Option<DispatchMethodInfo> {
        // 实例方法里的 this 一定是声明类型的实例：它自己的基类链上有这个槽，那就是 callvirt 的目标。
        if matches!(
            &receiver.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) && let Some(own) = resolver.resolve_virtual_method_on_own_chain(static_type, slot)
        {
            return Some(self.inflate(own, Some(static_type)));
        }
        let narrowed = Self::type_key_of(receiver).filter(|key| !key.name.is_empty());
        if let Some(narrowed) = narrowed
            && !TypeKey::same_definition(&narrowed, static_type)
            && self
                .instance_fields
                .as_ref()
                .and_then(|fields| fields.is_assignable_to(&narrowed, static_type, None))
                == Some(true)
            && resolver
                .resolve_virtual_method_along_chain(static_type, slot)
                .is_none()
            && let Some(precise) = resolver.resolve_virtual_method_along_chain(&narrowed, slot)
        {
            return Some(self.inflate(precise, Some(&narrowed)));
        }
        resolver
            .resolve_virtual_method(static_type, slot)
            .map(|resolved| self.inflate(resolved, Some(static_type)))
    }

    /// C# `Inflate`（4270–4298）。
    pub(crate) fn inflate(
        &self,
        info: DispatchMethodInfo,
        closed: Option<&TypeKey>,
    ) -> DispatchMethodInfo {
        let Some(instance) = closed else {
            return info;
        };
        let Some(fields) = &self.instance_fields else {
            return info;
        };
        let mut instance_key = instance.clone();
        if !TypeKey::same_definition(&instance_key, &info.method.declaring_type) {
            if info.method.declaring_type.arity() <= 0 {
                return info;
            }
            match IMethodReturnTypeLookup::closed_supertype(
                &ReturnsFromFields(fields.as_ref()),
                &instance_key,
                &info.method.declaring_type.definition(),
            ) {
                Some(inherited) => instance_key = inherited,
                None => return info,
            }
        }
        let mut method = info.method.clone();
        method.declaring_type = instance_key;
        let return_type = if info.returns_void {
            None
        } else {
            fields.method_return_type(&method)
        };
        let parameter_types = match fields.method_parameter_types(&method) {
            Some(parameters) if parameters.len() as i32 == info.parameter_count => parameters,
            _ => info.parameter_types.clone(),
        };
        DispatchMethodInfo {
            method,
            return_type: return_type.or_else(|| info.return_type.clone()),
            parameter_types,
            ..info
        }
    }

    /// C# `IsGenericParameter`（1951–1956）。
    fn is_generic_parameter(ty: &TypeKey) -> bool {
        ty.assembly.is_empty()
            && ty.namespace.is_empty()
            && ty.generic_arguments.is_empty()
            && !ty.name.contains('.')
            && !ty.name.contains('`')
    }

    /// C# `TryTraceInterfaceResolve`（3752–3834）。
    fn try_trace_interface_resolve(
        expression: &Arc<SemanticExpression>,
        receiver_key: i32,
        single_assignments: &SingleAssignmentsMap,
        all_assignments: &AllAssignmentsMap,
        layout: Option<InterfaceDispatchFacts>,
        visiting: &mut HashSet<i32>,
    ) -> Option<(String, i32, Option<TypeKey>)> {
        let mut current = expression.clone();
        for _ in 0..12 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if !visiting.insert(*id) {
                        return None;
                    }
                    if let Some(definition) = single_assignments.get(id) {
                        current = definition.clone();
                        continue;
                    }
                    if let Some(values) = all_assignments.get(id)
                        && values.len() == 1
                    {
                        current = values[0].clone();
                        continue;
                    }
                    if let Some(values) = all_assignments.get(id)
                        && values.len() > 1
                        && let Some(shared) = Self::try_common_resolve(
                            values,
                            receiver_key,
                            single_assignments,
                            all_assignments,
                            layout,
                            visiting,
                        )
                    {
                        return Some(shared);
                    }
                    return None;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.compound_part" | "load.compound")
                    && !arguments.is_empty() =>
                {
                    current = Arc::new(arguments[0].clone());
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "call.unknown" && arguments.len() >= 3 => {
                    let call = current.clone();
                    if let Some(matched) = Self::match_interface_resolve(
                        &call,
                        receiver_key,
                        single_assignments,
                        all_assignments,
                    ) {
                        return Some(matched);
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    /// C# `TryCommonResolve`（4035–4116）。
    fn try_common_resolve(
        values: &[ExprRef],
        receiver_key: i32,
        single_assignments: &SingleAssignmentsMap,
        all_assignments: &AllAssignmentsMap,
        layout: Option<InterfaceDispatchFacts>,
        visiting: &mut HashSet<i32>,
    ) -> Option<(String, i32, Option<TypeKey>)> {
        let mut name: Option<String> = None;
        let mut slot: Option<i32> = None;
        let mut closed: Option<TypeKey> = None;
        let mut closed_agreed = true;
        for value in values {
            if let Some((found_name, found_slot, found_closed)) = Self::try_trace_interface_resolve(
                value,
                receiver_key,
                single_assignments,
                all_assignments,
                layout,
                visiting,
            ) {
                if found_name.is_empty() {
                    return None;
                }
                match &name {
                    None => {
                        name = Some(found_name);
                        closed = found_closed.clone();
                    }
                    Some(seen) if *seen != found_name => return None,
                    _ => {}
                }
                if found_closed != closed && name.is_some() {
                    // C# 比较 `foundClosed != closed`（TypeKey? 结构相等）。
                    if !same_option_key(&found_closed, &closed) {
                        closed_agreed = false;
                    }
                }
                match slot {
                    None => slot = Some(found_slot),
                    Some(seen) if seen != found_slot => return None,
                    _ => {}
                }
                continue;
            }
            if let (Some(_layout), Some(fast_slot)) = (
                layout,
                layout.and_then(|facts| Self::try_fast_path_slot(value, facts, single_assignments)),
            ) {
                match slot {
                    None => slot = Some(fast_slot),
                    Some(seen) if seen != fast_slot => return None,
                    _ => {}
                }
                continue;
            }
            return None;
        }
        let name = name?;
        if name.is_empty() {
            return None;
        }
        let slot = slot?;
        Some((name, slot, if closed_agreed { closed } else { None }))
    }

    /// C# `TryFastPathSlot`（4123–4129）。
    fn try_fast_path_slot(
        expression: &ExprRef,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
    ) -> Option<i32> {
        Self::find_interface_slot_addend(expression, layout, single_assignments, 0)
            .or_else(|| Self::find_relative_slot_in_sum(expression, layout, single_assignments))
            .or_else(|| Self::find_vtable_slot_constant(expression, layout, single_assignments, 0))
    }

    /// C# `MatchInterfaceResolve`（4005–4033）。
    pub(crate) fn match_interface_resolve(
        call: &Arc<SemanticExpression>,
        receiver_key: i32,
        single_assignments: &SingleAssignmentsMap,
        all_assignments: &AllAssignmentsMap,
    ) -> Option<(String, i32, Option<TypeKey>)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            calls_resolved_method,
            ..
        } = &call.kind
        else {
            return None;
        };
        if arguments.len() < 3 || *calls_resolved_method || name.as_ref() != "call.unknown" {
            return None;
        }
        // lowering 实参顺序随 ABI 猜测变化：有的是 (obj, iface, slot)，
        // 源码 helper 是 get_interface_invoke_data(slot, obj, iface)。
        if Self::receiver_key(&arguments[0]) == Some(receiver_key)
            && let Some(named) = Self::interface_of(
                &Arc::new(arguments[1].clone()),
                single_assignments,
                Some(all_assignments),
            )
            && let Some(slot) = Self::small_constant(&arguments[2])
        {
            return Some((named.0, slot, named.1));
        }
        if let Some(abi_slot) = Self::small_constant(&arguments[0])
            && Self::receiver_key(&arguments[1]) == Some(receiver_key)
            && let Some(abi_named) = Self::interface_of(
                &Arc::new(arguments[2].clone()),
                single_assignments,
                Some(all_assignments),
            )
        {
            return Some((abi_named.0, abi_slot, abi_named.1));
        }
        None
    }

    /// C# `InterfaceOf`（4182–4220）。
    pub(crate) fn interface_of(
        expression: &Arc<SemanticExpression>,
        single_assignments: &SingleAssignmentsMap,
        all_assignments: Option<&AllAssignmentsMap>,
    ) -> Option<(String, Option<TypeKey>)> {
        let mut current = expression.clone();
        for _ in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if let Some(repeated) =
                        Self::unique_assigned_interface(*id, single_assignments, all_assignments)
                    {
                        return Some(repeated);
                    }
                    match single_assignments.get(id) {
                        Some(definition) => current = definition.clone(),
                        None => return None,
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments: _, ..
                } => {
                    if let Some((assembly, full_name)) = try_parse_type_usage_name(name) {
                        if full_name.trim().is_empty() {
                            return None;
                        }
                        let closed = match &current.ty {
                            TypeConstraint::ManagedReference { ty: Some(key), .. }
                                if key.is_constructed() =>
                            {
                                Some(key.clone())
                            }
                            _ => None,
                        };
                        let _ = assembly;
                        return Some((full_name, closed));
                    }
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name: moved,
                        arguments,
                        ..
                    } = &current.kind
                    else {
                        return None;
                    };
                    if moved.starts_with("load.")
                        && !arguments.is_empty()
                        && arguments[1..]
                            .iter()
                            .all(|offset| SemanticConstants::try_int64(offset) == Some(0))
                    {
                        // metadata usage 有时先经一次 load.compound 之类的搬运才成为 klass 指针。
                        current = Arc::new(arguments[0].clone());
                        continue;
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    /// C# `UniqueAssignedInterface`（4222–4262）。
    fn unique_assigned_interface(
        local_id: i32,
        single_assignments: &SingleAssignmentsMap,
        all_assignments: Option<&AllAssignmentsMap>,
    ) -> Option<(String, Option<TypeKey>)> {
        let all_assignments = all_assignments?;
        let values = all_assignments.get(&local_id)?;
        if values.len() < 2 {
            return None;
        }
        let mut found: Option<(String, Option<TypeKey>)> = None;
        for value in values {
            if let SemanticExpressionKind::Local { id, .. } = &value.kind
                && *id == local_id
            {
                return None;
            }
            let named = Self::interface_of(value, single_assignments, None)?;
            match &found {
                None => found = Some(named),
                Some(seen) => {
                    if seen.0 != named.0 {
                        return None;
                    }
                    if !same_option_key(&seen.1, &named.1) {
                        found = Some((seen.0.clone(), None));
                    }
                }
            }
        }
        found
    }

    /// C# `FindVtableSlotConstant`（4848–4890）。
    fn find_vtable_slot_constant(
        expression: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
        depth: i32,
    ) -> Option<i32> {
        if depth > 12 {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => match single_assignments.get(id) {
                Some(definition) => Self::find_vtable_slot_constant(
                    definition,
                    layout,
                    single_assignments,
                    depth + 1,
                ),
                None => None,
            },
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(raw) = Self::binary_addend_constant(left, right)
                    && raw >= layout.vtable as i32
                    && let Some(constant_slot) = Self::slot_from_vtable_offset(raw, layout)
                {
                    return Some(constant_slot);
                }
                Self::find_vtable_slot_constant(left, layout, single_assignments, depth + 1)
                    .or_else(|| {
                        Self::find_vtable_slot_constant(
                            right,
                            layout,
                            single_assignments,
                            depth + 1,
                        )
                    })
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    if let Some(slot) = Self::find_vtable_slot_constant(
                        &Arc::new(argument.clone()),
                        layout,
                        single_assignments,
                        depth + 1,
                    ) {
                        return Some(slot);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// C# `BinaryAddendConstant`（4892–4907）。
    fn binary_addend_constant(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
    ) -> Option<i32> {
        if let SemanticExpressionKind::Constant { value, .. } = &right.kind
            && let Some(value) = try_convert_to_int(value)
        {
            return Some(value);
        }
        if let SemanticExpressionKind::Constant { value, .. } = &left.kind
            && let Some(value) = try_convert_to_int(value)
        {
            return Some(value);
        }
        None
    }

    /// C# `SlotFromVtableOffset`（4909–4937）。
    fn slot_from_vtable_offset(raw: i32, layout: InterfaceDispatchFacts) -> Option<i32> {
        if layout.interface_offset_pair_size <= 0 || (raw as i64) < layout.vtable {
            return None;
        }
        let delta = raw as i64 - layout.vtable;
        // 画像里的 vtable 基址本身不是槽号。
        if delta == 0 {
            return None;
        }
        let pair = layout.interface_offset_pair_size;
        if delta % pair == 0 {
            let slot = delta / pair;
            return (0..u16::MAX as i64).contains(&slot).then_some(slot as i32);
        }
        if delta >= 8 && (delta - 8) % pair == 0 {
            let slot = (delta - 8) / pair;
            return (0..u16::MAX as i64).contains(&slot).then_some(slot as i32);
        }
        None
    }

    /// C# `FindInterfaceSlotAddend`（4945–4977）。
    fn find_interface_slot_addend(
        expression: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
        depth: i32,
    ) -> Option<i32> {
        if depth > 12 || layout.interface_offset_pair_size <= 0 {
            return None;
        }
        if Self::contains_additive_constant(expression, layout.vtable, single_assignments, 0)
            && let Some(slot) =
                Self::try_slot_from_shifted_pair_offset(expression, layout, single_assignments, 0)
        {
            return Some(slot);
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => match single_assignments.get(id) {
                Some(definition) => Self::find_interface_slot_addend(
                    definition,
                    layout,
                    single_assignments,
                    depth + 1,
                ),
                None => None,
            },
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::find_interface_slot_addend(left, layout, single_assignments, depth + 1)
                    .or_else(|| {
                        Self::find_interface_slot_addend(
                            right,
                            layout,
                            single_assignments,
                            depth + 1,
                        )
                    })
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    if let Some(slot) = Self::find_interface_slot_addend(
                        &Arc::new(argument.clone()),
                        layout,
                        single_assignments,
                        depth + 1,
                    ) {
                        return Some(slot);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// C# `TrySlotFromShiftedPairOffset`（4979–5029）。
    pub(crate) fn try_slot_from_shifted_pair_offset(
        expression: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
        depth: i32,
    ) -> Option<i32> {
        if depth > 12 {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => match single_assignments.get(id) {
                Some(definition) => Self::try_slot_from_shifted_pair_offset(
                    definition,
                    layout,
                    single_assignments,
                    depth + 1,
                ),
                None => None,
            },
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<" => {
                if let Some(bits) = Self::small_constant(right)
                    && (1i64 << bits) == layout.interface_offset_pair_size
                {
                    return Self::try_slot_from_pair_index(left, single_assignments, 0);
                }
                // C# switch 的 `when` 守卫不中时落到下一条 Binary 分支继续在左右找；
                // 不能在这里直接判死，否则无关的移位会挡住同式里别处的槽号。
                Self::try_slot_from_shifted_pair_offset(left, layout, single_assignments, depth + 1)
                    .or_else(|| {
                        Self::try_slot_from_shifted_pair_offset(
                            right,
                            layout,
                            single_assignments,
                            depth + 1,
                        )
                    })
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::try_slot_from_shifted_pair_offset(left, layout, single_assignments, depth + 1)
                    .or_else(|| {
                        Self::try_slot_from_shifted_pair_offset(
                            right,
                            layout,
                            single_assignments,
                            depth + 1,
                        )
                    })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.add" | "ptr.add") && arguments.len() == 2 => {
                Self::try_slot_from_pair_index(
                    &Arc::new(arguments[1].clone()),
                    single_assignments,
                    0,
                )
                .or_else(|| {
                    Self::try_slot_from_shifted_pair_offset(
                        &Arc::new(arguments[0].clone()),
                        layout,
                        single_assignments,
                        depth + 1,
                    )
                })
                .or_else(|| {
                    Self::try_slot_from_shifted_pair_offset(
                        &Arc::new(arguments[1].clone()),
                        layout,
                        single_assignments,
                        depth + 1,
                    )
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    if let Some(slot) = Self::try_slot_from_shifted_pair_offset(
                        &Arc::new(argument.clone()),
                        layout,
                        single_assignments,
                        depth + 1,
                    ) {
                        return Some(slot);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// C# `TrySlotFromPairIndex`（5031–5072）。
    pub(crate) fn try_slot_from_pair_index(
        expression: &Arc<SemanticExpression>,
        single_assignments: &SingleAssignmentsMap,
        depth: i32,
    ) -> Option<i32> {
        let mut current = expression.clone();
        for _ in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => match single_assignments.get(id) {
                    Some(definition) => current = definition.clone(),
                    None => return None,
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() == 1
                    && !arguments.is_empty() =>
                {
                    if !Self::is_object_klass_load(&current) {
                        return Some(0);
                    }
                    return None;
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add") => {
                    if let Some(left_const) = Self::small_constant(left)
                        && Self::is_pair_offset_load(right, single_assignments, depth + 1)
                    {
                        return Some(left_const);
                    }
                    if let Some(right_const) = Self::small_constant(right)
                        && Self::is_pair_offset_load(left, single_assignments, depth + 1)
                    {
                        return Some(right_const);
                    }
                    return Self::try_slot_from_pair_index(left, single_assignments, depth + 1)
                        .or_else(|| {
                            Self::try_slot_from_pair_index(right, single_assignments, depth + 1)
                        });
                }
                _ => {
                    return if Self::is_pair_offset_load(&current, single_assignments, depth) {
                        Some(0)
                    } else {
                        None
                    };
                }
            }
        }
        None
    }

    /// C# `IsPairOffsetLoad`（5074–5100）。
    fn is_pair_offset_load(
        expression: &Arc<SemanticExpression>,
        single_assignments: &SingleAssignmentsMap,
        depth: i32,
    ) -> bool {
        let mut current = expression.clone();
        for step in 0..6 {
            if depth + step >= 12 {
                break;
            }
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => match single_assignments.get(id) {
                    Some(definition) => current = definition.clone(),
                    None => return false,
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() == 1
                    && !arguments.is_empty() =>
                {
                    return !Self::is_object_klass_load(&current);
                }
                _ => return false,
            }
        }
        false
    }

    /// C# `IsObjectKlassLoad`（5106–5109）。
    fn is_object_klass_load(load: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return false;
        };
        if arguments.is_empty() {
            return false;
        }
        let base = &arguments[0];
        matches!(base.ty, TypeConstraint::ManagedReference { .. })
            || matches!(&base.kind, SemanticExpressionKind::Field { .. })
                && matches!(base.ty, TypeConstraint::ManagedReference { .. })
            || matches!(&base.kind, SemanticExpressionKind::Parameter { .. })
                && matches!(base.ty, TypeConstraint::ManagedReference { .. })
    }

    /// C# `ContainsAdditiveConstant`（5111–5120）。
    fn contains_additive_constant(
        expression: &Arc<SemanticExpression>,
        expected: i64,
        single_assignments: &SingleAssignmentsMap,
        depth: i32,
    ) -> bool {
        let mut constants: Vec<i64> = Vec::new();
        Self::collect_additive_constants(expression, single_assignments, &mut constants, depth);
        constants.contains(&expected)
    }

    /// C# `FindRelativeSlotInSum`（8002–8016）。
    fn find_relative_slot_in_sum(
        expression: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
    ) -> Option<i32> {
        let mut constants: Vec<i64> = Vec::new();
        Self::collect_additive_constants(expression, single_assignments, &mut constants, 0);
        let has_vtable = constants.iter().any(|value| *value == layout.vtable);
        let mut slots: Vec<i32> = Vec::new();
        for value in &constants {
            if *value >= 0
                && *value <= 63
                && *value != layout.vtable
                && !slots.contains(&(*value as i32))
            {
                slots.push(*value as i32);
            }
        }
        if has_vtable && slots.len() == 1 {
            Some(slots[0])
        } else {
            None
        }
    }

    /// C# `CollectAdditiveConstants`（8018–8059）。
    fn collect_additive_constants(
        expression: &Arc<SemanticExpression>,
        single_assignments: &SingleAssignmentsMap,
        constants: &mut Vec<i64>,
        depth: i32,
    ) {
        if depth > 12 {
            return;
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(definition) = single_assignments.get(id) {
                    Self::collect_additive_constants(
                        definition,
                        single_assignments,
                        constants,
                        depth + 1,
                    );
                }
            }
            SemanticExpressionKind::Constant { value, .. } => {
                if let Some(number) = try_convert_to_int(value) {
                    constants.push(number as i64);
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                Self::collect_additive_constants(left, single_assignments, constants, depth + 1);
                Self::collect_additive_constants(right, single_assignments, constants, depth + 1);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.add" | "ptr.add") && arguments.len() == 2 => {
                Self::collect_additive_constants(
                    &Arc::new(arguments[0].clone()),
                    single_assignments,
                    constants,
                    depth + 1,
                );
                Self::collect_additive_constants(
                    &Arc::new(arguments[1].clone()),
                    single_assignments,
                    constants,
                    depth + 1,
                );
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::collect_additive_constants(
                        &Arc::new(argument.clone()),
                        single_assignments,
                        constants,
                        depth + 1,
                    );
                }
            }
            _ => {}
        }
    }

    /// C# `TryDirectVirtualSlot`（2608–2626）。
    #[allow(dead_code)]
    fn try_direct_virtual_slot(
        method_ptr: &Arc<SemanticExpression>,
        receiver: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        assignments: &SingleAssignmentsMap,
    ) -> Option<i32> {
        let current = Self::unwrap_invoke_data_half(method_ptr, assignments);
        let (basis, offset) = Self::try_memory_offset(&current, assignments)?;
        if !Self::is_klass_of(&basis, receiver, assignments) {
            return None;
        }
        Self::vtable_slot(offset, layout)
    }

    /// C# `UnwrapInvokeDataHalf`（2633–2649）。
    fn unwrap_invoke_data_half(
        expression: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> ExprRef {
        let current = Self::unwrap(expression, assignments);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() >= 2
            && matches!(Self::small_constant(&arguments[1]), Some(0) | Some(1))
        {
            return Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
        }
        current
    }

    /// C# `VtableSlot`（2651–2672）。
    pub(crate) fn vtable_slot(offset: i64, layout: InterfaceDispatchFacts) -> Option<i32> {
        if offset < layout.vtable || layout.interface_offset_pair_size <= 0 {
            return None;
        }
        let delta = offset - layout.vtable;
        let pair = layout.interface_offset_pair_size;
        if delta % pair == 0 {
            let slot = delta / pair;
            return (0..u16::MAX as i64).contains(&slot).then_some(slot as i32);
        }
        if delta >= 8 && (delta - 8) % pair == 0 {
            let slot = (delta - 8) / pair;
            return (0..u16::MAX as i64).contains(&slot).then_some(slot as i32);
        }
        None
    }

    /// C# `IsKlassOf`（2674–2707）。
    pub(crate) fn is_klass_of(
        expression: &Arc<SemanticExpression>,
        receiver: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        let current = Self::unwrap(expression, assignments);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
        {
            if arguments.len() == 1
                && Self::same_receiver(&Arc::new(arguments[0].clone()), receiver, assignments)
            {
                return true;
            }
            if arguments.len() == 2
                && Self::same_receiver(&Arc::new(arguments[0].clone()), receiver, assignments)
                && Self::small_constant(&arguments[1]) == Some(0)
            {
                return true;
            }
        }
        // codegen 是 `klass = obj->klass; ldp [klass, #vtable+slot]`。klass 那次
        // load 被前向代换成接收者自己之后，vtable 位移就直接加在实例上。
        !Self::is_metadata_usage(&current) && Self::same_receiver(&current, receiver, assignments)
    }

    /// C# `SameReceiver`（2709–2723）。
    fn same_receiver(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        let left = Self::receiver_object(left, assignments);
        let right = Self::receiver_object(right, assignments);
        if let (Some(left_key), Some(right_key)) =
            (Self::receiver_key(&left), Self::receiver_key(&right))
        {
            return left_key == right_key;
        }
        Self::same_expression(&left, &right)
    }

    /// C# `ReceiverObject`（2730–2763）。
    fn receiver_object(
        expression: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> ExprRef {
        let mut current = Self::unwrap(expression, assignments);
        for _ in 0..4 {
            if let Some(operand) = Self::try_as_type_operand(&current) {
                current = Self::unwrap(&operand, assignments);
                continue;
            }
            if let SemanticExpressionKind::Call {
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::Getter,
                inlined_field: Some(inlined_field),
                receiver,
                arguments,
                ..
            } = &current.kind
                && arguments.is_empty()
            {
                let is_static = receiver.is_none();
                current = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: inlined_field.clone(),
                        receiver: receiver.clone(),
                        is_static,
                    },
                    ty: current.ty.clone(),
                    evidence: current.evidence.clone(),
                });
                continue;
            }
            break;
        }
        current
    }

    /// C# `TryAsTypeOperand` 的布尔面（2103–2122）：`as`/`cast` 解包。
    fn try_as_type_operand(expression: &Arc<SemanticExpression>) -> Option<ExprRef> {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && matches!(operator.as_ref(), "as" | "cast")
            && matches!(&expression.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if !key.name.is_empty())
        {
            return Some(operand.clone());
        }
        None
    }

    /// C# `TryMemoryOffset`（2765–2809）。
    pub(crate) fn try_memory_offset(
        expression: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> Option<(ExprRef, i64)> {
        let current = Self::unwrap(expression, assignments);
        // 地址先单独算好再读（`add x8, x9, #0x1c8; …; ldr x2, [x8]`）。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && arguments.len() == 1
            && Self::is_memory_load(name)
        {
            let sum = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &sum.kind
                && operator.as_ref() == "+"
            {
                if let Some(offset) = SemanticConstants::try_int64(right) {
                    return Some((left.clone(), offset));
                }
                if let Some(offset) = SemanticConstants::try_int64(left) {
                    return Some((right.clone(), offset));
                }
                return None;
            }
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if arguments.len() != 2 || !Self::is_memory_load(name) {
            return None;
        }
        let offset = SemanticConstants::try_int64(&arguments[1])?;
        Some((Arc::new(arguments[0].clone()), offset))
    }

    /// C# `IsMemoryLoad`（2811–2812）。
    pub(crate) fn is_memory_load(name: &str) -> bool {
        matches!(name, "load.unknown" | "load.compound")
    }

    /// C# `ReceiverDeclaredType`（2152–2212）。
    pub(crate) fn receiver_declared_type(
        receiver: &Arc<SemanticExpression>,
        declaring: &TypeKey,
        assignments: &SingleAssignmentsMap,
        fields: Option<&dyn IInstanceFieldLookup>,
        named: Option<&dyn INamedMethodResolver>,
    ) -> Option<TypeKey> {
        let current = Self::unwrap(receiver, assignments);
        let from_value = Self::type_key_of(&current);
        // load.unknown(display, off) 在字段折叠之前还没有类型。偏移上的声明类型
        // 就是这次虚调用的接收者（显示类捕获的 JSONNode、<>4__this 都是这样）。
        if let Some(from_field) =
            Self::field_declared_type(&current, assignments, declaring, fields)
            && (from_value.is_none() || from_value.as_ref().is_some_and(Self::is_bare_object))
        {
            return Some(from_field);
        }
        // out/ref 槽或被标成值类型的类引用：`ldr x0, [json]` 读出的是对象指针。
        if from_value.is_none()
            && let Some(reloaded) =
                Self::try_reloaded_class_reference(&current, assignments, fields, declaring)
        {
            return Some(reloaded);
        }
        // `(Type)array[i]` / `if (serializer is Serializer<T>)` 把局部收成更具体的派生类。
        let declared_local = Self::type_key_of(receiver).filter(|key| !key.name.is_empty());
        if let Some(declared) = &declared_local
            && !Self::is_bare_object(declared)
            && (from_value.is_none()
                || from_value.as_ref().is_some_and(Self::is_bare_object)
                || (!TypeKey::same_definition(declared, from_value.as_ref().unwrap())
                    && fields.and_then(|f| {
                        f.is_assignable_to(declared, from_value.as_ref().unwrap(), Some(declaring))
                    }) == Some(true)))
        {
            return Some(declared.clone());
        }
        if let Some(from_value) = &from_value
            && !from_value.name.is_empty()
        {
            return Some(from_value.clone());
        }
        if let Some(from_local) = &declared_local {
            return Some(from_local.clone());
        }
        // 接收者是 get_Default() / 其它已定名调用的返回值，局部还是 Unknown。
        if let Some(named) = named
            && let Some(produced) = Self::try_produced_reference_type(&current, assignments, named)
        {
            return Some(produced);
        }
        if matches!(
            &receiver.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) || matches!(
            &current.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) {
            return Some(declaring.clone());
        }
        None
    }

    /// C# `TryProducedReferenceType`（2214–2254）。
    fn try_produced_reference_type(
        current: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
        named: &dyn INamedMethodResolver,
    ) -> Option<TypeKey> {
        let usage: Option<String> = match &current.kind {
            SemanticExpressionKind::Call {
                method: Some(key), ..
            } if Self::type_key_of(current).is_none() => Some(Self::method_usage_of_key(key)),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "call.unknown" =>
            {
                Self::direct_callee_usage(current, assignments)
            }
            _ => None,
        };
        let usage = usage?;
        let mut found: Option<TypeKey> = None;
        for matched in named.resolve_named_methods(&usage) {
            let Some(ty) = Self::return_type_key(matched.return_type.as_ref()) else {
                continue;
            };
            if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void" {
                continue;
            }
            match &found {
                None => found = Some(ty),
                Some(seen) if !TypeKey::same_definition(seen, &ty) => return None,
                _ => {}
            }
        }
        found
    }

    /// C# `DirectCalleeUsage`（2256–2270）。
    fn direct_callee_usage(
        intrinsic: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> Option<String> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &intrinsic.kind else {
            return None;
        };
        if arguments.is_empty() {
            return None;
        }
        let first = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
        match &first.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with(METADATA_METHOD_PREFIX) =>
            {
                Some(name.to_string())
            }
            _ => None,
        }
    }

    /// C# `ReturnTypeKey`（2272–2277）。
    fn return_type_key(ty: Option<&TypeConstraint>) -> Option<TypeKey> {
        match ty {
            Some(TypeConstraint::ManagedReference { ty: Some(key), .. })
            | Some(TypeConstraint::ManagedValue { ty: key, .. }) => {
                if key.name.is_empty() {
                    None
                } else {
                    Some(key.clone())
                }
            }
            _ => None,
        }
    }

    /// C# `MethodUsage(MethodKey)`（2279–2288）。
    fn method_usage_of_key(key: &khymics_core::model::MethodKey) -> String {
        let ty = &key.declaring_type;
        let full_name = if ty.namespace.is_empty() {
            ty.name.to_string()
        } else {
            format!("{}.{}", ty.namespace, ty.name)
        };
        if ty.assembly.is_empty() {
            format!("metadata.method::{}::{}", full_name, key.name)
        } else {
            format!(
                "metadata.method:{}:{}::{}",
                ty.assembly, full_name, key.name
            )
        }
    }

    /// C# `TryReloadedClassReference`（2290–2332）。
    fn try_reloaded_class_reference(
        expression: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
        fields: Option<&dyn IInstanceFieldLookup>,
        declaring: &TypeKey,
    ) -> Option<TypeKey> {
        let fields = fields?;
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") {
            return None;
        }
        let basis: ExprRef = if arguments.len() == 1 {
            Arc::new(arguments[0].clone())
        } else if arguments.len() >= 2 && Self::small_constant(&arguments[1]) == Some(0) {
            Arc::new(arguments[0].clone())
        } else {
            return None;
        };
        let basis = Self::unwrap(&basis, assignments);
        if matches!(basis.ty, TypeConstraint::ManagedReference { .. }) {
            return None;
        }
        let key = Self::type_key_of(&basis).filter(|key| !key.name.is_empty())?;
        if fields.is_value_type(&key, Some(declaring)) != Some(false) {
            return None;
        }
        Some(key)
    }

    /// C# `IsBareObject`（2334–2336）。
    fn is_bare_object(ty: &TypeKey) -> bool {
        ty.name.as_ref() == "Object" && matches!(ty.namespace.as_ref(), "System" | "")
    }

    /// C# `FieldDeclaredType`（2343–2365）。
    fn field_declared_type(
        expression: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
        declaring: &TypeKey,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<TypeKey> {
        let fields = fields?;
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() < 2 {
            return None;
        }
        let offset = SemanticConstants::try_int64(&arguments[1])?;
        let owner = Self::owner_type(&Arc::new(arguments[0].clone()), assignments)?;
        match fields.find_instance_field(&owner, offset, Some(declaring)) {
            Some(binding)
                if matches!(&binding.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
                    if !key.name.is_empty()) =>
            {
                match binding.ty {
                    TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// C# `OwnerType`（2367–2391）。
    fn owner_type(
        expression: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> Option<TypeKey> {
        let current = Self::unwrap(expression, assignments);
        if let Some(typed) = Self::type_key_of(&current).filter(|key| !key.name.is_empty()) {
            return Some(typed);
        }
        if let Some(local_typed) = Self::type_key_of(expression).filter(|key| !key.name.is_empty())
        {
            return Some(local_typed);
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && (name.contains("object_new")
                || current.runtime_operation()
                    == Some(super::runtime_operations::RuntimeOperation::ObjectNew))
            && !arguments.is_empty()
        {
            return Self::type_usage_key(&Arc::new(arguments[0].clone()));
        }
        None
    }

    /// C# `TypeUsageKey`（2393–2407）。
    fn type_usage_key(expression: &Arc<SemanticExpression>) -> Option<TypeKey> {
        if let Some(typed) = Self::type_key_of(expression).filter(|key| !key.name.is_empty()) {
            return Some(typed);
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && let Some((assembly, full_name)) = try_parse_type_usage_name(name)
        {
            return type_key_from_full_name(&assembly, &full_name);
        }
        None
    }

    /// C# `TypeKeyOf`（2409–2415）。`ty` 在 `SemanticExpression` 上。
    pub(crate) fn type_key_of(expression: &SemanticExpression) -> Option<TypeKey> {
        match &expression.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            _ => None,
        }
    }

    /// C# `SingleAssignments`（4301–4368）：只被赋值一次、或每条路径解引用后
    /// 都赋同一个结构等价表达式（或为同一 `metadata.method:` usage）的局部。
    pub fn single_assignments(method: &SemanticMethod) -> SingleAssignmentsMap {
        let all = Self::all_assignments(method);
        Self::single_assignments_from_all(&all)
    }

    /// 已有 `all_assignments` 结果时直接复用，不再重扫整份方法。
    pub fn single_assignments_from_all(all: &AllAssignmentsMap) -> SingleAssignmentsMap {
        let mut values: SingleAssignmentsMap = IndexMap::new();
        for (id, list) in all {
            if list.len() == 1 {
                values.insert(*id, list[0].clone());
            }
        }
        for _ in 0..3 {
            let mut added = false;
            for (id, list) in all {
                if list.len() < 2 || values.contains_key(id) {
                    continue;
                }
                let first = SemanticDefinitions::deref(&list[0], &values);
                let mut agree = true;
                for other_expr in &list[1..] {
                    let other = SemanticDefinitions::deref(other_expr, &values);
                    let same_name = matches!(
                        (&first.kind, &other.kind),
                        (
                            SemanticExpressionKind::RuntimeIntrinsic { name: n1, .. },
                            SemanticExpressionKind::RuntimeIntrinsic { name: n2, .. }
                        ) if n1 == n2 && n1.starts_with(METADATA_METHOD_PREFIX)
                    );
                    if !SemanticDefinitions::structurally_equal(&first, &other) && !same_name {
                        agree = false;
                        break;
                    }
                }
                if agree {
                    values.insert(*id, first);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }
        values
    }

    /// C# `AllAssignments`（多赋值表）：局部 id → 全部赋值表达式。
    pub fn all_assignments(method: &SemanticMethod) -> AllAssignmentsMap {
        let mut all: AllAssignmentsMap = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    all.entry(*id).or_default().push(value.clone());
                }
            }
        }
        all
    }

    /// C# `ReceiverKey`（5131–5138）。
    pub(crate) fn receiver_key(expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            SemanticExpressionKind::Parameter { index, .. } => Some(-1 - *index),
            SemanticExpressionKind::Field { .. } if Self::is_stable_field_receiver(expression) => {
                Some(-1_000_000 - (field_receiver_hash(expression) as u64 & 0x3FFF_FFFF) as i32)
            }
            _ => None,
        }
    }

    /// C# `IsStableFieldReceiver`（5140–5144）。
    fn is_stable_field_receiver(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field { receiver, .. } = &expression.kind else {
            return false;
        };
        match receiver {
            None => true,
            Some(inner) => match &inner.kind {
                SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. } => {
                    true
                }
                SemanticExpressionKind::Field { .. } => Self::is_stable_field_receiver(inner),
                _ => false,
            },
        }
    }

    /// C# `SignedDisplacement`（5163–5174）。
    #[allow(dead_code)]
    pub(crate) fn signed_displacement(expression: &Arc<SemanticExpression>) -> Option<i32> {
        if let Some(positive) = Self::small_constant(expression) {
            return Some(positive);
        }
        match SemanticConstants::try_int64(expression) {
            Some(bits) if (i32::MIN as i64..=i32::MAX as i64).contains(&bits) => Some(bits as i32),
            _ => None,
        }
    }

    /// C# `SmallConstant`（5176–5181）。
    pub(crate) fn small_constant(expression: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        let slot = try_convert_to_int(value)?;
        (0..4096).contains(&slot).then_some(slot)
    }

    /// C# `SameExpression`（6619–6648）。
    fn same_expression(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: ak,
                    receiver: ar,
                    is_static: as_,
                },
                SemanticExpressionKind::Field {
                    key: bk,
                    receiver: br,
                    is_static: bs,
                },
            ) => ak == bk && as_ == bs && Self::same_maybe(ar, br),
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: an,
                    arguments: aa,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: bn,
                    arguments: ba,
                    ..
                },
            ) => {
                an == bn
                    && aa.len() == ba.len()
                    && aa.iter().zip(ba.iter()).all(|(x, y)| {
                        Self::same_expression(&Arc::new(x.clone()), &Arc::new(y.clone()))
                    })
            }
            (SemanticExpressionKind::Call { .. }, SemanticExpressionKind::Call { .. }) => {
                if left == right {
                    return true;
                }
                // 寄存器里那颗接收者后来被代成了它的定义（纯取值器）：klass 那次读和
                // this 实参各是一份结点，记录相等按 ImmutableArray 的引用比对不上。
                (KnownPureCalls::is_pure(left)
                    || KnownPureCalls::is_pure_value_getter(left)
                    || InlinedAccessorPurity::is_pure_load(left))
                    && match (&left.kind, &right.kind) {
                        (
                            SemanticExpressionKind::Call {
                                method: Some(left_method),
                                receiver: left_receiver,
                                arguments: left_args,
                                ..
                            },
                            SemanticExpressionKind::Call {
                                method: Some(right_method),
                                receiver: right_receiver,
                                arguments: right_args,
                                ..
                            },
                        ) => {
                            left_method == right_method
                                && Self::same_maybe(left_receiver, right_receiver)
                                && left_args.len() == right_args.len()
                                && left_args.iter().zip(right_args.iter()).all(|(x, y)| {
                                    Self::same_expression(
                                        &Arc::new(x.clone()),
                                        &Arc::new(y.clone()),
                                    )
                                })
                        }
                        _ => false,
                    }
            }
            _ => left == right,
        }
    }

    /// C# `SameMaybe`（6650–6656）。
    fn same_maybe(
        left: &Option<Arc<SemanticExpression>>,
        right: &Option<Arc<SemanticExpression>>,
    ) -> bool {
        match (left, right) {
            (None, None) => true,
            (Some(a), Some(b)) => Self::same_expression(a, b),
            _ => false,
        }
    }

    /// C# `IsMetadataUsage`（6658–6661）。
    fn is_metadata_usage(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.") || name.starts_with("got."))
    }

    /// 降层按寄存器给名的 SIMD 寄存器（`vN`）。
    pub fn is_simd_register(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, khymics_core::ir::SemanticExpressionKind::Local { preferred_name: Some(name), .. }
            if name.len() >= 2
                && name.as_bytes()[0] == b'v'
                && name[1..].bytes().all(|b| b.is_ascii_digit()))
    }

    /// 调用处标成 HFA 的 SIMD 寄存器，定义却只是一条 lane：它不是打包好的整颗。
    pub fn is_single_lane_register(
        argument: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        registers: Option<&IndexMap<i32, Vec<Arc<SemanticExpression>>>>,
    ) -> bool {
        if !Self::is_simd_register(argument) {
            return false;
        }
        let definition = Self::unwrap(argument, assignments);
        (!Arc::ptr_eq(&definition, argument)
            && !matches!(
                definition.ty,
                khymics_core::ir::TypeConstraint::ManagedValue { .. }
            )
            && !matches!(
                definition.kind,
                khymics_core::ir::SemanticExpressionKind::NewObject { .. }
            ))
            || Self::holds_only_a_lane_somewhere(argument, registers)
    }
}

impl VirtualDispatchFolding {
    /// C# `AbiGiveUp`（5299–5308）：记下放弃原因类别并返回 None（trace 打印省略）。
    fn abi_give_up(
        &mut self,
        _info: &DispatchMethodInfo,
        kind: &str,
    ) -> Option<Arc<[SemanticExpression]>> {
        self.abi_gave_up = Some(kind.to_string());
        None
    }

    /// C# `TryExtractUserArguments`（5208–5276）。
    pub fn try_extract_user_arguments(
        &mut self,
        call: &Arc<SemanticExpression>,
        info: &DispatchMethodInfo,
        assignments: &SingleAssignmentsMap,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
        stack_site: Option<&StackArgumentSite>,
    ) -> Option<Arc<[SemanticExpression]>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: call_arguments,
            float_registers: call_floats,
            ..
        } = &call.kind
        else {
            return None;
        };
        let mut arguments: Vec<SemanticExpression> = call_arguments.iter().cloned().collect();
        while arguments.len() >= 4
            && Self::same_expression(
                &Arc::new(arguments[arguments.len() - 1].clone()),
                &Arc::new(arguments[arguments.len() - 2].clone()),
            )
        {
            arguments.pop();
        }
        // blr 的目标寄存器（x2 / x3…）也在整数实参格里：那一格是 methodPtr 的现场快照。
        if arguments.len() >= 3 {
            let target = arguments[arguments.len() - 1].clone();
            let target_arc = Arc::new(target.clone());
            let middle: Vec<SemanticExpression> = arguments[1..arguments.len() - 1]
                .iter()
                .filter(|argument| {
                    !Self::same_expression(&Arc::new((*argument).clone()), &target_arc)
                })
                .cloned()
                .collect();
            if middle.len() != arguments.len() - 2 {
                let mut rebuilt = vec![arguments[0].clone()];
                rebuilt.extend(middle);
                rebuilt.push(target);
                arguments = rebuilt;
            }
        }

        self.abi_gave_up = None;
        if let Some(by_registers) = self.try_extract_by_registers(
            call,
            info,
            abi,
            true,
            true,
            Some(assignments),
            None,
            stack_site,
        ) {
            return Some(by_registers);
        }

        // 签名和各实参所在的寄存器都清楚，却有形参取不出值时这次不绑（见 C# 5239–5257）。
        let gave_up = self.abi_gave_up.clone();
        if gave_up.is_some() && !Self::trace_abi_bind() {
            return None;
        }

        let previous_floats = self.float_registers.clone();
        self.float_registers = call_floats.clone();
        let positional = self
            .try_extract_by_invoke_data(&arguments, info, assignments, abi, extras)
            .or_else(
                || match Self::slice_trailing_hidden(&arguments, info.parameter_count) {
                    Some(sliced) => self
                        .bind_packed_user_arguments(&sliced, info, assignments, abi, extras)
                        .or(Some(Arc::from(sliced))),
                    None => None,
                },
            );
        self.float_registers = previous_floats;
        if gave_up.is_none() {
            return positional;
        }
        None
    }

    /// C# `TryExtractByInvokeData`（5573–5616）。
    fn try_extract_by_invoke_data(
        &self,
        arguments: &[SemanticExpression],
        info: &DispatchMethodInfo,
        assignments: &SingleAssignmentsMap,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
    ) -> Option<Arc<[SemanticExpression]>> {
        if arguments.len() < 2 {
            return None;
        }
        let method_ptr = Arc::new(arguments[arguments.len() - 1].clone());
        let mut builder: Vec<SemanticExpression> = Vec::new();
        for argument in &arguments[1..arguments.len() - 1] {
            let arc = Arc::new(argument.clone());
            if Self::is_hidden_method_info(&arc, &method_ptr, assignments) {
                continue;
            }
            if Self::is_metadata_usage(&arc) {
                return None;
            }
            builder.push(argument.clone());
        }
        // 签名说零参时那些现场残渣都不是实参（2022 的虚 setter 仍按声明类型留）。
        if info.parameter_count == 0 {
            let kept = Self::keep_declared_user_arguments(&builder, assignments);
            return Some(Arc::from(kept));
        }
        self.bind_packed_user_arguments(&builder, info, assignments, abi, extras)
    }

    /// C# `BindPackedUserArguments`（5624–5676）。
    fn bind_packed_user_arguments(
        &self,
        remaining: &[SemanticExpression],
        info: &DispatchMethodInfo,
        assignments: &SingleAssignmentsMap,
        abi: Option<&dyn AbiLayoutClassifier>,
        extras: &[SemanticExpression],
    ) -> Option<Arc<[SemanticExpression]>> {
        if info.parameter_types.is_empty()
            || info.parameter_types.len() as i32 != info.parameter_count
        {
            return (remaining.len() as i32 == info.parameter_count)
                .then(|| Arc::from(remaining.to_vec()));
        }

        let cleaned = self.drop_packed_lanes(remaining, assignments);
        let with_stores = Self::append_unique(&cleaned, extras);
        let evidence = if !remaining.is_empty() {
            remaining[0].evidence.clone()
        } else if !with_stores.is_empty() {
            with_stores[0].evidence.clone()
        } else {
            EvidenceSet::empty()
        };

        if let Some(abi) = abi {
            if let Some(abi_bound) =
                self.bind_by_aapcs64(&cleaned, info, assignments, abi, extras, &evidence)
            {
                return Some(abi_bound);
            }
            let is_lane = |argument: &SemanticExpression| {
                Self::is_single_lane_register(
                    &Arc::new(argument.clone()),
                    assignments,
                    Some(&self.register_definitions),
                )
            };
            if let Some(packed) = HfaValuePacking::try_pack_arguments(
                &with_stores,
                &info.parameter_types,
                Some(abi),
                &evidence,
                Some(&is_lane),
                None,
            ) {
                return Some(packed);
            }
            if let Some(packed_clean) = HfaValuePacking::try_pack_arguments(
                &cleaned,
                &info.parameter_types,
                Some(abi),
                &evidence,
                Some(&is_lane),
                None,
            ) {
                return Some(packed_clean);
            }
        }

        if remaining.len() as i32 == info.parameter_count {
            return Self::bind_declared_arguments(
                remaining,
                &info.parameter_types,
                assignments,
                abi,
            )
            .or_else(|| Some(Arc::from(remaining.to_vec())));
        }

        if (remaining.len() as i32) < info.parameter_count {
            return None;
        }

        Self::bind_declared_arguments(remaining, &info.parameter_types, assignments, abi)
    }

    /// C# `DropPackedLanes`（5678–5696）。
    fn drop_packed_lanes(
        &self,
        arguments: &[SemanticExpression],
        assignments: &SingleAssignmentsMap,
    ) -> Vec<SemanticExpression> {
        if arguments.is_empty() {
            return arguments.to_vec();
        }
        let packed: Vec<SemanticExpression> = arguments
            .iter()
            .filter(|argument| {
                matches!(argument.ty, TypeConstraint::ManagedValue { .. })
                    && !Self::is_single_lane_register(
                        &Arc::new((*argument).clone()),
                        assignments,
                        Some(&self.register_definitions),
                    )
            })
            .cloned()
            .collect();
        if packed.is_empty() {
            return arguments.to_vec();
        }
        arguments
            .iter()
            .filter(|argument| !Self::is_lane_of_packed(argument, &packed, assignments))
            .cloned()
            .collect()
    }

    /// C# `IsLaneOfPacked`（5698–5742）。
    fn is_lane_of_packed(
        argument: &SemanticExpression,
        packed: &[SemanticExpression],
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        let argument_arc = Arc::new(argument.clone());
        for candidate in packed {
            let candidate_arc = Arc::new(candidate.clone());
            if Self::same_expression(&argument_arc, &candidate_arc)
                || Self::same_expression(
                    &Self::unwrap(&argument_arc, assignments),
                    &Self::unwrap(&candidate_arc, assignments),
                )
            {
                return false;
            }
        }

        let mut current = Self::unwrap(&argument_arc, assignments);
        for _ in 0..6 {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments: part_arguments,
                ..
            } = &current.kind
            else {
                return false;
            };
            if !matches!(name.as_ref(), "load.compound_part" | "load.compound")
                || part_arguments.is_empty()
            {
                return false;
            }
            let parent = Arc::new(part_arguments[0].clone());
            let parent_value = Self::unwrap(&parent, assignments);
            for candidate in packed {
                let candidate_arc = Arc::new(candidate.clone());
                let unpacked = Self::unwrap(&candidate_arc, assignments);
                if Self::same_expression(&parent, &candidate_arc)
                    || Self::same_expression(&parent_value, &candidate_arc)
                    || Self::same_expression(&parent, &unpacked)
                    || Self::same_expression(&parent_value, &unpacked)
                {
                    return true;
                }
            }
            current = parent_value;
        }
        false
    }

    /// C# `AppendUnique`（5744–5767）。
    fn append_unique(
        arguments: &[SemanticExpression],
        extras: &[SemanticExpression],
    ) -> Vec<SemanticExpression> {
        if extras.is_empty() {
            return arguments.to_vec();
        }
        let mut builder: Vec<SemanticExpression> = arguments.to_vec();
        for extra in extras {
            if builder.iter().any(|existing| {
                Self::same_expression(&existing_arc(existing), &Arc::new(extra.clone()))
            }) {
                continue;
            }
            builder.push(extra.clone());
        }
        builder
    }

    /// C# `BindByAapcs64`（5774–5930）。
    fn bind_by_aapcs64(
        &self,
        remaining: &[SemanticExpression],
        info: &DispatchMethodInfo,
        assignments: &SingleAssignmentsMap,
        abi: &dyn AbiLayoutClassifier,
        extras: &[SemanticExpression],
        evidence: &EvidenceSet,
    ) -> Option<Arc<[SemanticExpression]>> {
        let mut used = vec![false; remaining.len()];
        let mut extra_used = vec![false; extras.len()];
        let mut simd = 0i32;
        let mut gpr = 1i32; // x0 = this，用户 GPR 从 x1 (NGRN=1) 起
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(info.parameter_types.len());
        for type_ in info.parameter_types.iter() {
            let count = HfaValuePacking::homogeneous_count(type_, Some(abi));
            if count > 1 {
                if simd + count > 8 {
                    // AAPCS64 C.3：HFA 放不下剩余 v 寄存器而溢出到栈时 NSRN 置满为 8。
                    simd = 8;
                    let stacked = Self::take_unused_extra(extras, &mut extra_used, type_, abi)?;
                    builder.push(stacked);
                    continue;
                }
                let fitted =
                    Self::take_next_packed(self, remaining, &mut used, type_, assignments, abi)
                        .or_else(|| {
                            Self::try_take_float_lanes(
                                remaining,
                                &mut used,
                                count,
                                type_,
                                assignments,
                                evidence,
                            )
                        })
                        .or_else(|| {
                            Self::take_unused_packed(
                                self,
                                remaining,
                                &mut used,
                                type_,
                                assignments,
                                abi,
                            )
                        })
                        .or_else(|| Self::take_unused_extra(extras, &mut extra_used, type_, abi))?;
                builder.push(fitted);
                simd += count;
                continue;
            }

            if Self::is_float_parameter(type_) {
                if simd >= 8 {
                    let stacked_float =
                        Self::take_unused_extra(extras, &mut extra_used, type_, abi)?;
                    builder.push(Self::coerce_float(&stacked_float, type_));
                    continue;
                }
                // 实参表里没有 SIMD lane 时按 NSRN 取调用现场 v[NSRN] 的值。
                let scalar =
                    Self::take_next_simd_lane(remaining, &mut used, assignments).or_else(|| {
                        let floats = &self.float_registers;
                        if (simd as usize) < floats.len() {
                            let hole = Arc::new(floats[simd as usize].clone());
                            if !SemanticExpression::is_float_register_hole(&hole) {
                                return Some(floats[simd as usize].clone());
                            }
                        }
                        None
                    })?;
                builder.push(Self::coerce_float(&scalar, type_));
                simd += 1;
                continue;
            }

            // 9–16 字节非 HFA 结构体：若剩余 GPR 不足 2 格，溢出到栈并置 NGRN=8。
            let is_two_reg = matches!(type_, TypeConstraint::ManagedValue { .. })
                && abi
                    .try_classify_value_type_return(type_)
                    .as_ref()
                    .is_some_and(|layout| is_two_register_aggregate(Some(layout)));
            if is_two_reg && gpr + 2 > 8 {
                gpr = 8;
                let stacked_two_reg = Self::take_unused_extra(extras, &mut extra_used, type_, abi)?;
                builder.push(stacked_two_reg);
                continue;
            }

            if gpr >= 8 {
                let stacked_gpr = Self::take_unused_extra(extras, &mut extra_used, type_, abi)?;
                builder.push(stacked_gpr);
                continue;
            }

            let general = Self::take_next_general(remaining, &mut used, assignments, abi)?;

            // 9–16 字节、不是 HFA 的值类型：AAPCS64 连续占两个 GPR。
            if let TypeConstraint::ManagedValue { ty: pair_type, .. } = type_
                && let Some(aggregate) = abi.try_classify_value_type_return(type_)
                && is_two_register_aggregate(Some(&aggregate))
            {
                gpr += 2;
                if let TypeConstraint::ManagedValue { ty: carried, .. } = &general.ty
                    && TypeKey::same_definition(carried, pair_type)
                {
                    builder.push(general);
                    continue;
                }
                let high = Self::take_next_general(remaining, &mut used, assignments, abi)?;
                let fields = self.instance_fields.as_ref()?;
                let context = self
                    .context_type
                    .clone()
                    .unwrap_or_else(|| info.method.declaring_type.clone());
                let general_arc = Arc::new(general.clone());
                let high_arc = Arc::new(high.clone());
                let packed_value =
                    RegisterValueConstructionFolding::whole_of_lane_pair_with_definitions(
                        &general_arc,
                        &high_arc,
                        pair_type,
                        fields.as_ref(),
                        &context,
                        assignments,
                    )
                    .map(|whole| (*whole).clone())
                    .or_else(|| {
                        IntegerAggregateArgumentPacking::try_pack(
                            type_,
                            aggregate.size,
                            &general_arc,
                            &high_arc,
                            fields.as_ref(),
                            None,
                            evidence,
                        )
                        .map(|packed| (*packed).clone())
                    })?;
                builder.push(packed_value);
                continue;
            }

            gpr += 1;
            builder.push(general);
        }

        for index in 0..remaining.len() {
            // 签名用到 v[NSRN-1] 为止，之后 v[NSRN..7] 里的现场值被调方不读，不是实参。
            if used[index]
                || HfaValuePacking::is_placeholder_component(&remaining[index])
                || matches!(
                    remaining[index].kind,
                    SemanticExpressionKind::Unknown { .. }
                )
                || Self::is_simd_lane(&remaining[index], assignments)
            {
                continue;
            }
            return None;
        }

        (builder.len() == info.parameter_types.len()).then(|| Arc::from(builder))
    }

    /// C# `TakeNextPacked`（5932–5947）。
    fn take_next_packed(
        run: &Self,
        arguments: &[SemanticExpression],
        used: &mut [bool],
        type_: &TypeConstraint,
        assignments: &SingleAssignmentsMap,
        abi: &dyn AbiLayoutClassifier,
    ) -> Option<SemanticExpression> {
        let next = next_unused_index(used);
        if next < 0 || !run.is_packed(&arguments[next as usize], type_, assignments, abi) {
            return None;
        }
        used[next as usize] = true;
        Some(arguments[next as usize].clone())
    }

    /// C# `TakeUnusedPacked`（5949–5968）。
    fn take_unused_packed(
        run: &Self,
        arguments: &[SemanticExpression],
        used: &mut [bool],
        type_: &TypeConstraint,
        assignments: &SingleAssignmentsMap,
        abi: &dyn AbiLayoutClassifier,
    ) -> Option<SemanticExpression> {
        for index in 0..arguments.len() {
            if used[index] || !run.is_packed(&arguments[index], type_, assignments, abi) {
                continue;
            }
            used[index] = true;
            return Some(arguments[index].clone());
        }
        None
    }

    /// C# `TryTakeFloatLanes`（5970–6004）。
    fn try_take_float_lanes(
        arguments: &[SemanticExpression],
        used: &mut [bool],
        count: i32,
        type_: &TypeConstraint,
        assignments: &SingleAssignmentsMap,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let mut parts: Vec<SemanticExpression> = Vec::new();
        let mut chosen: Vec<usize> = Vec::new();
        for index in 0..arguments.len() {
            if chosen.len() as i32 >= count {
                break;
            }
            if used[index] || !Self::is_simd_lane(&arguments[index], assignments) {
                continue;
            }
            chosen.push(index);
            parts.push(arguments[index].clone());
        }
        if parts.len() as i32 != count {
            return None;
        }
        let packed = HfaValuePacking::create(type_, &parts, evidence)?;
        for index in chosen {
            used[index] = true;
        }
        Some((*packed).clone())
    }

    /// C# `TakeNextSimdLane`（6006–6023）。
    fn take_next_simd_lane(
        arguments: &[SemanticExpression],
        used: &mut [bool],
        assignments: &SingleAssignmentsMap,
    ) -> Option<SemanticExpression> {
        for index in 0..arguments.len() {
            if used[index] || !Self::is_simd_lane(&arguments[index], assignments) {
                continue;
            }
            used[index] = true;
            return Some(arguments[index].clone());
        }
        None
    }

    /// C# `TakeNextGeneral`（6025–6045）。
    fn take_next_general(
        arguments: &[SemanticExpression],
        used: &mut [bool],
        assignments: &SingleAssignmentsMap,
        abi: &dyn AbiLayoutClassifier,
    ) -> Option<SemanticExpression> {
        for index in 0..arguments.len() {
            if used[index]
                || Self::is_simd_lane(&arguments[index], assignments)
                || HfaValuePacking::homogeneous_count(&arguments[index].ty, Some(abi)) > 1
            {
                continue;
            }
            used[index] = true;
            return Some(arguments[index].clone());
        }
        None
    }

    /// C# `TakeUnusedExtra`（6047–6070）。
    fn take_unused_extra(
        extras: &[SemanticExpression],
        used: &mut [bool],
        type_: &TypeConstraint,
        abi: &dyn AbiLayoutClassifier,
    ) -> Option<SemanticExpression> {
        if extras.is_empty() {
            return None;
        }
        for index in 0..extras.len() {
            if used[index]
                || !HfaValuePacking::is_packed_value_with_abi(&extras[index], type_, Some(abi))
            {
                continue;
            }
            used[index] = true;
            return Some(extras[index].clone());
        }
        None
    }

    /// C# `IsPacked`（6151–6156）。
    fn is_packed(
        &self,
        argument: &SemanticExpression,
        type_: &TypeConstraint,
        assignments: &SingleAssignmentsMap,
        abi: &dyn AbiLayoutClassifier,
    ) -> bool {
        HfaValuePacking::is_packed_value_with_abi(argument, type_, Some(abi))
            && !Self::is_single_lane_register(
                &Arc::new(argument.clone()),
                assignments,
                Some(&self.register_definitions),
            )
    }

    /// C# `IsSimdLane`（6158–6171）。
    fn is_simd_lane(argument: &SemanticExpression, assignments: &SingleAssignmentsMap) -> bool {
        let argument_arc = Arc::new(argument.clone());
        let current = Self::unwrap(&argument_arc, assignments);
        Self::is_simd_register(&argument_arc)
            || matches!(current.ty, TypeConstraint::Float { .. })
            || matches!(argument.ty, TypeConstraint::Float { .. })
            || (matches!(current.kind, SemanticExpressionKind::Field { .. })
                && matches!(current.ty, TypeConstraint::Float { .. }))
            || (matches!(current.kind, SemanticExpressionKind::Call { .. })
                && matches!(current.ty, TypeConstraint::Float { .. }))
            || (matches!(&current.kind, SemanticExpressionKind::Binary { operator, .. }
                if matches!(current.ty, TypeConstraint::Float { .. })
                    || matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")))
    }

    /// C# `KeepDeclaredUserArguments`（6366–6380）。
    fn keep_declared_user_arguments(
        remaining: &[SemanticExpression],
        assignments: &SingleAssignmentsMap,
    ) -> Vec<SemanticExpression> {
        remaining
            .iter()
            .filter(|argument| Self::is_declared_user_argument(argument, assignments))
            .cloned()
            .collect()
    }

    /// C# `IsDeclaredUserArgument`（6382–6399）。
    fn is_declared_user_argument(
        argument: &SemanticExpression,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        if Self::is_float_like(argument, assignments) {
            return false;
        }
        let current = Self::unwrap(&Arc::new(argument.clone()), assignments);
        if matches!(&current.kind, SemanticExpressionKind::Parameter { index, .. } if *index >= 0) {
            return true;
        }
        matches!(
            current.ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. }
        )
    }

    /// C# `SliceTrailingHidden`（6401–6429）。
    fn slice_trailing_hidden(
        arguments: &[SemanticExpression],
        parameter_count: i32,
    ) -> Option<Vec<SemanticExpression>> {
        let available = arguments.len() as i32 - 3;
        if available != parameter_count || available < 0 {
            return None;
        }
        if available == 0 {
            return Some(Vec::new());
        }
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(available as usize);
        for index in 0..available as usize {
            let argument = &arguments[index + 1];
            if Self::is_metadata_usage(argument) {
                return None;
            }
            builder.push(argument.clone());
        }
        Some(builder)
    }

    /// C# `BindDeclaredArguments`（6431–6486）。
    fn bind_declared_arguments(
        arguments: &[SemanticExpression],
        types: &[TypeConstraint],
        assignments: &SingleAssignmentsMap,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Option<Arc<[SemanticExpression]>> {
        let mut general: std::collections::VecDeque<SemanticExpression> =
            std::collections::VecDeque::new();
        let mut floating: std::collections::VecDeque<SemanticExpression> =
            std::collections::VecDeque::new();
        for argument in arguments {
            if Self::is_float_like(argument, assignments) {
                floating.push_back(argument.clone());
            } else {
                general.push_back(argument.clone());
            }
        }
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(types.len());
        for type_ in types {
            if Self::is_float_parameter(type_) {
                let scalar = floating.pop_front()?;
                builder.push(Self::coerce_float(&scalar, type_));
                continue;
            }
            let peek = general.front()?;
            // 9–16 字节、非 HFA 的值类型占两个通用寄存器：一格一参会让它错位一格。
            if let TypeConstraint::ManagedValue {
                ty: two_register, ..
            } = type_
                && let Some(aggregate) =
                    abi.and_then(|abi| abi.try_classify_value_type_return(type_))
                && is_two_register_aggregate(Some(&aggregate))
                && !(matches!(&peek.ty, TypeConstraint::ManagedValue { ty: carried, .. }
                    if TypeKey::same_definition(carried, two_register)))
            {
                return None;
            }
            builder.push(general.pop_front().unwrap());
        }
        (builder.len() == types.len()).then(|| Arc::from(builder))
    }

    /// C# `IsHiddenMethodInfo`（6488–6511）。
    fn is_hidden_method_info(
        argument: &Arc<SemanticExpression>,
        method_ptr: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        if Self::is_vtable_method_info_pair(argument, method_ptr, assignments) {
            return true;
        }
        let current = Self::unwrap(argument, assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: part_arguments,
            ..
        } = &current.kind
        else {
            return false;
        };
        if name.as_ref() != "load.compound_part" || part_arguments.len() < 2 {
            return false;
        }
        if SemanticConstants::try_int64(&part_arguments[1]) != Some(1) {
            return false;
        }
        Self::same_invoke_data(
            &Arc::new(part_arguments[0].clone()),
            method_ptr,
            assignments,
        )
    }

    /// C# `SameInvokeData`（6513–6539）。
    fn same_invoke_data(
        box_: &Arc<SemanticExpression>,
        method_ptr: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        let data = Self::unwrap(box_, assignments);
        let pointer = Self::unwrap(method_ptr, assignments);
        if Self::same_expression(&data, &pointer) || Self::same_expression(box_, method_ptr) {
            return true;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: part_arguments,
            ..
        } = &pointer.kind
            && name.as_ref() == "load.compound_part"
            && part_arguments.len() >= 2
            && SemanticConstants::try_int64(&part_arguments[1]) == Some(0)
        {
            return Self::same_expression(
                &data,
                &Self::unwrap(&Arc::new(part_arguments[0].clone()), assignments),
            ) || Self::same_expression(box_, &Arc::new(part_arguments[0].clone()));
        }
        matches!(&pointer.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
            && (Self::same_expression(&data, &pointer) || Self::same_expression(box_, &pointer))
    }

    /// C# `IsVtableMethodInfoPair`（6546–6560）。
    fn is_vtable_method_info_pair(
        method_info: &Arc<SemanticExpression>,
        method_ptr: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        let Some((info_basis, info_offset)) = Self::try_memory_offset(method_info, assignments)
        else {
            return false;
        };
        let Some((ptr_basis, ptr_offset)) = Self::try_memory_offset(method_ptr, assignments) else {
            return false;
        };
        if (info_offset - ptr_offset).abs() != 8 {
            return false;
        }
        Self::same_expression(
            &Self::unwrap(&info_basis, assignments),
            &Self::unwrap(&ptr_basis, assignments),
        ) || Self::same_expression(&info_basis, &ptr_basis)
    }

    /// C# `IsFloatParameter`（6562–6564）。
    fn is_float_parameter(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Float { .. } => true,
            TypeConstraint::ManagedValue { ty: key, .. } => {
                key.full_name() == "System.Single" || key.full_name() == "System.Double"
            }
            _ => false,
        }
    }

    /// C# `IsFloatLike`（6566–6581）。
    fn is_float_like(argument: &SemanticExpression, assignments: &SingleAssignmentsMap) -> bool {
        let current = Self::unwrap(&Arc::new(argument.clone()), assignments);
        if Self::is_float_parameter(&current.ty) || Self::is_float_parameter(&argument.ty) {
            return true;
        }
        matches!(current.kind, SemanticExpressionKind::Constant { .. })
            && SemanticConstants::try_int64(&current).is_some_and(|bits| {
                bits >= 0 && bits <= u32::MAX as i64 && try_nice_float(bits as u32).is_some()
            })
    }

    /// C# `CoerceFloat`（6583–6597）。
    fn coerce_float(argument: &SemanticExpression, type_: &TypeConstraint) -> SemanticExpression {
        let Some(bits) = SemanticConstants::try_int64(argument) else {
            return argument.clone();
        };
        if bits < 0 || bits > u32::MAX as i64 {
            return argument.clone();
        }
        let Some(decoded) = try_nice_float(bits as u32) else {
            return argument.clone();
        };
        let ty = if matches!(type_, TypeConstraint::Float { .. }) {
            type_.clone()
        } else {
            TypeConstraint::Float {
                width: 32,
                evidence: argument.evidence.clone(),
            }
        };
        SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::F32(decoded),
                written_to_register: false,
            },
            ty,
            evidence: argument.evidence.clone(),
        }
    }

    /// C# `CollectFramePassedAggregates`（6173–6242）：同块往回扫、跨前驱传递收集
    /// 帧上按值传的聚合（`TrySpilledHfaValue`），并顺手备好本次调用的栈实参表
    /// （`StackArgumentSite`，C# 的 `t_stackArguments`）。
    /// NOTE(port): C# 经 `s_methodGraphCache`（ConditionalWeakTable）缓存前驱/块表；
    /// Rust 每次现算，行为一致、只是不缓存。
    pub(crate) fn collect_frame_passed_aggregates(
        &self,
        site: &mut StackArgumentSite,
        method: &SemanticMethod,
        block: Option<&SemanticBlock>,
        before_index: usize,
        assignments: &SingleAssignmentsMap,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Vec<SemanticExpression> {
        if let Some(block) = block {
            Self::collect_outgoing_stack_arguments(site, method, block, before_index);
        } else {
            site.arguments = None;
        }
        let Some(block) = block else {
            return Vec::new();
        };
        let Some(abi) = abi else {
            return Vec::new();
        };
        let blocks: HashMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = Self::build_predecessors(method);
        let mut found: Vec<SemanticExpression> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::default();
        let mut pending: std::collections::VecDeque<(SemanticBlock, usize)> =
            std::collections::VecDeque::new();
        pending.push_back((block.clone(), before_index));
        while let Some((current, before)) = pending.pop_front() {
            if !seen.insert(current.id) {
                continue;
            }
            let limit = if current.id == block.id {
                before.min(current.statements.len())
            } else {
                current.statements.len()
            };
            for index in (0..limit).rev() {
                if let Some(value) =
                    Self::try_spilled_hfa_value(&current.statements[index], assignments, abi)
                    && !found.iter().any(|existing| {
                        Self::same_expression(&existing_arc(existing), &Arc::new(value.clone()))
                    })
                {
                    found.push(value);
                }
            }
            if let Some(incoming) = predecessors.get(&current.id) {
                for id in incoming {
                    if let Some(previous) = blocks.get(id) {
                        pending.push_back((previous.clone(), previous.statements.len()));
                    }
                }
            }
        }
        found
    }

    /// C# `TrySpilledHfaValue`（6244–6264）。
    fn try_spilled_hfa_value(
        statement: &SemanticStatement,
        assignments: &SingleAssignmentsMap,
        abi: &dyn AbiLayoutClassifier,
    ) -> Option<SemanticExpression> {
        if let Some(stored) = Self::try_frame_aggregate_store(statement, assignments, abi) {
            return Some(stored);
        }
        let produced = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value.as_ref().clone()),
            _ => None,
        }?;
        if matches!(&produced.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "store.compound" | "store.unknown"))
        {
            return None;
        }
        (HfaValuePacking::homogeneous_count(&produced.ty, Some(abi)) > 1).then_some(produced)
    }

    /// C# `TryFrameAggregateStore`（6266–6320）。store 内在结点的结点类型依降层而定，
    /// 三种语句形状都认。
    fn try_frame_aggregate_store(
        statement: &SemanticStatement,
        assignments: &SingleAssignmentsMap,
        abi: &dyn AbiLayoutClassifier,
    ) -> Option<SemanticExpression> {
        let arguments: &Arc<[SemanticExpression]> = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments,
            SemanticStatementKind::Expression { value } => match &value.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "store.compound" | "store.unknown") => arguments,
                _ => return None,
            },
            SemanticStatementKind::Assign { value, .. } => match &value.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "store.compound" | "store.unknown") => arguments,
                _ => return None,
            },
            _ => return None,
        };
        if arguments.len() < 2 {
            return None;
        }
        let value = &arguments[0];
        if HfaValuePacking::homogeneous_count(&value.ty, Some(abi)) <= 1 {
            return None;
        }
        for argument in &arguments[1..] {
            let arc = Arc::new(argument.clone());
            if Self::is_frame_store_address(&arc, assignments) {
                return Some(value.clone());
            }
        }
        None
    }

    /// C# `IsFrameStoreAddress`（6322–6364）。
    fn is_frame_store_address(
        address: &Arc<SemanticExpression>,
        assignments: &SingleAssignmentsMap,
    ) -> bool {
        let mut current = Self::unwrap(address, assignments);
        for _ in 0..6 {
            if let SemanticExpressionKind::Local {
                preferred_name: Some(name),
                ..
            } = &current.kind
                && matches!(name.as_ref(), "sp" | "wsp" | "fp" | "x29")
            {
                return true;
            }
            if FramePointerAddressFolding::is_frame_address(&current)
                || FramePointerAddressFolding::is_lost_stack_allocation(&current)
            {
                return true;
            }
            match &current.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "-")
                    && matches!(right.kind, SemanticExpressionKind::Constant { .. }) =>
                {
                    current = Self::unwrap(left, assignments);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "arm64.add" | "arm64.sub" | "ptr.add" | "ptr.subtract"
                ) && !arguments.is_empty() =>
                {
                    current = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
                }
                _ => return false,
            }
        }
        false
    }
}

fn existing_arc(expression: &SemanticExpression) -> Arc<SemanticExpression> {
    Arc::new(expression.clone())
}

/// C# `NextUnusedIndex`（6072–6083）。
fn next_unused_index(used: &[bool]) -> i32 {
    for (index, taken) in used.iter().enumerate() {
        if !taken {
            return index as i32;
        }
    }
    -1
}

/// C# `ConstantPoolFolding.TryNiceFloat`（本地镜像；Rust 侧 constant_pool_folding 无此出口，
/// 与 `hfa_value_packing::try_nice_float` 同源）。
fn try_nice_float(bits: u32) -> Option<f32> {
    if bits == 0x7F80_0000 {
        return Some(f32::INFINITY);
    }
    if bits == 0xFF80_0000 {
        return Some(f32::NEG_INFINITY);
    }
    let exponent = (bits >> 23) & 0xFF;
    if exponent == 0 || exponent == 255 {
        return None;
    }
    let value = f32::from_bits(bits);
    if !value.is_finite() {
        return None;
    }
    if is_well_known_float_nf(value) {
        return Some(value);
    }
    let magnitude = value.abs();
    if magnitude < 1e-8f32 || magnitude > 1e7f32 {
        return None;
    }
    // C# 用 `value.ToString("R")` 的最短往返写法数有效数字；Rust 的 {} 浮点 Display
    // 给的是最短往返（Ryu），与 "R" 同源，门限一致。
    if significant_digits_nf(&format!("{value}")) <= 6 {
        return Some(value);
    }
    if is_well_known_float_nf(value) || is_simple_ratio_nf(value) {
        Some(value)
    } else {
        None
    }
}

fn significant_digits_nf(text: &str) -> usize {
    let mantissa = text
        .split(['E', 'e'])
        .next()
        .unwrap_or("")
        .trim_start_matches(['-', '+'])
        .replace('.', "");
    mantissa.trim_matches('0').len()
}

fn bits_near_nf(left: i64, right: i64, slack: i64) -> bool {
    let max = if right > i64::MAX - slack {
        i64::MAX
    } else {
        right + slack
    };
    let min = if right < i64::MIN + slack {
        i64::MIN
    } else {
        right - slack
    };
    left >= min && left <= max
}

fn is_well_known_float_nf(value: f32) -> bool {
    let bits = value.to_bits() as i32 as i64;
    const KNOWN: &[f32] = &[
        std::f32::consts::PI,
        -std::f32::consts::PI,
        std::f32::consts::FRAC_PI_2,
        -std::f32::consts::FRAC_PI_2,
        std::f32::consts::PI * 1.5,
        -std::f32::consts::PI * 1.5,
        std::f32::consts::PI * 2.0,
        -std::f32::consts::PI * 2.0,
        std::f32::consts::PI / 180.0,
        180.0 / std::f32::consts::PI,
        0.41421356f32,
        std::f32::consts::SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2,
        0.5522848f32,
        f32::MAX,
        1e-5f32,
        1e-6f32,
        1e-7f32,
    ];
    KNOWN.iter().any(|known| {
        bits_near_nf(bits, known.to_bits() as i32 as i64, 2)
            || bits_near_nf(bits, (-known).to_bits() as i32 as i64, 2)
    })
}

fn is_simple_ratio_nf(value: f32) -> bool {
    let bits = value.to_bits() as i32 as i64;
    for_each_simple_ratio_nf(|numerator, denominator| {
        bits_near_nf(
            bits,
            ((numerator as f32) / (denominator as f32)).to_bits() as i32 as i64,
            1,
        ) || bits_near_nf(
            bits,
            ((-numerator as f32) / (denominator as f32)).to_bits() as i32 as i64,
            1,
        )
    })
}

fn for_each_simple_ratio_nf(mut visit: impl FnMut(i32, i32) -> bool) -> bool {
    for denominator in 2..=360 {
        for numerator in 1..=16 {
            if visit(numerator, denominator) {
                return true;
            }
        }
    }
    for denominator in [512, 1000, 1024] {
        for numerator in 1..=16 {
            if visit(numerator, denominator) {
                return true;
            }
        }
    }
    false
}

impl Default for VirtualDispatchFolding {
    fn default() -> Self {
        Self::new()
    }
}

/// C# `FoldPlan`（2814–2815）：一次折叠要改写的块表（块号 → 新块）。
struct FoldPlan {
    rewrites: IndexMap<i32, SemanticBlock>,
}

/// C# `SelectedVtable`（1333–1337）。
#[derive(Clone, Debug)]
struct SelectedVtable {
    condition: ExprRef,
    true_offset: i64,
    false_offset: i64,
    basis: ExprRef,
}

/// C# `DispatchTarget`（40–45）：一次接口派发要折叠掉的「事实」。
struct DispatchTarget {
    #[allow(dead_code)]
    receiver: ExprRef,
    interface_full_name: String,
    slot: i32,
    user_arguments: Arc<[SemanticExpression]>,
    closed: Option<TypeKey>,
}

/// `ArgumentDefinitionsAfterKlassLoad`（2941–3122）的扫描状态（C# 局部函数
/// `Live` / `ScanBlockBackwards` 及闭包捕获的变量）。
struct ArgumentKeptScan<'a> {
    readers: &'a HashMap<i32, Vec<(i32, usize)>>,
    blocks: &'a HashMap<i32, SemanticBlock>,
    single_assignments: &'a SingleAssignmentsMap,
    assignments: Option<&'a AllAssignmentsMap>,
    receiver_key: i32,
    region: &'a HashSet<i32>,
    klass_block_id: i32,
    klass_load_index: usize,
    call_block: i32,
    call_index: usize,
    call_locals: &'a HashSet<i32>,
    liveness: HashMap<i32, bool>,
    needed: HashSet<i32>,
    kept: Vec<SemanticStatement>,
}

impl ArgumentKeptScan<'_> {
    fn skipped(&self, block: i32, index: usize) -> bool {
        self.region.contains(&block)
            && (block != self.klass_block_id || index >= self.klass_load_index)
    }

    fn lookup(&self, value: &Arc<SemanticExpression>) -> bool {
        VirtualDispatchFolding::is_dispatch_lookup(
            value,
            self.receiver_key,
            self.single_assignments,
            self.assignments,
        )
    }

    /// C# `Live`（2958–2996）。
    fn live(&mut self, local: i32) -> bool {
        if let Some(known) = self.liveness.get(&local) {
            return *known;
        }
        // 环上的（互相只读对方的几颗局部）按没人读算。
        self.liveness.insert(local, false);
        let sites: Vec<(i32, usize)> = self.readers.get(&local).cloned().unwrap_or_default();
        for (block, index) in sites {
            if self.skipped(block, index) {
                continue;
            }
            if block == self.call_block && index == self.call_index {
                if self.call_locals.contains(&local) {
                    self.liveness.insert(local, true);
                    return true;
                }
                continue;
            }
            let copied_live_skip = self.blocks.get(&block).is_some_and(|owner| {
                matches!(&owner.statements[index].kind,
                    SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id: copied, .. }
                        if AsyncStateMachineGraph::is_side_effect_free(value.as_ref())
                            && (*copied == local)))
            });
            if copied_live_skip {
                continue;
            }
            // 读者是一句无副作用的局部赋值、且那颗局部折完之后又没人读时不算。
            let copied_dead = self.blocks.get(&block).is_some_and(|owner| {
                matches!(&owner.statements[index].kind,
                    SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { .. }
                        if AsyncStateMachineGraph::is_side_effect_free(value.as_ref())))
            });
            if copied_dead {
                // 需要 copied 的 id 做递归判定；单独取出。
                let copied_id = match &self.blocks[&block].statements[index].kind {
                    SemanticStatementKind::Assign { target, .. } => match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(copied_id) = copied_id
                    && !self.live(copied_id)
                {
                    continue;
                }
            }
            self.liveness.insert(local, true);
            return true;
        }
        false
    }

    /// C# `ScanBlockBackwards`（3041–3095）。
    fn scan_block_backwards(&mut self, scan_block: &SemanticBlock, start_index: usize) -> bool {
        for index in (start_index..scan_block.statements.len()).rev() {
            let statement = &scan_block.statements[index];
            match &statement.kind {
                SemanticStatementKind::Branch { .. }
                | SemanticStatementKind::ConditionalBranch { .. } => continue,
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. }) =>
                {
                    let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                        unreachable!()
                    };
                    let argument = self.needed.contains(target_id);
                    let wanted = argument || self.live(*target_id);
                    if self.lookup(value) {
                        if wanted {
                            return false;
                        }
                        continue;
                    }
                    if !wanted && AsyncStateMachineGraph::is_side_effect_free(value.as_ref()) {
                        continue;
                    }
                    self.kept.insert(0, statement.clone());
                    self.needed.remove(target_id);
                    for node in SemanticExpressionWalk::all(Some(value)) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            self.needed.insert(*id);
                        }
                    }
                }
                SemanticStatementKind::Expression { value } if self.lookup(value) => continue,
                _ => {
                    self.kept.insert(0, statement.clone());
                    for node in SemanticExpressionWalk::all_statement(statement) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            self.needed.insert(*id);
                        }
                    }
                }
            }
        }
        true
    }
}

/// C# `TryConvertToInt`（5183–5194）。
fn try_convert_to_int(value: &ConstValue) -> Option<i32> {
    match value {
        ConstValue::I32(v) => Some(*v),
        ConstValue::I64(v) if (*v as i64) >= i32::MIN as i64 && (*v as i64) <= i32::MAX as i64 => {
            Some(*v as i32)
        }
        ConstValue::U32(v) if *v <= i32::MAX as u32 => Some(*v as i32),
        ConstValue::U64(v) if *v <= i32::MAX as u64 => Some(*v as i32),
        ConstValue::I16(v) => Some(*v as i32),
        ConstValue::U16(v) => Some(*v as i32),
        ConstValue::U8(v) => Some(*v as i32),
        ConstValue::I8(v) => Some(*v as i32),
        _ => None,
    }
}

/// C# `FieldReceiverHash`（5146–5157）的便宜结构等价哈希：哈希值只用于
/// `ReceiverKey` 的段内区分（键仅在一个方法内用来归同一次派发）。
fn field_receiver_hash(expression: &SemanticExpression) -> u64 {
    fn hash_field(
        expression: &SemanticExpression,
        state: &mut std::collections::hash_map::DefaultHasher,
    ) {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &expression.kind
        else {
            return;
        };
        key.declaring_type.namespace.hash(state);
        key.declaring_type.name.hash(state);
        key.name.hash(state);
        is_static.hash(state);
        match receiver {
            None => {}
            Some(inner) => match &inner.kind {
                SemanticExpressionKind::Parameter { index, .. } => {
                    'p'.hash(state);
                    index.hash(state);
                }
                SemanticExpressionKind::Local { id, .. } => {
                    'l'.hash(state);
                    id.hash(state);
                }
                SemanticExpressionKind::Field { .. } => {
                    'f'.hash(state);
                    hash_field(inner, state);
                }
                _ => {}
            },
        }
    }
    let mut state = std::collections::hash_map::DefaultHasher::new();
    hash_field(expression, &mut state);
    state.finish()
}

fn same_option_key(left: &Option<TypeKey>, right: &Option<TypeKey>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

fn returned_id(expression: &Arc<SemanticExpression>) -> i32 {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => i32::MIN,
    }
}

/// `IInstanceFieldLookup as IMethodReturnTypeLookup` shim for `closed_supertype`
/// (same pattern as `local_type_solver::ReturnsFromFields`).
struct ReturnsFromFields<'a>(&'a dyn IInstanceFieldLookup);

impl IMethodReturnTypeLookup for ReturnsFromFields<'_> {
    fn method_return_type(
        &self,
        method: &khymics_core::model::MethodKey,
    ) -> Option<TypeConstraint> {
        self.0.method_return_type(method)
    }

    fn closed_supertype(&self, ty: &TypeKey, definition: &TypeKey) -> Option<TypeKey> {
        self.0.closed_supertype(ty, definition)
    }
}

/// C# 的 `resolver as INamedMethodResolver`（`ReceiverDeclaredType` 的 named 参数）。
/// Rust 经 `IVirtualDispatchResolver::named_resolver` 默认方法等价面：实现方若
/// 同一对象兼实现具名方法解析则返回自身，否则 `None`（与 C# 的 `as` 失败一致）。
pub(crate) fn resolver_named(
    resolver: &dyn IVirtualDispatchResolver,
) -> Option<&dyn INamedMethodResolver> {
    resolver.named_resolver()
}
