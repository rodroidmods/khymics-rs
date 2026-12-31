//! Port of `Khymics.Decompiler/Semantics/MethodInfoCallFolding.cs`.
//!
//! 已移植：`Apply`/`ApplyCore` 骨架（C# 52–180，本文件 `MethodInfoRun`）、
//! `InvokerResultStores`/`InvokerResultWidth`（192–239）、
//! `WithStackPassedTail`（250–357）、`NameGenericVirtualCall` 全签名
//! （442–466）、`Rewrite` 三重载 + `RewriteChildren`（751–953，结构递归与
//! 已规划调用的建点部分）、`PlannedCall`（954–968）、`CallType` 族
//! （2162–2264）、`CollectLocals`/`CallExpressions`（5722–5771），以及
//! 此前落地的公开助手：`IsCompilerHiddenMethodInfo` /
//! `WithoutCompilerHiddenMethodInfo`（558–635）、
//! `IsInvokerProtocolCall` + `ProtocolCall` + `TryStripInvokerTarget` +
//! `TryMethodInfoFieldLoad` + `SameMethodInfoRoot` + `TryMetadataMethod` 链
//! （3153–3457、3470–3497、3810–3822、4044–4096、4301–4404）、
//! `IsGenericVirtualLookup` + `IsGenericInvokeHelper`（500–547、5810–5819）、
//! `FoldUndefinedArguments`（6237–6311）、`UsageNameOf` 镜像、
//! `StackCells`/`IsMethodInfoPointer`（362–382）、
//! `WithoutCallingMethodHints`（391–439）、`DropSpentGenericVirtualLookups`
//! （474–498）、`StripCompilerHiddenMethodInfoArguments` +
//! `CarriesHiddenMethodInfoSlot` + `TrimToDeclaredArguments`（637–740）。
//! NOTE(port): `TryPlan` 的 usage 名臂与 `TryPlanAtMethodIndex`（970–1005、
//! 1077–1171）已接线，`TryBind`/`TryMatch`/`BindMatchedCall`/`SameShape`/
//! `TryFallbackNamedCall`（1615–1792、2266–2554、2856–2920）与 `Instantiate`
//! （1179–1425）已移植；`ArgArrayStores` 簇（4415–5036、5371）、
//! `TryFindMethodInfoAt`/`TryMetadataMethod` 全量链（3077–3457）、
//! `TryPlanInvoker`（3499–3762）、`TryPlanConstrainedCallData`（4470–4576）、
//! `CollectMethodInfoLocals`（5690）与 `AssignmentsForMethodInfo` 合意轮次
//! （5914–6143）已接线，`try_plan` 三条余臂（constrained / invoker /
//! 直接 ABI）不再恒 `None`。逐处 NOTE(port) 记剩余近似：`Operation` 字段
//! 缺位按名字降级、`IVirtualDispatchResolver` 无 trait-object downcast
//! （走 `apply_with_dispatch_resolver` 槽）、`Visible` / 语句身份按结构相等
//! 与 (块, 序号) 近似引用相等。
//! C# 是有状态实例（`t_declaring`/`t_consumedArgSlots`/
//! `t_invokerResultWidths` 按引用相等字典/`t_registerDefinitions`/
//! `t_exactMethod`）：`MethodInfoRun` 对应前四者与 `t_exactMethod`，
//! `t_invokerResultWidths` 按值结构相等近似引用相等（既有惯例，见
//! `invoker_result_stores`）。
//! 已移植的代码保持 C# 判据不变。

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSourceKind};
use khymics_core::ir::{
    ByRefDirection, CallDispatch, ConstValue, InlinedAccessorKind, ManagedArrayType, SemanticBlock,
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::disasm::call_abi;
use khymics_frontend::disasm::aapcs64_models::{Aapcs64Type, Aapcs64TypeKind};

use super::address_form::AddressForm;
use super::allocation_ctor_folding::{try_parse_type_usage_name, type_key_from_full_name};
use super::delegate_types::DelegateTypes;
use super::frame_addresses::FrameAddresses;
use super::frame_operand_canonicalization::FrameOperandCanonicalization;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::hfa_value_packing::HfaValuePacking;
use super::indirect_result_abi::IndirectResultAbi;
use super::register_lanes::RegisterLanes;
use super::rgctx_type_folding::RgctxTypeFolding;
use super::semantic_call_names::SemanticCallNames;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    AbiLayoutClassifier, DispatchMethodInfo, IInstanceFieldLookup, INamedMethodResolver,
    IStaticFieldLookup, IVirtualDispatchResolver, is_two_register_aggregate,
};
use super::shared_generic_use_folding::SharedGenericUseFolding;
use super::virtual_dispatch_folding::VirtualDispatchFolding;
use super::writeback_folding::STORE_WRITEBACK;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

#[derive(Clone, Debug)]
pub struct MethodInfoCallFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// MethodInfo 间接调用的折叠（ABI 调用与 Invoker 调用两种协议）。
pub struct MethodInfoCallFolding;

const METADATA_METHOD_PREFIX: &str = "metadata.method:";
/// MethodInfo 代码指针区末端（methodPointer / virtualMethodPointer / invoker_method）。
const METHOD_INFO_CODE_POINTER_END: i64 = 16;

/// AAPCS64 的整型实参寄存器 x0–x7（C# 183）。
const INTEGER_ARGUMENT_REGISTERS: usize = 8;

/// C# 有状态实例（31–65）：`t_declaring` / `t_consumedArgSlots` /
/// `t_registerDefinitions` / `t_invokerResultWidths` / `t_exactMethod`。
struct MethodInfoRun<'run> {
    /// 正在折的方法的声明类型（C# 38）。
    declaring: TypeKey,
    /// 这一遍里已规划的 invoker 调用读进实参的 args[] 格（帧基址局部, 位移）（C# 41）。
    consumed_arg_slots: HashSet<(i32, i64)>,
    /// SIMD 寄存器局部的全部赋值（`VirtualDispatchFolding.CollectRegisterDefinitions`，C# 64）。
    register_definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    /// 按 Invoker 协议收出、结果是定宽标量的调用 `(call, width)`（C# 47）。
    /// NOTE(port): C# 用 `ReferenceEqualityComparer` 字典；Rust 侧按结构值
    /// 相等查找（既有惯例的近似，见 `invoker_result_stores`）。
    invoker_result_widths: Vec<(Arc<SemanticExpression>, i32)>,
    /// C# 的 `t_exactMethod`（按 (接口, 槽) 解出的确切方法），`TryFindMethodInfoAt` 每次开始清空。
    exact_method: Option<DispatchMethodInfo>,
    /// C# 的 `resolver as IVirtualDispatchResolver`：经
    /// `INamedMethodResolver::virtual_dispatch_resolver` 借用面取回；显式入口可覆盖。
    dispatch_resolver: Option<Arc<dyn IVirtualDispatchResolver>>,
    /// C# 各处 `lookup as IInstanceFieldLookup` 读到的实例字段查找（`TryBind` 的
    /// `fields`、`Instantiate`、`CallType` 的 `layout`、`InvokerResultWidth`）。
    /// `apply` 经 `IStaticFieldLookup::instance_fields_lookup` 借用面取回；显式入口可覆盖。
    fields: Option<&'run dyn IInstanceFieldLookup>,
}

impl<'run> MethodInfoRun<'run> {
    fn new(method: &SemanticMethod) -> Self {
        Self {
            declaring: method.method.declaring_type.clone(),
            consumed_arg_slots: HashSet::new(),
            register_definitions: VirtualDispatchFolding::collect_register_definitions(method),
            invoker_result_widths: Vec::new(),
            exact_method: None,
            dispatch_resolver: None,
            fields: None,
        }
    }
}

/// C# `ConstrainedCallPrep`（4406–4413）。
#[derive(Clone)]
struct ConstrainedCallPrep {
    target_local_id: i32,
    is_static: bool,
    type_arg: SemanticExpression,
    method_arg: SemanticExpression,
    obj_buffer_arg: Option<SemanticExpression>,
    data_buffer_arg: SemanticExpression,
    #[allow(dead_code)]
    box_buffer_arg: Option<SemanticExpression>,
}

/// C# `ArgArrayStores`（4415–4422）。
/// NOTE(port): `visible` 的键 C# 按引用相等，Rust 侧按结构值相等查找
/// （`store` 收集时克隆的节点与规划时传入的 `call` 结构相等）；
/// `consumed_constrained_preps` 用 `RefCell` 是因为 `try_plan` 只拿到
/// `&ArgArrayStores`，而 C# 把它当可变集合往里填。
struct ArgArrayStores {
    by_local: IndexMap<i32, Arc<[SemanticExpression]>>,
    by_address: IndexMap<(i32, i64), SemanticExpression>,
    visible: Vec<(
        Arc<SemanticExpression>,
        IndexMap<(i32, i64), SemanticExpression>,
    )>,
    pointer_size: i64,
    all_definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    constrained_preps: Option<IndexMap<i32, ConstrainedCallPrep>>,
    /// C# `ConsumedConstrainedPreps`：`TryPlanConstrainedCallData` 规划成功后填入。
    consumed_constrained_preps: Option<RefCell<HashSet<i32>>>,
}

/// C# `RegisterClassReorderStatus`（2578–2583）。
#[derive(Clone, Copy, PartialEq, Eq)]
enum RegisterReorderStatus {
    NotInterleaved,
    Reordered,
    Mismatch,
}

/// C# `PlannedCall`（954–968）。`consumed_arg_slots` 在 Rust 侧用定长 `Vec`
/// 代 `ImmutableArray<(int, long)>`（空 = `default`）。
#[derive(Clone)]
struct PlannedCall {
    method: MethodKey,
    name: Arc<str>,
    receiver: Option<Arc<SemanticExpression>>,
    arguments: Arc<[SemanticExpression]>,
    return_type: Option<TypeConstraint>,
    parameter_types: Arc<[TypeConstraint]>,
    dispatch: CallDispatch,
    structure_return: Option<Arc<SemanticExpression>>,
    usage_instance: Option<MethodKey>,
    consumed_arg_slots: Vec<(i32, i64)>,
    invoker_result: bool,
    is_fully_shared_callee: bool,
    shared_generic_pointer_param_mask: u64,
    receiver_read: Option<bool>,
}

impl MethodInfoCallFolding {
    /// C# `Apply`（52–68）：建有状态实例后走 `ApplyCore`。
    pub fn apply(
        method: SemanticMethod,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> MethodInfoCallFoldingResult {
        let mut run = MethodInfoRun::new(&method);
        // C# 的 `lookup as IInstanceFieldLookup` / `resolver as IVirtualDispatchResolver`。
        run.fields = lookup
            .and_then(|lookup| lookup.instance_fields_lookup())
            .map(|fields| fields as &dyn IInstanceFieldLookup);
        run.dispatch_resolver = resolver
            .and_then(|resolver| resolver.virtual_dispatch_resolver());
        run.apply_core(method, resolver, abi, lookup)
    }

    /// 同 `apply`，但可显式覆盖 C# 的 `lookup as IInstanceFieldLookup` 面
    /// （`TryBind` 的接收者失配判定、`Instantiate` 的元数据签名回填、
    /// `CallType` 的值类型返回臂、`InvokerResultWidth` 的枚举宽度臂）。
    /// 未给时经 `lookup.instance_fields_lookup()` 借用面取回。
    pub fn apply_with_instance_fields(
        method: SemanticMethod,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
        fields: Option<Arc<dyn IInstanceFieldLookup>>,
    ) -> MethodInfoCallFoldingResult {
        let mut run = MethodInfoRun::new(&method);
        run.fields = fields
            .as_deref()
            .or_else(|| {
                lookup
                    .and_then(|lookup| lookup.instance_fields_lookup())
                    .map(|fields| fields as &dyn IInstanceFieldLookup)
            });
        run.dispatch_resolver = resolver
            .and_then(|resolver| resolver.virtual_dispatch_resolver());
        run.apply_core(method, resolver, abi, lookup)
    }

    /// 同 `apply`，但可显式覆盖 C# 的 `resolver as IVirtualDispatchResolver` 面
    /// （`AssignmentsForMethodInfo` 合意、`CollectMethodInfoLocals`、
    /// `TryFindMethodInfoAt` 与 invoker 的 vtable/接口槽臂都读它）。
    /// 未给时经 `resolver.virtual_dispatch_resolver()` 借用面取回。
    pub fn apply_with_dispatch_resolver(
        method: SemanticMethod,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
        dispatch_resolver: Option<Arc<dyn IVirtualDispatchResolver>>,
    ) -> MethodInfoCallFoldingResult {
        let mut run = MethodInfoRun::new(&method);
        run.dispatch_resolver = dispatch_resolver
            .or_else(|| resolver.and_then(|resolver| resolver.virtual_dispatch_resolver()));
        // C# 的 `lookup as IInstanceFieldLookup`。
        run.fields = lookup
            .and_then(|lookup| lookup.instance_fields_lookup())
            .map(|fields| fields as &dyn IInstanceFieldLookup);
        run.apply_core(method, resolver, abi, lookup)
    }

    /// 同时带上 C# 的 `lookup as IInstanceFieldLookup` 与
    /// `resolver as IVirtualDispatchResolver` 两个降级面（管线装配的主入口）。
    pub fn apply_with_resolvers(
        method: SemanticMethod,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
        fields: Option<Arc<dyn IInstanceFieldLookup>>,
        dispatch_resolver: Option<Arc<dyn IVirtualDispatchResolver>>,
    ) -> MethodInfoCallFoldingResult {
        let mut run = MethodInfoRun::new(&method);
        run.fields = fields.as_deref();
        run.dispatch_resolver = dispatch_resolver;
        run.apply_core(method, resolver, abi, lookup)
    }

    /// il2cpp 2020–6000 托管入口的隐藏 `MethodInfo*`：`runtime.methodinfo`，
    /// 或指向**本次被调方法**的 `metadata.method:` usage（C# 558–594）。
    /// C# `IsCompilerHiddenMethodInfo(expression, assignments, calleeName)`。
    pub fn is_compiler_hidden_method_info_in(
        expression: &Arc<SemanticExpression>,
        assignments: Option<&Definitions>,
        callee_name: Option<&str>,
    ) -> bool {
        Self::is_hidden_with(expression, assignments, callee_name)
    }

    fn is_hidden_with(
        expression: &Arc<SemanticExpression>,
        assignments: Option<&Definitions>,
        callee_name: Option<&str>,
    ) -> bool {
        let mut current = expression.clone();
        for _ in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definitions) = assignments
                && let Some(definition) = definitions.get(id)
            {
                current = definition.clone();
                continue;
            }
            let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind else {
                return false;
            };
            if name.starts_with("runtime.methodinfo") {
                return true;
            }
            return match callee_name {
                Some(callee) if !callee.is_empty() => {
                    usage_method_name(name).is_some_and(|usage| usage == callee)
                }
                _ => false,
            };
        }
        false
    }

    /// C# `WithoutCompilerHiddenMethodInfo(call)`（596–613）：去掉调用的隐藏
    /// MethodInfo 实参；callee 名取 `Method.Name`，取不到按 `SemanticCallNames`。
    /// NOTE(port): C# 的 `assignments` 参数在已落地的单参签名里没有；
    /// 按空表处理（只剥直写的 `runtime.methodinfo` / usage 型）。
    pub fn without_compiler_hidden_method_info(
        call: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        Self::without_hidden_in_call(&call, None)
    }

    /// C# `WithoutCompilerHiddenMethodInfo(arguments, assignments, calleeName)`（615–635）。
    pub fn without_compiler_hidden_method_info_list_in(
        expressions: Arc<[SemanticExpression]>,
        assignments: Option<&Definitions>,
        callee_name: Option<&str>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions;
        }
        let kept: Vec<SemanticExpression> = expressions
            .iter()
            .filter(|argument| {
                !Self::is_hidden_with(&Arc::new((*argument).clone()), assignments, callee_name)
            })
            .cloned()
            .collect();
        if kept.len() == expressions.len() {
            return expressions;
        }
        Arc::from(kept)
    }

    /// NOTE(port): 已落地签名（无 assignments）——按空表 + callee 取名走。
    pub fn without_compiler_hidden_method_info_list(
        expressions: Arc<[SemanticExpression]>,
    ) -> Arc<[SemanticExpression]> {
        Self::without_compiler_hidden_method_info_list_in(expressions, None, None)
    }

    fn without_hidden_in_call(
        call: &Arc<SemanticExpression>,
        assignments: Option<&Definitions>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            arguments, method, ..
        } = &call.kind
        else {
            return call.clone();
        };
        if arguments.is_empty() {
            return call.clone();
        }
        let callee: Option<String> = match method {
            Some(key) if !key.name.is_empty() => Some(key.name.to_string()),
            _ => SemanticCallNames::method_name(Some(call.as_ref())),
        };
        let kept = Self::without_compiler_hidden_method_info_list_in(
            arguments.clone(),
            assignments,
            callee.as_deref(),
        );
        if kept.len() == arguments.len() {
            return call.clone();
        }
        Self::replace_call_arguments(call, kept)
    }

    fn replace_call_arguments(
        call: &Arc<SemanticExpression>,
        arguments: Arc<[SemanticExpression]>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
            ..
        } = &call.kind
        else {
            return call.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments,
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        })
    }

    /// C# `IsInvokerProtocolCall(call, assignments, lookup)`.
    pub fn is_invoker_protocol_call_in(
        call: &Arc<SemanticExpression>,
        assignments: &Definitions,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &call.kind else {
            return false;
        };
        if name.as_ref() != "call.indirect" {
            return false;
        }
        let stripped = Self::protocol_call(call, assignments);
        Self::try_strip_invoker_target(&stripped, assignments, lookup).is_some()
    }

    /// C# `ProtocolCall`（3481–3497）：按位置对协议时剥掉 SIMD 寄存器里的东西，
    /// 并带上与返回调用实参对齐的寄存器表（`out protocolRegisters`）。
    fn protocol_call_with_registers(
        call: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> (Arc<SemanticExpression>, Option<Arc<[Arc<str>]>>) {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            argument_registers,
            ..
        } = &call.kind
        else {
            return (call.clone(), None);
        };
        if arguments.is_empty() {
            return (call.clone(), None);
        }
        let recorded: Option<&Arc<[Arc<str>]>> = (!argument_registers.is_empty()
            && argument_registers.len() == arguments.len())
        .then_some(argument_registers);
        let kept: Vec<SemanticExpression> = arguments
            .iter()
            .enumerate()
            .filter(|(index, argument)| {
                let register = recorded.map(|regs| &*regs[*index]);
                !Self::is_vector_argument(&Arc::new((*argument).clone()), register, assignments)
            })
            .map(|(_, argument)| argument.clone())
            .collect();
        if kept.len() == arguments.len() {
            return (call.clone(), recorded.map(|regs| (*regs).clone()));
        }
        let mut next = (**call).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: slot,
            argument_registers: slots,
            ..
        } = &mut next.kind
        {
            *slot = Arc::from(kept);
            if let Some(recorded) = recorded {
                let kept_regs: Vec<Arc<str>> = recorded
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| {
                        let register = Some(&*recorded[*index]);
                        !Self::is_vector_argument(
                            &Arc::new(arguments[*index].clone()),
                            register,
                            assignments,
                        )
                    })
                    .map(|(_, reg)| reg.clone())
                    .collect();
                *slots = Arc::from(kept_regs);
            }
        }
        let protocol_registers = if recorded.is_some() {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                argument_registers: slots,
                ..
            } = &next.kind
            {
                Some(slots.clone())
            } else {
                None
            }
        } else {
            None
        };
        (Arc::new(next), protocol_registers)
    }

    /// C# `ProtocolCall` 的无寄存器表投影（既有调用点只用返回的调用）。
    fn protocol_call(
        call: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> Arc<SemanticExpression> {
        Self::protocol_call_with_registers(call, assignments).0
    }

    /// C# `IsVectorArgument`（3810–3816）+ `IsVectorClobber`（3818–3822）。
    fn is_vector_argument(
        argument: &Arc<SemanticExpression>,
        register: Option<&str>,
        assignments: &Definitions,
    ) -> bool {
        if register.is_some_and(|reg| reg.starts_with('v')) {
            return true;
        }
        if VirtualDispatchFolding::is_simd_register(argument) {
            return true;
        }
        if let SemanticExpressionKind::Local { id, .. } = &argument.kind
            && let Some(defined) = assignments.get(id)
            && let SemanticExpressionKind::Unknown { reason, .. } = &defined.kind
        {
            return reason.starts_with("调用破坏了 caller-saved 寄存器 v");
        }
        false
    }

    /// C# `TryStripInvokerTarget`（4044–4096）：末格是 MethodInfo 的字段读、
    /// 位移是画像里的 `invoker_method`（没有画像时 8 / 16），且与第 1 格同根。
    /// 返回去掉末格的协议实参；认不出为 `None`。
    pub fn try_strip_invoker_target(
        call: &Arc<SemanticExpression>,
        assignments: &Definitions,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> Option<Arc<[SemanticExpression]>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &call.kind
        else {
            return None;
        };
        if name.as_ref() != "call.indirect" || arguments.len() < 5 {
            return None;
        }
        let (target_base, target_offset) = Self::try_method_info_field_load(
            &Arc::new(arguments[arguments.len() - 1].clone()),
            assignments,
            lookup,
            0,
        )?;
        if let Some(invoker) = lookup.and_then(|l| l.method_info_invoker_method_displacement())
            && target_offset != invoker
        {
            return None;
        }
        if lookup
            .and_then(|l| l.method_info_invoker_method_displacement())
            .is_none()
            && !matches!(target_offset, 8 | 16)
        {
            return None;
        }
        if !Self::same_method_info_root(&Arc::new(arguments[1].clone()), &target_base, assignments)
        {
            return None;
        }
        Some(Arc::from(arguments[..arguments.len() - 1].to_vec()))
    }

    /// C# `TryMethodInfoFieldLoad`（4301–4369）。
    fn try_method_info_field_load(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
        lookup: Option<&dyn IStaticFieldLookup>,
        depth: i32,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        if depth >= 16 {
            return None;
        }
        let current = Self::unwrap(expression, assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if name.as_ref() == "load.compound_part" && arguments.len() >= 2 {
            let lane = SemanticConstants::try_int64(&arguments[1])?;
            if !(0..=1024).contains(&lane) {
                return None;
            }
            // ldp 两个指针：part 1 是下一格。MethodInfo 字段全是指针宽。
            let lane_bytes = lookup
                .and_then(|l| l.pointer_size())
                .filter(|size| *size > 0 && *size <= 8)
                .unwrap_or(8);
            let lane_offset = lane * lane_bytes;
            let inner_arg = Arc::new(arguments[0].clone());
            if let Some((method_info, inner)) =
                Self::try_method_info_field_load(&inner_arg, assignments, lookup, depth + 1)
            {
                return inner
                    .checked_add(lane_offset)
                    .map(|offset| (method_info, offset));
            }
            return Some((Self::unwrap(&inner_arg, assignments), lane_offset));
        }
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return None;
        }
        let method_info = Arc::new(arguments[0].clone());
        if arguments.len() < 2 {
            return Some((method_info, 0));
        }
        let offset = SemanticConstants::try_int64(&arguments[1])?;
        Some((method_info, offset))
    }

    /// C# `SameMethodInfoRoot`（4371–4404）。
    fn same_method_info_root(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> bool {
        if let SemanticExpressionKind::Local { id: left_id, .. } = &left.kind
            && let SemanticExpressionKind::Local { id: right_id, .. } = &right.kind
            && left_id == right_id
        {
            return true;
        }
        let a = Self::unwrap(left, assignments);
        let b = Self::unwrap(right, assignments);
        if let SemanticExpressionKind::Local { id: left_id, .. } = &a.kind
            && let SemanticExpressionKind::Local { id: right_id, .. } = &b.kind
            && left_id == right_id
        {
            return true;
        }
        if let SemanticExpressionKind::Call {
            method: Some(left_key),
            ..
        } = &a.kind
            && let SemanticExpressionKind::Call {
                method: Some(right_key),
                ..
            } = &b.kind
            && usage_name_of_method_key(left_key) == usage_name_of_method_key(right_key)
        {
            return true;
        }
        match (
            Self::try_metadata_method_name(left, assignments),
            Self::try_metadata_method_name(right, assignments),
        ) {
            (Some(left_name), Some(right_name)) => left_name == right_name,
            _ => false,
        }
    }

    /// C# `TryMetadataMethod` 的名字面投影（3153–3293）：无 resolver/lookup
    /// 的静态判据走全量链核心，`exact`/类型实参/派发丢弃。
    /// NOTE(port): C# 实例版会写 `t_exactMethod`；静态投影的调用点都是只看
    /// 名字的守卫（`SameMethodInfoRoot`、`UserArguments`、`IsMethodPointerLike`、
    /// `IsMethodInfoOnlyArguments`），且 `TryFindMethodInfoAt` 每次开始先清空，
    /// 丢弃该副作用不改变结果。
    fn try_metadata_method_name(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> Option<String> {
        let mut exact: Option<DispatchMethodInfo> = None;
        Self::try_metadata_method_core(expression, assignments, None, None, None, &mut exact)
            .map(|(name, _, _)| name)
    }

    /// C# `TryMetadataMethod`（3179–3293）：沿局部定义与 load 链找 MethodInfo 的
    /// usage 名、方法类型实参与派发方式；接口槽路把解出的确切方法写进
    /// `exact`（C# 的 `t_exactMethod`，由 `MethodInfoRun` 持有）。
    fn try_metadata_method_core(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
        dispatch_resolver: Option<&dyn IVirtualDispatchResolver>,
        lookup: Option<&dyn IStaticFieldLookup>,
        dispatch_objects: Option<&HashSet<i32>>,
        exact: &mut Option<DispatchMethodInfo>,
    ) -> Option<(String, Option<TypeKey>, CallDispatch)> {
        let mut current = expression.clone();
        let mut from_method_info_load = false;
        let mut loads: i32 = 0;
        let mut last_read_offset: i64 = 0;
        for _ in 0..16 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    let id = *id;
                    // 隔着两层读落到同一次调用的另一个实参对象上：判虚调用，不认 usage。
                    if loads >= 2 && dispatch_objects.is_some_and(|objects| objects.contains(&id)) {
                        return None;
                    }
                    current = assignments.get(&id)?.clone();
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } => {
                    let name_str = name.to_string();
                    let args = arguments.clone();
                    if name_str.starts_with(METADATA_METHOD_PREFIX) {
                        // 紧贴 usage 的那次读不在代码指针格上：读的是数据格，不认。
                        if last_read_offset > METHOD_INFO_CODE_POINTER_END {
                            return None;
                        }
                        let method_type_argument = Self::usage_instantiation_argument(&current);
                        return Some((name_str, method_type_argument, CallDispatch::Direct));
                    }
                    if Self::is_generic_invoke_helper(&name_str)
                        || (name_str == "call.unknown" && args.len() == 2)
                    {
                        if name_str == "call.unknown"
                            && !Self::is_unbound_generic_invoke(&current, Some(assignments))
                        {
                            return None;
                        }
                        let (found_name, method_type_argument) =
                            Self::try_helper_method_usage_typed(&current, assignments)?;
                        let dispatch = Self::generic_invoke_dispatch(&name_str);
                        return Some((found_name, method_type_argument, dispatch));
                    }
                    // usage 先收成 0 实参方法组再当 MethodInfo* 读的：只认隔一次读进来。
                    // (Call 臂在下方 kind 分支处理。)
                    if let Some((found_name, method_type_argument)) =
                        Self::try_virtual_invoke_data_method(
                            &current,
                            assignments,
                            dispatch_resolver,
                            lookup,
                            exact,
                        )
                    {
                        return Some((found_name, method_type_argument, CallDispatch::Interface));
                    }
                    if matches!(
                        name_str.as_str(),
                        "load.unknown" | "load.compound" | "load.compound_part"
                    ) && !args.is_empty()
                    {
                        last_read_offset = if name_str != "load.compound_part" && args.len() >= 2 {
                            SemanticConstants::try_int64(&args[1]).unwrap_or(0)
                        } else {
                            0
                        };
                        current = Arc::new(args[0].clone());
                        from_method_info_load = true;
                        loads += 1;
                        continue;
                    }
                    return None;
                }
                // usage 先被收成 0 实参方法组（`List<object>.Item`），再被当成 MethodInfo* 去读。
                SemanticExpressionKind::Call {
                    method: Some(key),
                    receiver,
                    arguments,
                    ..
                } if from_method_info_load
                    && loads == 1
                    && receiver.is_none()
                    && arguments.is_empty() =>
                {
                    let name = usage_name_of_method_key(key);
                    let method_type_argument = if key.generic_arguments.len() == 1 {
                        Some(key.generic_arguments[0].clone())
                    } else {
                        None
                    };
                    return Some((name, method_type_argument, CallDispatch::Direct));
                }
                _ => return None,
            }
        }
        None
    }

    /// C# `TryVirtualInvokeDataMethod`（3295–3343）：接口慢路径 lookup 之后的第二格。
    fn try_virtual_invoke_data_method(
        load: &Arc<SemanticExpression>,
        assignments: &Definitions,
        dispatch_resolver: Option<&dyn IVirtualDispatchResolver>,
        lookup: Option<&dyn IStaticFieldLookup>,
        exact: &mut Option<DispatchMethodInfo>,
    ) -> Option<(String, Option<TypeKey>)> {
        let resolver = dispatch_resolver?;
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &load.kind
        else {
            return None;
        };
        if !matches!(
            name.as_ref(),
            "load.unknown" | "load.compound" | "load.compound_part"
        ) {
            return None;
        }
        let pointer = lookup
            .and_then(|l| l.pointer_size())
            .filter(|size| *size > 0 && *size <= 8)
            .unwrap_or(8);
        let lookup_call: Option<Arc<SemanticExpression>> = if name.as_ref() == "load.compound_part"
            && arguments.len() >= 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(1)
        {
            let packed = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
            match &packed.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: inner_name,
                    arguments: inner_arguments,
                    ..
                } if matches!(inner_name.as_ref(), "load.unknown" | "load.compound")
                    && !inner_arguments.is_empty() =>
                {
                    Some(Arc::new(inner_arguments[0].clone()))
                }
                _ => Some(packed),
            }
        } else if arguments.len() >= 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(pointer)
        {
            Some(Arc::new(arguments[0].clone()))
        } else {
            None
        };
        let lookup_call = lookup_call?;
        Self::try_interface_lookup_usage(&lookup_call, assignments, resolver, exact)
    }

    /// C# `TryInterfaceLookupUsage`（3345–3370）：按 (接口, 槽) 解出方法并记进 `exact`。
    fn try_interface_lookup_usage(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
        resolver: &dyn IVirtualDispatchResolver,
        exact: &mut Option<DispatchMethodInfo>,
    ) -> Option<(String, Option<TypeKey>)> {
        let (interface_name, assembly, slot) =
            Self::try_read_interface_lookup(expression, assignments)?;
        let info = resolver.resolve_interface_method_assembly(
            &interface_name,
            slot,
            None,
            if assembly.is_empty() {
                None
            } else {
                Some(assembly.as_str())
            },
        )?;
        let name = usage_name_of_method_key(&info.method);
        let method_type_argument = if info.method.generic_arguments.len() == 1 {
            Some(info.method.generic_arguments[0].clone())
        } else {
            None
        };
        *exact = Some(info);
        Some((name, method_type_argument))
    }

    /// C# `TryReadInterfaceLookup`（3380–3407）：`(obj, iface, slot)` 与
    /// `get_interface_invoke_data(slot, obj, iface)` 两种排列都认。
    /// NOTE(port): `Operation: RuntimeOperation.Interface` 臂在 Rust IR 无
    /// `Operation` 字段，按名字降级（`il2cpp.interface` / 含 `generic_interface`）。
    fn try_read_interface_lookup(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> Option<(String, String, i32)> {
        let current = Self::unwrap(expression, assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !(name.as_ref() == "call.unknown"
            || name.as_ref() == "il2cpp.interface"
            || name.as_ref().contains("generic_interface")
            || current.runtime_operation()
                == Some(super::runtime_operations::RuntimeOperation::Interface))
        {
            return None;
        }
        if arguments.len() < 3 {
            return None;
        }
        if let (Some((interface_name, assembly)), Some(slot)) = (
            Self::try_interface_type_name(&Arc::new(arguments[1].clone()), assignments),
            Self::try_interface_slot(&Arc::new(arguments[2].clone()), assignments),
        ) {
            return Some((interface_name, assembly, slot));
        }
        let slot = Self::try_interface_slot(&Arc::new(arguments[0].clone()), assignments)?;
        let (interface_name, assembly) =
            Self::try_interface_type_name(&Arc::new(arguments[2].clone()), assignments)?;
        Some((interface_name, assembly, slot))
    }

    /// C# `TryInterfaceSlot`（3409–3423）。
    fn try_interface_slot(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> Option<i32> {
        let unwrapped = Self::unwrap(expression, assignments);
        let value = SemanticConstants::try_int64(&unwrapped)?;
        if !(0..=256).contains(&value) {
            return None;
        }
        Some(value as i32)
    }

    /// C# `TryInterfaceTypeName`（3425–3457）。
    fn try_interface_type_name(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> Option<(String, String)> {
        let current = Self::unwrap(expression, assignments);
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind else {
            return None;
        };
        if let Some((assembly, full_name)) = try_parse_type_usage_name(name)
            && !full_name.trim().is_empty()
        {
            return Some((full_name, assembly));
        }
        let full_name = name.strip_prefix("typeof:")?;
        if full_name.trim().is_empty() {
            None
        } else {
            Some((full_name.to_string(), String::new()))
        }
    }

    /// C# `DispatchObjects`（3161–3177）：同一次调用其余实参里的对象局部（连同拷贝链）。
    fn dispatch_objects(
        arguments: &[SemanticExpression],
        method_index: usize,
        assignments: &Definitions,
    ) -> HashSet<i32> {
        let mut objects: HashSet<i32> = HashSet::new();
        for (index, argument) in arguments.iter().enumerate() {
            let mut current: Option<Arc<SemanticExpression>> = if index == method_index {
                None
            } else {
                Some(Arc::new(argument.clone()))
            };
            for _ in 0..8 {
                let Some(step) = current else { break };
                let SemanticExpressionKind::Local { id, .. } = &step.kind else {
                    break;
                };
                let id = *id;
                if !objects.insert(id) {
                    break;
                }
                current = assignments.get(&id).cloned();
            }
        }
        objects
    }

    /// C# `SharedGenericUseFolding.UsageInstantiationArgument`（911–914）的本地镜像
    /// （该助手在 `shared_generic_use_folding.rs` 未落地）：usage 的 `usage_method`
    /// 说的方法实参，或类型格里手搭的引用类型。
    fn usage_instantiation_argument(usage: &Arc<SemanticExpression>) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic { usage_method, .. } = &usage.kind else {
            return None;
        };
        if let Some(method) = usage_method {
            return Self::call_instantiation_argument(method);
        }
        if let TypeConstraint::ManagedReference {
            ty: Some(legacy), ..
        } = &usage.ty
        {
            return Some(legacy.clone());
        }
        None
    }

    /// C# `SharedGenericUseFolding.CallInstantiationArgument`（902–904）镜像。
    fn call_instantiation_argument(method: &MethodKey) -> Option<TypeKey> {
        if method.generic_arguments.len() == 1 {
            let argument = &method.generic_arguments[0];
            if let Some(witness) = SharedGenericUseFolding::concrete_witness(Some(argument)) {
                return Some(witness);
            }
            if SharedGenericUseFolding::is_type_parameter(argument) {
                return Some(argument.clone());
            }
        }
        None
    }

    /// C# `GenericInvokeDispatch`（5821–5824）。
    fn generic_invoke_dispatch(name: &str) -> CallDispatch {
        if name.contains("interface") {
            CallDispatch::Interface
        } else {
            CallDispatch::Virtual
        }
    }

    /// C# `IsGenericInvokeHelper`（5810–5819）。
    fn is_generic_invoke_helper(name: &str) -> bool {
        matches!(name, "il2cpp.virtual" | "il2cpp.interface")
            || name.contains("generic_virtual")
            || name.contains("generic_interface")
    }

    /// C# `IsGenericInvokePreludeCall` 的子集（5773–5775）+ `IsUnboundGenericInvoke`（5785–5802）。
    fn is_unbound_generic_invoke(
        helper: &Arc<SemanticExpression>,
        assignments: Option<&Definitions>,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &helper.kind
        else {
            return false;
        };
        if name.as_ref() != "call.unknown" || arguments.len() != 2 {
            return false;
        }
        if is_managed_object(&arguments[0]) {
            return false;
        }
        let first = match assignments {
            Some(defs) => Self::unwrap(&Arc::new(arguments[0].clone()), defs),
            None => Arc::new(arguments[0].clone()),
        };
        !matches!(&first.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with(METADATA_METHOD_PREFIX))
    }

    /// C# `TryHelperMethodUsage`（5667–5688）：helper 实参里找 `metadata.method:` usage。
    fn try_helper_method_usage(
        helper: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> Option<String> {
        Self::try_helper_method_usage_typed(helper, assignments).map(|(name, _)| name)
    }

    /// `TryHelperMethodUsage` 带方法类型实参的本体（C# 的两个 `out`）。
    fn try_helper_method_usage_typed(
        helper: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> Option<(String, Option<TypeKey>)> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &helper.kind else {
            return None;
        };
        for argument in arguments.iter() {
            let current = Self::unwrap(&Arc::new(argument.clone()), assignments);
            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
                && name.starts_with(METADATA_METHOD_PREFIX)
            {
                let method_type_argument = Self::usage_instantiation_argument(&current);
                return Some((name.to_string(), method_type_argument));
            }
        }
        None
    }

    /// C# `Unwrap`（5882–5900）。
    fn unwrap(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = assignments.get(id)
            {
                current = definition.clone();
                continue;
            }
            return current;
        }
        current
    }

    /// 被调方不读的形参被跨过程优化成 undef 后，寄存器里残留的调用方入口
    /// `runtime.methodinfo` 落到用户形参位置上时写回形参类型默认值
    /// （C# 6233–6311）。无元数据签名的原生函数（`<native>::sub_...`）整段跳过。
    pub fn fold_undefined_arguments(method: SemanticMethod) -> SemanticMethod {
        if method.method.declaring_type.assembly.as_ref() == ""
            && method.method.declaring_type.name.as_ref() == "<native>"
        {
            return method;
        }
        let mut definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let khymics_core::ir::SemanticStatementKind::Assign { target, value } =
                    &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    definitions.entry(*id).or_default().push(value.clone());
                }
            }
        }
        SemanticExpressionMap::map_method(&method, &|expression| {
            Self::fold_undefined_in_call(expression, &definitions)
        })
    }

    fn fold_undefined_in_call(
        expression: Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method: Some(_),
            parameter_types,
            arguments,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if parameter_types.is_empty() || parameter_types.len() != arguments.len() {
            return expression;
        }
        let mut changed = false;
        let mut next_arguments: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        for (index, argument) in arguments.iter().enumerate() {
            let arc = Arc::new(argument.clone());
            if Self::is_undefined(&arc, definitions, &mut HashSet::new()) == Some(true)
                && matches!(
                    parameter_types[index],
                    TypeConstraint::ManagedReference { .. }
                        | TypeConstraint::ManagedValue { .. }
                        | TypeConstraint::Integer { .. }
                        | TypeConstraint::Float { .. }
                        | TypeConstraint::Enum { .. }
                )
            {
                changed = true;
                next_arguments.push(SemanticExpression::new(
                    SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("Default"),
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
                    parameter_types[index].clone(),
                    argument.evidence.clone(),
                ));
            } else {
                next_arguments.push(argument.clone());
            }
        }
        if !changed {
            return expression;
        }
        Self::replace_call_arguments(&expression, Arc::from(next_arguments))
    }

    /// C# 局部函数 `Undefined`（6260–6289）：true = undef、`Some(false)` =
    /// 不是（Unknown 占位）、`None` = 说不清。
    fn is_undefined(
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
        visiting: &mut HashSet<i32>,
    ) -> Option<bool> {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "runtime.methodinfo" && arguments.is_empty() => Some(true),
            SemanticExpressionKind::Unknown { .. } => Some(false),
            SemanticExpressionKind::Local { id, .. } => {
                let values = definitions.get(id)?;
                if !visiting.insert(*id) {
                    return Some(false);
                }
                let mut seen = false;
                for defined in values {
                    match Self::is_undefined(defined, definitions, visiting) {
                        None => {
                            visiting.remove(id);
                            return None;
                        }
                        Some(each) => seen |= each,
                    }
                }
                visiting.remove(id);
                Some(seen)
            }
            _ => None,
        }
    }

    /// C# `NameGenericVirtualCall(method, call, resolver, abi, lookup)`
    /// （442–466）：泛型虚派发的 blr 按它查的那个方法 usage 定名，走的和
    /// `ApplyCore` 同一条 `Rewrite` 路。`virtual_dispatch_folding.rs` 的
    /// `TryPlanGenericVirtualDispatch` 注释里写明的正是这个全签名
    /// （该文件当前没有实际调用点，只有规格注释）。非具名 Call 返回 `None`
    /// （对应 C# 的 `as SemanticExpression.Call`）。
    /// NOTE(port): C# 的 `resolver as IVirtualDispatchResolver` 在 Rust 无
    /// trait-object downcast，本入口的 dispatch 槽恒 `None`（见
    /// `MethodInfoRun.dispatch_resolver`）。
    pub fn name_generic_virtual_call(
        method: SemanticMethod,
        call: Arc<SemanticExpression>,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut run = MethodInfoRun::new(&method);
        let assignments = run.assignments_for_method_info(&method, None, lookup);
        let method_info_locals = run.collect_method_info_locals(&method, &assignments, lookup);
        let arg_stores = MethodInfoRun::collect_arg_array_stores(&method, lookup);
        let mut folded: i32 = 0;
        let rewritten = run.rewrite_expression(
            call,
            &assignments,
            resolver,
            abi,
            lookup,
            &method_info_locals,
            &arg_stores,
            &mut folded,
        );
        match &rewritten.kind {
            SemanticExpressionKind::Call { .. } => Some(rewritten),
            _ => None,
        }
    }

    /// C# `IsGenericVirtualLookup`（500–547）：泛型虚派发的前奏
    /// `GetGenericVirtualMethod(obj->klass->vtable[method->slot].method, method)`
    /// 只为随后那次 `blr` 找膨胀后的 MethodInfo；判据按前两个实参的结构，
    /// 多认的 ABI 残留不算。NOTE(port): C# 的接口臂
    /// `Operation: RuntimeOperation.Interface`（529）在 Rust IR 无 `Operation`
    /// 字段，该臂按名字 `il2cpp.interface` / 含 `generic_interface` 降级——
    /// 与其他族一致（见任务说明）。
    pub fn is_generic_virtual_lookup(expression: &Arc<SemanticExpression>) -> bool {
        Self::is_generic_virtual_lookup_in(expression, &Definitions::new())
    }

    /// C# `IsGenericVirtualLookup(call, assignments)`。
    pub fn is_generic_virtual_lookup_in(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        if Self::is_generic_invoke_helper(name)
            && !matches!(name.as_ref(), "il2cpp.virtual" | "il2cpp.interface")
            && arguments.len() == 2
        {
            return Self::try_helper_method_usage(expression, assignments).is_some();
        }
        if name.as_ref() != "call.unknown" || arguments.len() < 2 {
            return false;
        }
        let slot_method = Arc::new(arguments[0].clone());
        let generic = Arc::new(arguments[1].clone());
        let usage = Self::unwrap(&generic, assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: usage_name, ..
        } = &usage.kind
        else {
            return false;
        };
        if !usage_name.starts_with(METADATA_METHOD_PREFIX) {
            return false;
        }
        let loaded = Self::unwrap(&slot_method, assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: load_name,
            arguments: load_arguments,
            ..
        } = &loaded.kind
        else {
            return false;
        };
        if load_name.as_ref() != "load.unknown" || load_arguments.is_empty() {
            return false;
        }
        let entry = Arc::new(load_arguments[0].clone());
        let is_field_of_usage = |value: &Arc<SemanticExpression>| -> bool {
            let unwrapped = Self::unwrap(value, assignments);
            let SemanticExpressionKind::RuntimeIntrinsic {
                name: inner_name,
                arguments: inner_args,
                ..
            } = &unwrapped.kind
            else {
                return false;
            };
            if inner_name.as_ref() != "load.unknown" || inner_args.is_empty() {
                return false;
            }
            let owner = Self::unwrap(&Arc::new(inner_args[0].clone()), assignments);
            matches!(&owner.kind, SemanticExpressionKind::RuntimeIntrinsic { name: owner_name, .. }
                if owner_name.as_ref() == usage_name.as_ref())
        };
        let unwrapped_entry = Self::unwrap(&entry, assignments);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: entry_name,
            arguments: entry_args,
            ..
        } = &unwrapped_entry.kind
        {
            // NOTE(port): C# 按 `Operation: RuntimeOperation.Interface` 认接口快路径
            // `call.unknown<interface>(obj, M->klass, M->slot)`；Rust 无 Operation，降级为名字判据。
            if (entry_name.as_ref() == "il2cpp.interface"
                || entry_name.as_ref().contains("generic_interface")
                || unwrapped_entry.runtime_operation()
                    == Some(super::runtime_operations::RuntimeOperation::Interface))
                && entry_args.len() >= 3
            {
                return is_field_of_usage(&Arc::new(entry_args[2].clone()))
                    || is_field_of_usage(&Arc::new(entry_args[1].clone()));
            }
        }
        if !matches!(&unwrapped_entry.kind, SemanticExpressionKind::Binary { operator, .. }
            if operator.as_ref() == "+")
        {
            return false;
        }
        let SemanticExpressionKind::Binary { left, right, .. } = &unwrapped_entry.kind else {
            return false;
        };
        let is_slot_of_generic = |offset: &Arc<SemanticExpression>| -> bool {
            let unwrapped = Self::unwrap(offset, assignments);
            if let SemanticExpressionKind::Binary {
                operator,
                left: slot,
                ..
            } = &unwrapped.kind
                && operator.as_ref() == "<<"
            {
                return is_field_of_usage(slot);
            }
            false
        };
        is_slot_of_generic(left) || is_slot_of_generic(right)
    }

    pub fn with_method_type_argument(
        call: Arc<SemanticExpression>,
        argument: &TypeKey,
        known_return: Option<TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        Self::with_method_type_arguments(call, std::slice::from_ref(argument), known_return)
    }

    /// C# `WithMethodTypeArguments`: attach the method's type arguments, closing
    /// an open return type where the query/container conventions prove it.
    pub fn with_method_type_arguments(
        call: Arc<SemanticExpression>,
        arguments: &[TypeKey],
        known_return: Option<TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &call.kind
        else {
            return call;
        };
        if arguments.is_empty()
            || (method.generic_arity > 0 && arguments.len() as i32 != method.generic_arity)
            || arguments
                .iter()
                .any(|arg| SharedGenericUseFolding::concrete_witness(Some(arg)).is_none())
        {
            return call;
        }
        let stem = SharedGenericUseFolding::strip_shared_suffix(&method.name);
        let display = match &call.kind {
            SemanticExpressionKind::Call { display_name, .. } => {
                SharedGenericUseFolding::strip_shared_suffix(display_name)
            }
            _ => unreachable!(),
        };
        let mut instantiated = method.clone();
        instantiated.name = Arc::from(stem.as_str());
        instantiated.generic_arguments = Arc::from(arguments.to_vec());

        if let Some(known_return) = known_return {
            // 还没定型的引用定成这个具体类型；值类型经共享返回缓冲交回的也直接定型。
            let adopt_known = SharedGenericUseFolding::is_open_type(&call.ty)
                && (matches!(known_return, TypeConstraint::ManagedReference { .. })
                    || matches!(
                        &call.kind,
                        SemanticExpressionKind::Call {
                            structure_return: Some(_),
                            ..
                        }
                    ));
            return Self::with_call_method(
                &call,
                instantiated,
                Arc::from(display.as_str()),
                if adopt_known {
                    known_return
                } else {
                    call.ty.clone()
                },
            );
        }

        if arguments.len() != 1 {
            return Self::with_call_method(
                &call,
                instantiated,
                Arc::from(display.as_str()),
                call.ty.clone(),
            );
        }

        let argument = &arguments[0];
        let reference = TypeConstraint::ManagedReference {
            ty: Some(argument.clone()),
            evidence: call.evidence.clone(),
        };
        let mut ty = call.ty.clone();
        if (SharedGenericUseFolding::is_array_returning_query(Some(&display))
            || SharedGenericUseFolding::is_array_returning_query(Some(&stem)))
            && let Some(array) = ManagedArrayType::try_create(&reference)
        {
            ty = TypeConstraint::ManagedReference {
                ty: Some(array),
                evidence: call.evidence.clone(),
            };
        } else if SharedGenericUseFolding::is_sequence_returning_query(Some(&display))
            || SharedGenericUseFolding::is_sequence_returning_query(Some(&stem))
        {
            ty = TypeConstraint::ManagedReference {
                ty: Some(SharedGenericUseFolding::enumerable_of(argument.clone())),
                evidence: call.evidence.clone(),
            };
        } else if let Some(closed) =
            SharedGenericUseFolding::try_close_container(&call.ty, argument, &call.evidence)
        {
            ty = closed;
        } else if SharedGenericUseFolding::is_open_type(&call.ty) {
            ty = reference;
        }
        Self::with_call_method(&call, instantiated, Arc::from(display.as_str()), ty)
    }

    fn with_call_method(
        call: &Arc<SemanticExpression>,
        method: MethodKey,
        display_name: Arc<str>,
        ty: TypeConstraint,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
            ..
        } = &call.kind
        else {
            return call.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(method),
                display_name,
                receiver: receiver.clone(),
                arguments: arguments.clone(),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty,
            evidence: call.evidence.clone(),
        })
    }

    /// C# `StackCells`（362–377）：栈写里写进哪几格、基址局部与位移。
    fn stack_cells(
        statement: &SemanticStatement,
    ) -> Option<(Vec<SemanticExpression>, Arc<SemanticExpression>, i64)> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        let (values, based, tail): (
            Vec<SemanticExpression>,
            Arc<SemanticExpression>,
            &[SemanticExpression],
        ) = if name.as_ref() == "store.unknown"
            && arguments.len() >= 2
            && matches!(arguments[1].kind, SemanticExpressionKind::Local { .. })
        {
            (
                vec![arguments[0].clone()],
                Arc::new(arguments[1].clone()),
                &arguments[2..],
            )
        } else if name.as_ref() == "store.compound"
            && matches!(*access_width, 8 | 16)
            && arguments.len() >= 3
            && matches!(arguments[2].kind, SemanticExpressionKind::Local { .. })
        {
            (
                vec![arguments[0].clone(), arguments[1].clone()],
                Arc::new(arguments[2].clone()),
                &arguments[3..],
            )
        } else {
            return None;
        };
        if tail.len() > 1 {
            return None;
        }
        let offset = if tail.len() == 1 {
            SemanticConstants::try_int64(&tail[0])?
        } else {
            0
        };
        Some((values, based, offset))
    }

    /// C# `IsMethodInfoPointer`（380–382）：这一格装的就是一个方法的
    /// MethodInfo*（usage 本身，不是从它读出来的东西）。
    fn is_method_info_pointer(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> bool {
        let unwrapped = Self::unwrap(expression, assignments);
        matches!(&unwrapped.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if arguments.is_empty() && name.starts_with(METADATA_METHOD_PREFIX))
    }

    /// C# `WithoutCallingMethodHints`（391–439）：去掉 `Type.GetType` 的
    /// codegen 改写里那格调用方自己的 usage 提示（连同 ABI 多猜的尾巴）。
    /// NOTE(port): C# 还要求 `Operation: null`（未分类的 call.unknown）；
    /// Rust IR 的 `RuntimeIntrinsic` 无 `Operation` 字段，按名判据降级。
    pub fn without_calling_method_hints(
        method: SemanticMethod,
        assignments: &Definitions,
    ) -> SemanticMethod {
        // usage 名带着元数、token 后缀：按声明类型全名 + 方法名比。
        let declaring = &method.method.declaring_type;
        let self_type = if declaring.namespace.is_empty() {
            declaring.name.to_string()
        } else {
            format!("{}.{}", declaring.namespace, declaring.name)
        };
        let method_name = method.method.name.to_string();
        let is_self = |usage: &str| -> bool {
            try_parse_usage_name(usage).is_some_and(|(_, full_name, parsed_method)| {
                parsed_method == method_name && full_name == self_type
            })
        };
        let usage_of = |expression: &SemanticExpression| -> Option<String> {
            let mut current = Arc::new(expression.clone());
            for _ in 0..8 {
                if let SemanticExpressionKind::Local { id, .. } = &current.kind
                    && let Some(definition) = assignments.get(id)
                {
                    current = definition.clone();
                    continue;
                }
                break;
            }
            match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with(METADATA_METHOD_PREFIX) =>
                {
                    Some(name.to_string())
                }
                _ => None,
            }
        };
        let changed = std::cell::Cell::new(false);
        let mapped = SemanticExpressionMap::map_method(&method, &|expression| {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
            else {
                return expression.clone();
            };
            if name.as_ref() != "call.unknown"
                || expression.runtime_operation().is_some()
            {
                return expression.clone();
            }
            for index in 1..arguments.len() {
                let Some(hint) = usage_of(&arguments[index]) else {
                    continue;
                };
                if !is_self(&hint) {
                    continue;
                }
                let Some(target) = usage_of(&arguments[index - 1]) else {
                    continue;
                };
                if is_self(&target) {
                    continue;
                }
                changed.set(true);
                // il2cpp_codegen_get_type 经 Runtime::Invoke(getTypeMethod, NULL, args)
                // 仅调用静态重载；留下事实标记使后续绑定排除 0 参实例重载。
                let marked_evidence = expression.evidence.add(EvidenceRef::new(
                    EvidenceSourceKind::Derived,
                    EvidenceConfidence::Fact,
                    "methodinfo.static_only",
                    target.as_str(),
                ));
                let mut rebuilt = (*expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: slot, ..
                } = &mut rebuilt.kind
                {
                    *slot = Arc::from(arguments[..index].to_vec());
                }
                rebuilt.evidence = marked_evidence;
                return Arc::new(rebuilt);
            }
            expression.clone()
        });
        if changed.get() { mapped } else { method }
    }

    /// C# `DropSpentGenericVirtualLookups`（474–498）。
    pub fn drop_spent_generic_virtual_lookups(
        method: SemanticMethod,
        assignments: &Definitions,
    ) -> (SemanticMethod, i32) {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut dropped = 0i32;
        for block in &method.blocks {
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| {
                    !(matches!(&statement.kind, SemanticStatementKind::Expression { value }
                        if matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                            && Self::is_generic_virtual_lookup_in(value, assignments)))
                })
                .cloned()
                .collect();
            if kept.len() == block.statements.len() {
                continue;
            }
            dropped += (block.statements.len() - kept.len()) as i32;
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    kept,
                    block.exception_successors.clone(),
                ),
            );
        }
        if dropped == 0 {
            (method, 0)
        } else {
            (
                SemanticReachability::keep_reachable(&method, &rewritten),
                dropped,
            )
        }
    }

    /// C# `StripCompilerHiddenMethodInfoArguments`（637–673）。
    /// NOTE(port): C# 以引用相等 (`ReferenceEquals`) 数折叠；Rust 侧助手
    /// 返回克隆表达式，按值比较等价地数（未变的克隆值相等不计数）。
    pub fn strip_compiler_hidden_method_info_arguments(
        method: SemanticMethod,
        assignments: &Definitions,
        resolver: Option<&dyn INamedMethodResolver>,
    ) -> MethodInfoCallFoldingResult {
        let folded = std::cell::Cell::new(0i32);
        let stripped = SemanticExpressionMap::map_method(&method, &|expression| {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && Self::carries_hidden_method_info_slot(name)
                && !arguments.is_empty()
            {
                let kept = Self::without_compiler_hidden_method_info_list_in(
                    arguments.clone(),
                    Some(assignments),
                    None,
                );
                if kept.len() != arguments.len() {
                    folded.set(folded.get() + 1);
                    let mut rebuilt = (*expression).clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: slot, ..
                    } = &mut rebuilt.kind
                    {
                        *slot = kept;
                    }
                    return Arc::new(rebuilt);
                }
            }
            if !matches!(expression.kind, SemanticExpressionKind::Call { .. }) {
                return expression.clone();
            }
            let without_hidden = Self::without_hidden_in_call(&expression, Some(assignments));
            let next = Self::trim_to_declared_arguments(&without_hidden, resolver);
            if *next != *expression {
                folded.set(folded.get() + 1);
            }
            next
        });
        MethodInfoCallFoldingResult {
            method: stripped,
            folded: folded.get(),
        }
    }

    /// C# `CarriesHiddenMethodInfoSlot`（680–682）。
    fn carries_hidden_method_info_slot(name: &str) -> bool {
        name.starts_with("call.") || matches!(name, "memcpy" | "memmove" | "memset")
    }

    /// C# `TrimToDeclaredArguments`（688–740）：已具名调用多带残留寄存器时
    /// 按 metadata 形参个数切开，只在签名唯一时动手。
    fn trim_to_declared_arguments(
        call: &Arc<SemanticExpression>,
        resolver: Option<&dyn INamedMethodResolver>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            receiver,
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return call.clone();
        };
        if arguments.is_empty() {
            return call.clone();
        }
        if !parameter_types.is_empty() && arguments.len() > parameter_types.len() {
            return Self::replace_call_arguments(
                call,
                Arc::from(arguments[..parameter_types.len()].to_vec()),
            );
        }
        let Some(resolver) = resolver else {
            return call.clone();
        };
        let Some(key) = method else {
            return call.clone();
        };
        let usage = usage_name_of_method_key(key);
        let candidates = resolver.resolve_named_methods(&usage);
        if candidates.is_empty() {
            return call.clone();
        }
        let instance = receiver.is_some();
        let mut chosen: Option<DispatchMethodInfo> = None;
        for candidate in &candidates {
            if matches!(candidate.is_static, Some(true)) == instance
                || candidate.parameter_count as usize > arguments.len()
            {
                continue;
            }
            if let Some(chosen) = &chosen
                && chosen.parameter_count != candidate.parameter_count
            {
                return call.clone();
            }
            chosen = Some(candidate.clone());
        }
        let Some(chosen) = chosen else {
            return call.clone();
        };
        if chosen.parameter_count as usize == arguments.len() {
            return call.clone();
        }
        Self::replace_call_arguments(
            call,
            Arc::from(arguments[..chosen.parameter_count as usize].to_vec()),
        )
    }
}

/// C# `UsageNameOf`（742–749）：`metadata.method:{Assembly}:{FullName}::{Name}`。
fn usage_name_of_method_key(key: &MethodKey) -> String {
    let ty = &key.declaring_type;
    let full_name = if ty.namespace.is_empty() {
        ty.name.to_string()
    } else {
        format!("{}.{}", ty.namespace, ty.name)
    };
    format!(
        "metadata.method:{}:{}::{}",
        ty.assembly, full_name, key.name
    )
}

/// C# `FactDbVirtualDispatchResolver.TryParseUsageName`（1047–1107）：
/// 解析 `metadata.method:{assembly}:{fullName}::{methodName}`，元数与
/// token 后缀（`` ` ``、`[...]`）从方法名上剥掉。
fn try_parse_usage_name(name: &str) -> Option<(String, String, String)> {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::try_parse_usage_name(name)
}

/// `metadata.method:` usage 的方法简单名（`FactDbVirtualDispatchResolver.TryParseUsageName`
/// 的本地镜像子集，只取 methodName；与 `semantic_call_names` 同源）。
fn usage_method_name(name: &str) -> Option<String> {
    let payload = name.strip_prefix(METADATA_METHOD_PREFIX)?;
    let separator = payload.rfind("::")?;
    if separator == 0 {
        return None;
    }
    let mut method_part = &payload[separator + 2..];
    if let Some(tick) = method_part.find('`') {
        method_part = &method_part[..tick];
    }
    if let Some(token) = method_part.find('[') {
        method_part = &method_part[..token];
    }
    if method_part.trim().is_empty() {
        None
    } else {
        Some(method_part.to_string())
    }
}

/// C# `IsManagedObject`（5805–5808）：定了托管类型的值（`System.Reflection.MethodInfo` 除外）。
fn is_managed_object(expression: &SemanticExpression) -> bool {
    matches!(expression.ty, TypeConstraint::ManagedValue { .. })
        || matches!(&expression.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if !(key.namespace.as_ref() == "System.Reflection" && key.name.as_ref() == "MethodInfo"))
}

impl<'run> MethodInfoRun<'run> {
    /// C# `ApplyCore`（70–180）。
    /// NOTE(port): C# 的引用相等未变判定（`ReferenceEquals(next, statements[index])`）
    /// 在 Rust 侧按结构相等近似（`Rewrite` 未变的克隆值相等不算变化）——与
    /// `strip_compiler_hidden_method_info_arguments` 既有惯例一致。
    fn apply_core(
        &mut self,
        method: SemanticMethod,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> MethodInfoCallFoldingResult {
        let dispatch_resolver = self.dispatch_resolver.clone();
        let assignments =
            self.assignments_for_method_info(&method, dispatch_resolver.as_deref(), lookup);
        let method = MethodInfoCallFolding::without_calling_method_hints(method, &assignments);
        let method_info_locals = self.collect_method_info_locals(&method, &assignments, lookup);
        let arg_stores = Self::collect_arg_array_stores(&method, lookup);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded: i32 = 0;
        let mut next_local: i32 = -1;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            let mut passed_on_stack: HashSet<usize> = HashSet::new();
            let mut expanded: IndexMap<usize, Vec<SemanticStatement>> = IndexMap::new();
            for index in 0..statements.len() {
                // 实参多到走栈、末尾的 MethodInfo* 也在栈上的调用：先接上栈上那几格再认。
                if let Some((extended, stores)) =
                    Self::with_stack_passed_tail(block, index, &assignments)
                {
                    let mut attempted = folded;
                    let bound = self.rewrite_statement(
                        extended,
                        &assignments,
                        resolver,
                        abi,
                        lookup,
                        &method_info_locals,
                        &arg_stores,
                        &mut attempted,
                    );
                    let named_len = match &bound.kind {
                        SemanticStatementKind::Expression { value }
                        | SemanticStatementKind::Assign { value, .. } => match &value.kind {
                            SemanticExpressionKind::Call {
                                receiver,
                                arguments,
                                ..
                            } => Some((receiver.is_some(), arguments.len())),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((has_receiver, count)) = named_len
                        && (has_receiver as usize) + count
                            >= INTEGER_ARGUMENT_REGISTERS + stores.len() - 1
                    {
                        folded = attempted;
                        if let Some(bound_stores) =
                            self.invoker_result_stores(&bound, &method, &mut next_local)
                        {
                            expanded.insert(index, bound_stores);
                        }
                        statements[index] = bound;
                        passed_on_stack.extend(stores.iter().copied());
                        changed = true;
                        continue;
                    }
                }

                let original = statements[index].clone();
                let next = self.rewrite_statement(
                    original.clone(),
                    &assignments,
                    resolver,
                    abi,
                    lookup,
                    &method_info_locals,
                    &arg_stores,
                    &mut folded,
                );
                if next == original {
                    continue;
                }
                if let Some(result_stores) =
                    self.invoker_result_stores(&next, &method, &mut next_local)
                {
                    expanded.insert(index, result_stores);
                }
                statements[index] = next;
                changed = true;
            }

            if changed {
                let kept: Vec<SemanticStatement> = statements
                    .iter()
                    .enumerate()
                    .flat_map(|(index, statement)| {
                        if passed_on_stack.contains(&index) {
                            Vec::new()
                        } else if let Some(pieces) = expanded.get(&index) {
                            pieces.clone()
                        } else {
                            vec![statement.clone()]
                        }
                    })
                    .collect();
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        kept,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        let mut current = if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        if next_local >= 0 {
            current = FrameOperandCanonicalization::apply(current).method;
        }

        current = self.without_consumed_arg_arrays(current, &assignments, arg_stores.pointer_size);
        if let Some(spent_preps) = &arg_stores.consumed_constrained_preps {
            let spent_preps = spent_preps.borrow().clone();
            if !spent_preps.is_empty() {
                current = Self::drop_spent_constrained_preps(current, &spent_preps);
            }
        }

        self.invoker_result_widths.clear();
        let stripped = MethodInfoCallFolding::strip_compiler_hidden_method_info_arguments(
            current,
            &assignments,
            resolver,
        );
        let spent = MethodInfoCallFolding::drop_spent_generic_virtual_lookups(
            stripped.method,
            &assignments,
        );
        MethodInfoCallFoldingResult {
            method: spent.0,
            folded: folded + stripped.folded + spent.1,
        }
    }

    /// C# `InvokerResultStores`（192–218）：定宽标量结果写成 `t = M(…); store(t, ret)`。
    /// NOTE(port): C# 按引用相等在 `t_invokerResultWidths` 里查这颗 Call；
    /// Rust 侧刚建的 Call 只在本地持有，按结构值相等查找（克隆值相等、宽度一致时等价）。
    fn invoker_result_stores(
        &self,
        statement: &SemanticStatement,
        method: &SemanticMethod,
        next_local: &mut i32,
    ) -> Option<Vec<SemanticStatement>> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Call {
            structure_return: Some(buffer),
            ..
        } = &value.kind
        else {
            return None;
        };
        let width = self
            .invoker_result_widths
            .iter()
            .find(|(call, _)| **call == **value)
            .map(|(_, width)| *width)?;
        if *next_local < 0 {
            let mut max_id = 0i32;
            for block in &method.blocks {
                for stmt in block.statements.iter() {
                    for node in SemanticExpressionWalk::all_statement(stmt) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            max_id = max_id.max(*id);
                        }
                    }
                }
            }
            *next_local = max_id + 1;
        }
        let evidence = statement.evidence.clone();
        let result_id = *next_local;
        *next_local += 1;
        let result = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Local {
                id: result_id,
                preferred_name: None,
                ssa_identity: 0,
            },
            value.ty.clone(),
            evidence.clone(),
        ));
        let mut call_without_buffer = (**value).clone();
        if let SemanticExpressionKind::Call {
            structure_return: slot,
            ..
        } = &mut call_without_buffer.kind
        {
            *slot = None;
        }
        Some(vec![
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: result.clone(),
                    value: Arc::new(call_without_buffer),
                },
                evidence: evidence.clone(),
            },
            SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: Arc::from("store.unknown"),
                    arguments: Arc::from(vec![(*result).clone(), (**buffer).clone()]),
                    access_width: width,
                    value_count: 1,
                    zero_from: 0,
                },
                evidence,
            },
        ])
    }

    /// C# `InvokerResultWidth`（221–239）：只认大小不随类型实参变的标量。
    /// NOTE(port): `fields`（C# 的 `IInstanceFieldLookup`，枚举 `value__` 路径）
    /// 由调用点从 `MethodInfoRun.fields` 传（`apply_with_instance_fields` 入口）；
    /// `apply` 旧签名下恒 `None`，枚举宽度臂只在新入口下生效。
    fn invoker_result_width(ty: &TypeConstraint, fields: Option<&dyn IInstanceFieldLookup>) -> i32 {
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty
            && let Some(fields) = fields
            && fields
                .find_instance_field_by_name(key, "value__", None)
                .is_some()
            && let Some(size) = fields.unboxed_instance_size(key, None)
            && matches!(size, 1 | 2 | 4 | 8)
        {
            return size;
        }
        if IndirectResultAbi::may_return_indirectly(Some(ty)) {
            return 0;
        }
        match ty {
            TypeConstraint::Integer { width: 1, .. } => 1,
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => width / 8,
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => width / 8,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            TypeConstraint::ManagedValue { ty: key, .. } => match key.name.as_ref() {
                "Boolean" | "Byte" | "SByte" => 1,
                "Char" | "Int16" | "UInt16" => 2,
                "Int32" | "UInt32" | "Single" => 4,
                "Int64" | "UInt64" | "Double" | "IntPtr" | "UIntPtr" => 8,
                _ => 0,
            },
            _ => 0,
        }
    }

    /// C# `WithStackPassedTail`（250–357）。
    /// NOTE(port): C# 的 `Operation: null`（未分类的 call.unknown/call.indirect）
    /// 在 Rust IR 无 `Operation` 字段，按名字判据降级（既有惯例）。
    fn with_stack_passed_tail(
        block: &SemanticBlock,
        index: usize,
        assignments: &Definitions,
    ) -> Option<(SemanticStatement, Vec<usize>)> {
        let statement = &block.statements[index];
        let call: Arc<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Expression { value } => value.clone(),
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                value.clone()
            }
            _ => return None,
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &call.kind
        else {
            return None;
        };
        let extra = if name.as_ref() == "call.indirect" {
            1
        } else {
            0
        };
        if !matches!(name.as_ref(), "call.unknown" | "call.indirect")
            || arguments.len() < INTEGER_ARGUMENT_REGISTERS + extra
            || arguments[..INTEGER_ARGUMENT_REGISTERS]
                .iter()
                .any(|argument| {
                    MethodInfoCallFolding::is_method_info_pointer(
                        &Arc::new(argument.clone()),
                        assignments,
                    )
                })
        {
            return None;
        }

        // 调用时的 sp 是那几次写用的栈指针局部：往回走到这次赋值为止（写回式压栈那句跳过）。
        let mut cells: IndexMap<i64, (SemanticExpression, usize, i64)> = IndexMap::new();
        let mut below: IndexMap<i64, (SemanticExpression, usize, i64)> = IndexMap::new();
        let mut root: Option<i32> = None;
        for at in (0..index).rev() {
            let earlier = &block.statements[at];
            if let SemanticStatementKind::Assign { target, value } = &earlier.kind
                && let SemanticExpressionKind::Local {
                    id: _,
                    preferred_name: Some(pn),
                    ..
                } = &target.kind
                && pn.as_ref() == "sp"
            {
                if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name: n, .. }
                    if n.as_ref() == STORE_WRITEBACK)
                {
                    continue;
                }
                break;
            }

            if let Some((written, based, offset)) = MethodInfoCallFolding::stack_cells(earlier) {
                let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &earlier.kind
                else {
                    return None;
                };
                let access_width = *access_width as i64;
                let (based_id, based_name) = match &based.kind {
                    SemanticExpressionKind::Local {
                        id, preferred_name, ..
                    } => (Some(*id), preferred_name.clone()),
                    _ => (None, None),
                };
                let mut area: Option<&mut IndexMap<i64, (SemanticExpression, usize, i64)>> = None;
                if based_name.as_deref() == Some("sp") {
                    if offset >= 0 && (root.is_none() || root == based_id) {
                        root = based_id;
                        area = Some(&mut cells);
                    }
                } else if offset < 0
                    && matches!(
                        &MethodInfoCallFolding::unwrap(&based, assignments).kind,
                        SemanticExpressionKind::Binary { operator, .. }
                        if operator.as_ref() == "-"
                    )
                {
                    area = Some(&mut below);
                }
                let stride: i64 = if written.len() == 2 && access_width == 8 {
                    4
                } else {
                    8
                };
                if let Some(area) = area {
                    for lane in 0..written.len() {
                        let cell_offset = offset + lane as i64 * stride;
                        // TryAdd：离调用最近的那次写才是这一格里的值。
                        area.entry(cell_offset).or_insert_with(|| {
                            (
                                written[lane].clone(),
                                at,
                                if access_width == 16 && written.len() == 1 {
                                    16
                                } else {
                                    stride
                                },
                            )
                        });
                    }
                }
                continue;
            }

            // 再往前是上一次调用的传参。
            if Self::statement_has_call(earlier) {
                break;
            }
        }

        if cells.is_empty() && !below.is_empty() {
            let lowest = *below.keys().min().unwrap();
            cells = below
                .into_iter()
                .map(|(offset, cell)| (offset - lowest, cell))
                .collect();
        }

        let mut tail: Vec<SemanticExpression> = Vec::new();
        let mut stores: Vec<usize> = Vec::new();
        let mut offset: i64 = 0;
        while let Some((value, at, width)) = cells.get(&offset).cloned() {
            tail.push(value.clone());
            if !stores.contains(&at) {
                stores.push(at);
            }
            if MethodInfoCallFolding::is_method_info_pointer(&Arc::new(value.clone()), assignments)
            {
                // extended = call with { Arguments = Arguments.InsertRange(8, tail) }
                let mut new_arguments: Vec<SemanticExpression> =
                    arguments[..INTEGER_ARGUMENT_REGISTERS].to_vec();
                new_arguments.extend(tail.iter().cloned());
                new_arguments.extend(arguments[INTEGER_ARGUMENT_REGISTERS..].iter().cloned());
                let mut extended_call = (*call).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: slot, ..
                } = &mut extended_call.kind
                {
                    *slot = Arc::from(new_arguments);
                }
                let extended = SemanticStatement {
                    kind: match &statement.kind {
                        SemanticStatementKind::Assign { target, .. } => {
                            SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: Arc::new(extended_call),
                            }
                        }
                        _ => SemanticStatementKind::Expression {
                            value: Arc::new(extended_call),
                        },
                    },
                    evidence: statement.evidence.clone(),
                };
                return Some((extended, stores));
            }
            offset += std::cmp::max(width, 8);
        }
        None
    }

    /// C# `Rewrite(SemanticStatement, …)`（751–783）。
    fn rewrite_statement(
        &mut self,
        statement: SemanticStatement,
        assignments: &Definitions,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
        method_info_locals: &HashSet<i32>,
        arg_stores: &ArgArrayStores,
        folded: &mut i32,
    ) -> SemanticStatement {
        let evidence = statement.evidence.clone();
        let kind = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let new_value = if let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && method_info_locals.contains(id)
                    && Self::is_generic_invoke_prelude_call(value)
                {
                    self.rewrite_children(
                        value.clone(),
                        assignments,
                        resolver,
                        abi,
                        lookup,
                        method_info_locals,
                        arg_stores,
                        folded,
                    )
                } else {
                    self.rewrite_expression(
                        value.clone(),
                        assignments,
                        resolver,
                        abi,
                        lookup,
                        method_info_locals,
                        arg_stores,
                        folded,
                    )
                };
                SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: new_value,
                }
            }
            SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
                value: self.rewrite_expression(
                    value.clone(),
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                ),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatementKind::Return {
                value: Some(self.rewrite_expression(
                    value.clone(),
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                )),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatementKind::Throw {
                value: self.rewrite_expression(
                    value.clone(),
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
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
                condition: self.rewrite_expression(
                    condition.clone(),
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                ),
                true_block: *true_block,
                false_block: *false_block,
            },
            other => other.clone(),
        };
        SemanticStatement { kind, evidence }
    }

    /// C# `Rewrite(SemanticExpression, …)`（785–902）。
    fn rewrite_expression(
        &mut self,
        expression: Arc<SemanticExpression>,
        assignments: &Definitions,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
        method_info_locals: &HashSet<i32>,
        arg_stores: &ArgArrayStores,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        if matches!(
            expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) && !MethodInfoCallFolding::is_generic_virtual_lookup_in(&expression, assignments)
            && let Some(planned) =
                self.try_plan(&expression, assignments, resolver, abi, lookup, arg_stores)
        {
            *folded += 1;
            if !planned.consumed_arg_slots.is_empty() {
                self.consumed_arg_slots
                    .extend(planned.consumed_arg_slots.iter().copied());
            }
            let arguments = Self::unwrap_stored_frame_args(
                planned.arguments.clone(),
                assignments,
                arg_stores,
                &expression,
                &planned.parameter_types,
                abi,
            );
            let intrinsic_structure_return = match &expression.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    structure_return, ..
                } => structure_return.clone(),
                _ => None,
            };
            let returned = Self::call_type(&planned, &expression, self.fields);
            let receiver = planned.receiver.clone().map(|receiver| {
                self.rewrite_expression(
                    receiver,
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                )
            });
            let arguments = self.rewrite_list(
                arguments,
                assignments,
                resolver,
                abi,
                lookup,
                method_info_locals,
                arg_stores,
                folded,
            );
            let structure = if Self::is_void(&returned) {
                None
            } else {
                planned.structure_return.clone().or_else(|| {
                    IndirectResultAbi::admit(Some(&returned), intrinsic_structure_return, abi)
                })
            };
            let structure = structure.map(|buffer| {
                self.rewrite_expression(
                    buffer,
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                )
            });
            let named = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: Some(planned.method.clone()),
                    display_name: planned.name.clone(),
                    receiver,
                    arguments,
                    dispatch: planned.dispatch,
                    parameter_types: planned.parameter_types.clone(),
                    structure_return: structure.clone(),
                    inlined_accessor: InlinedAccessorKind::None,
                    inlined_field: None,
                    hidden_method_info: None,
                    runtime_method_stack_offset: None,
                    generic_arguments_proven: false,
                    instance_value_return: None,
                    usage_instance: planned.usage_instance.clone(),
                    receiver_read: planned.receiver_read,
                    limited_argument: None,
                    is_fully_shared_callee: planned.is_fully_shared_callee,
                    shared_generic_pointer_param_mask: planned.shared_generic_pointer_param_mask,
                },
                ty: returned.clone(),
                evidence: expression.evidence.clone(),
            });
            if planned.invoker_result
                && structure.is_some()
                && Self::invoker_result_width(&returned, self.fields) > 0
            {
                let width = Self::invoker_result_width(&returned, self.fields);
                // NOTE(port): C# `t_invokerResultWidths.TryAdd(named, width)` 按引用
                // 相等；这里按结构值近似（见文件头的 MethodInfoRun 说明）。
                if !self
                    .invoker_result_widths
                    .iter()
                    .any(|(call, _)| **call == *named)
                {
                    self.invoker_result_widths.push((named.clone(), width));
                }
            }
            return named;
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                ..
            } => {
                let new_receiver = receiver.clone().map(|nested| {
                    self.rewrite_expression(
                        nested,
                        assignments,
                        resolver,
                        abi,
                        lookup,
                        method_info_locals,
                        arg_stores,
                        folded,
                    )
                });
                let unwrapped = Self::unwrap_stored_frame_args(
                    arguments.clone(),
                    assignments,
                    arg_stores,
                    &expression,
                    parameter_types,
                    abi,
                );
                let new_arguments = self.rewrite_list(
                    unwrapped,
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                );
                let mut next = (*expression).clone();
                if let SemanticExpressionKind::Call {
                    receiver: slot,
                    arguments: arg_slot,
                    ..
                } = &mut next.kind
                {
                    *slot = new_receiver;
                    *arg_slot = new_arguments;
                }
                Arc::new(next)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let new_arguments = self.rewrite_list(
                    arguments.clone(),
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                );
                let mut next = (*expression).clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: slot, ..
                } = &mut next.kind
                {
                    *slot = new_arguments;
                }
                Arc::new(next)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let new_arguments = self.rewrite_list(
                    arguments.clone(),
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                );
                let mut next = (*expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: slot, ..
                } = &mut next.kind
                {
                    *slot = new_arguments;
                }
                Arc::new(next)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let new_left = self.rewrite_expression(
                    left.clone(),
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                );
                let new_right = self.rewrite_expression(
                    right.clone(),
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                );
                let mut next = (*expression).clone();
                if let SemanticExpressionKind::Binary {
                    left: lslot,
                    right: rslot,
                    ..
                } = &mut next.kind
                {
                    *lslot = new_left;
                    *rslot = new_right;
                }
                Arc::new(next)
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut next = (*expression).clone();
                if let (SemanticExpressionKind::Field { receiver: slot, .. }, Some(nested)) =
                    (&mut next.kind, receiver.clone())
                {
                    *slot = Some(self.rewrite_expression(
                        nested,
                        assignments,
                        resolver,
                        abi,
                        lookup,
                        method_info_locals,
                        arg_stores,
                        folded,
                    ));
                }
                Arc::new(next)
            }
            SemanticExpressionKind::Await { expression: inner } => {
                let new_inner = self.rewrite_expression(
                    inner.clone(),
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                );
                let mut next = (*expression).clone();
                if let SemanticExpressionKind::Await { expression: slot } = &mut next.kind {
                    *slot = new_inner;
                }
                Arc::new(next)
            }
            _ => expression.clone(),
        }
    }

    /// C# `RewriteChildren`（904–920）。
    fn rewrite_children(
        &mut self,
        expression: Arc<SemanticExpression>,
        assignments: &Definitions,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
        method_info_locals: &HashSet<i32>,
        arg_stores: &ArgArrayStores,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind {
            let new_arguments = self.rewrite_list(
                arguments.clone(),
                assignments,
                resolver,
                abi,
                lookup,
                method_info_locals,
                arg_stores,
                folded,
            );
            let mut next = (*expression).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: slot, ..
            } = &mut next.kind
            {
                *slot = new_arguments;
            }
            return Arc::new(next);
        }
        self.rewrite_expression(
            expression,
            assignments,
            resolver,
            abi,
            lookup,
            method_info_locals,
            arg_stores,
            folded,
        )
    }

    /// C# `Rewrite(ImmutableArray<SemanticExpression>, …)`（922–952）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_list(
        &mut self,
        expressions: Arc<[SemanticExpression]>,
        assignments: &Definitions,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
        method_info_locals: &HashSet<i32>,
        arg_stores: &ArgArrayStores,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions;
        }
        let rewritten: Vec<SemanticExpression> = expressions
            .iter()
            .map(|argument| {
                (*self.rewrite_expression(
                    Arc::new(argument.clone()),
                    assignments,
                    resolver,
                    abi,
                    lookup,
                    method_info_locals,
                    arg_stores,
                    folded,
                ))
                .clone()
            })
            .collect();
        Arc::from(rewritten)
    }

    /// C# `TryPlan`（970–1075）。
    /// NOTE(port): Box/Unbox 等助手守卫（982–986）与泛型 helper 守卫
    /// （1008–1011）按名字降级——Rust IR 的 `RuntimeIntrinsic` 无 `Operation`
    /// 字段，只能比 `il2cpp.` 前缀后的规范名。`TryBind` 的
    /// `IL2CPP_TRACE_INVOKER` 调试输出（1649–1652、1730–1733）与
    /// `TryPlanInvoker` 的环境变量诊断未移植（纯诊断）。
    #[allow(clippy::too_many_arguments)]
    fn try_plan(
        &mut self,
        call: &Arc<SemanticExpression>,
        assignments: &Definitions,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
        arg_stores: &ArgArrayStores,
    ) -> Option<PlannedCall> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &call.kind
        else {
            return None;
        };
        let evidence = &call.evidence;
        // 已经认出是运行时帮手的调用就是那个帮手（C# 982–986，Operation 按名降级）。
        let canonical = name.strip_prefix("il2cpp.").unwrap_or(name.as_ref());
        if matches!(
            canonical,
            "box" | "unbox" | "isinst" | "castclass" | "object_new" | "array_new" | "write_barrier"
        ) {
            return None;
        }

        if name.starts_with(METADATA_METHOD_PREFIX) {
            // usage 自己当调用：MoveNext(enumerator)（C# 988–1005）。
            if Self::is_usage_slot_load(arguments)
                || Self::is_rgctx_slot_load(arguments, assignments)
                || arguments.is_empty()
                || self.is_method_info_only_arguments(arguments, assignments)
            {
                return None;
            }
            return self
                .try_bind(
                    name,
                    arguments,
                    assignments,
                    resolver,
                    abi,
                    evidence,
                    None,
                    false,
                    false,
                    false,
                    None,
                    None,
                    -1,
                )
                .or_else(|| self.try_fallback_named_call(name, arguments, assignments));
        }

        // get_generic_virtual_method_internal 两实参是 MethodInfo，不是用户调用。
        if MethodInfoCallFolding::is_generic_invoke_helper(name) && arguments.len() < 4 {
            return None;
        }

        // Unity 6000.5–6000.6 受限调用两步协议（C# 1013–1017）。
        if let Some(planned) = self.try_plan_constrained_call_data(
            call,
            assignments,
            resolver,
            abi,
            lookup,
            arg_stores,
        ) {
            return Some(planned);
        }

        if let Some(planned) =
            self.try_plan_invoker(call, assignments, resolver, abi, lookup, arg_stores)
        {
            return Some(planned);
        }

        // 已经认出 blr 目标是 invoker_method：不要再按直接 ABI 把 void** args 当成用户实参。
        if MethodInfoCallFolding::try_strip_invoker_target(call, assignments, lookup).is_some() {
            return None;
        }

        if !matches!(name.as_ref(), "call.unknown" | "call.indirect") {
            return None;
        }

        // 从最右侧的 MethodInfo* 实参向左逐个尝试：右侧绑不上时继续向左（旧 MethodInfo* 残留）。
        let dispatch_resolver = self.dispatch_resolver.clone();
        for candidate_index in (0..arguments.len()).rev() {
            let Some((usage_name, method_type_argument, dispatch, exact_method)) = self
                .try_find_method_info_at(
                    arguments,
                    candidate_index,
                    assignments,
                    dispatch_resolver.as_deref(),
                    lookup,
                )
            else {
                continue;
            };
            if let Some(planned) = self.try_plan_at_method_index(
                call,
                candidate_index,
                &usage_name,
                method_type_argument.as_ref(),
                dispatch,
                exact_method.as_ref(),
                assignments,
                resolver,
                abi,
                lookup,
            ) {
                return Some(planned);
            }
        }
        None
    }

    /// C# `TryPlanAtMethodIndex`（1077–1171）：调用方（`TryPlan` 直接 ABI 臂）
    /// 经 `TryFindMethodInfoAt`（3077）→ `TryMetadataMethod` 全量链拿到
    /// usage 名、类型实参、派发与确切方法后进入这里。
    #[allow(clippy::too_many_arguments)]
    fn try_plan_at_method_index(
        &self,
        call: &Arc<SemanticExpression>,
        method_index: usize,
        usage_name: &str,
        method_type_argument: Option<&TypeKey>,
        dispatch: CallDispatch,
        exact_method: Option<&DispatchMethodInfo>,
        assignments: &Definitions,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        _lookup: Option<&dyn IStaticFieldLookup>,
    ) -> Option<PlannedCall> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: call_name,
            arguments: call_arguments,
            argument_registers,
            ..
        } = &call.kind
        else {
            return None;
        };
        let evidence = &call.evidence;
        let pinned_storage: Option<Vec<DispatchMethodInfo>> =
            exact_method.map(|method| vec![method.clone()]);
        let hidden: Vec<SemanticExpression> = call_arguments[..method_index].to_vec();
        // new Action() 之后的那次调用是委托构造，不是订阅目标的方法调用。
        if !hidden.is_empty() && Self::is_fresh_delegate_allocation(&hidden[0], assignments) {
            return None;
        }
        if usage_name.contains("b__") {
            return None;
        }
        // 间接调用的最后一格是跳转目标，不是实参。
        let passed: Vec<SemanticExpression> =
            if call_name.as_ref() == "call.indirect" && method_index < call_arguments.len() - 1 {
                call_arguments[..call_arguments.len() - 1].to_vec()
            } else {
                call_arguments.to_vec()
            };
        let (spliced, gpr_count) = self.user_arguments(&passed, method_index, assignments);
        if self.is_generic_invoke_prelude(&spliced, assignments) {
            return None;
        }
        let constructor = usage_name.contains("::.ctor");
        let static_only = evidence
            .items()
            .iter()
            .any(|item| item.rule_id.as_ref() == "methodinfo.static_only");
        let usage_instance = Self::usage_instance_of(call_arguments, usage_name, assignments);
        let mut planned = self.try_bind(
            usage_name,
            &spliced,
            assignments,
            resolver,
            abi,
            evidence,
            method_type_argument,
            false,
            static_only,
            constructor,
            usage_instance.as_ref(),
            pinned_storage.as_deref(),
            gpr_count,
        );
        let mut dead_this_omitted = false;
        if planned.is_none()
            && (spliced.len() == hidden.len() || {
                planned = self.try_bind(
                    usage_name,
                    &hidden,
                    assignments,
                    resolver,
                    abi,
                    evidence,
                    method_type_argument,
                    false,
                    static_only,
                    constructor,
                    usage_instance.as_ref(),
                    pinned_storage.as_deref(),
                    -1,
                );
                planned.is_none()
            })
        {
            // 被调方不读 x0、实参从 x1 开始：补占位接收者并标 ReceiverRead=false。
            let missing_x0 = !static_only
                && !argument_registers.is_empty()
                && argument_registers.len() == call_arguments.len()
                && !argument_registers.is_empty()
                && !argument_registers.iter().any(|reg| reg.as_ref() == "x0")
                && argument_registers[0].as_ref() == "x1";
            if !missing_x0 {
                return None;
            }
            let mut with_dead_this: Vec<SemanticExpression> = vec![Self::default_intrinsic(
                &TypeConstraint::Unknown {
                    evidence: evidence.clone(),
                },
                evidence,
            )];
            with_dead_this.extend(spliced.iter().cloned());
            let mut bound = self.try_bind(
                usage_name,
                &with_dead_this,
                assignments,
                resolver,
                abi,
                evidence,
                method_type_argument,
                true,
                static_only,
                constructor,
                usage_instance.as_ref(),
                pinned_storage.as_deref(),
                gpr_count + 1,
            )?;
            dead_this_omitted = true;
            let owner_type = bound.method.declaring_type.clone();
            let is_val = self
                .fields
                .as_deref()
                .map(|fields| fields.is_value_type(&owner_type, Some(&self.declaring)))
                == Some(Some(true));
            let recv_type = if is_val {
                TypeConstraint::ManagedValue {
                    ty: owner_type,
                    evidence: evidence.clone(),
                }
            } else {
                TypeConstraint::ManagedReference {
                    ty: Some(owner_type),
                    evidence: evidence.clone(),
                }
            };
            bound.receiver = Some(Arc::new(Self::default_intrinsic(&recv_type, evidence)));
            bound.receiver_read = Some(false);
            planned = Some(bound);
        }
        let mut planned = planned?;
        planned.dispatch = dispatch;
        if dead_this_omitted {
            planned.receiver_read = Some(false);
        }
        if let Some(argument) = method_type_argument {
            Self::attach_hidden_instantiation(&mut planned, argument);
        }
        Some(planned)
    }

    /// `new SemanticExpression.RuntimeIntrinsic("Default", [], ty, evidence)` 的本地构造。
    fn default_intrinsic(
        ty: &TypeConstraint,
        evidence: &khymics_core::evidence::EvidenceSet,
    ) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("Default"),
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
            ty.clone(),
            evidence.clone(),
        )
    }

    /// C# `UserArguments`（1509–1541）+ `IsPlaceholderArgument`（1543–1549）。
    /// NOTE(port): `TryMetadataMethod` 判据走静态名字投影（全量链核心，resolver/lookup 为空，与 C# 默认参数一致；`exact` 副作用见 `try_metadata_method_name`）。
    fn user_arguments(
        &self,
        arguments: &[SemanticExpression],
        method_index: usize,
        assignments: &Definitions,
    ) -> (Vec<SemanticExpression>, i32) {
        let mut builder: Vec<SemanticExpression> = Vec::new();
        let mut gpr_count: i32 = 0;
        for (index, argument) in arguments.iter().enumerate() {
            let arc = Arc::new(argument.clone());
            if index == method_index
                || MethodInfoCallFolding::is_compiler_hidden_method_info_in(
                    &arc,
                    Some(assignments),
                    None,
                )
                || Self::is_metadata_usage(argument)
                || MethodInfoCallFolding::try_metadata_method_name(&arc, assignments).is_some()
            {
                continue;
            }
            if index > method_index && Self::is_placeholder_argument(argument, assignments) {
                continue;
            }
            if index < method_index {
                gpr_count += 1;
            }
            builder.push(argument.clone());
        }
        (builder, gpr_count)
    }

    fn is_placeholder_argument(expression: &SemanticExpression, assignments: &Definitions) -> bool {
        let current = MethodInfoCallFolding::unwrap(&Arc::new(expression.clone()), assignments);
        matches!(current.kind, SemanticExpressionKind::Unknown { .. })
    }

    /// C# `UsageInstanceOf`（1576–1613）。
    fn usage_instance_of(
        arguments: &[SemanticExpression],
        usage_name: &str,
        assignments: &Definitions,
    ) -> Option<MethodKey> {
        let mut found: Option<MethodKey> = None;
        for argument in arguments {
            let mut value = MethodInfoCallFolding::unwrap(&Arc::new(argument.clone()), assignments);
            let load_pointer: Option<SemanticExpression> =
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments: inner,
                    ..
                } = &value.kind
                    && name.as_ref() == "load.unknown"
                    && inner.len() == 1
                {
                    Some(inner[0].clone())
                } else {
                    None
                };
            if let Some(pointer) = load_pointer {
                value = MethodInfoCallFolding::unwrap(&Arc::new(pointer), assignments);
            }
            let looked: Option<SemanticExpression> =
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: inner, ..
                } = &value.kind
                    && inner.len() >= 2
                    && MethodInfoCallFolding::is_generic_virtual_lookup_in(&value, assignments)
                {
                    Some(inner[1].clone())
                } else {
                    None
                };
            if let Some(looked) = looked {
                value = MethodInfoCallFolding::unwrap(&Arc::new(looked), assignments);
            }
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                usage_method: Some(usage),
                ..
            } = &value.kind
            else {
                continue;
            };
            if name.as_ref() != usage_name {
                continue;
            }
            if let Some(known) = &found
                && known != usage
            {
                return None;
            }
            found = Some(usage.clone());
        }
        found
    }

    /// C# `IsGenericInvokePrelude`（5830–5834）+ `IsMethodPointerLike`（5836–5851）。
    /// NOTE(port): `TryMetadataMethod` 判据走静态名字投影（全量链核心，resolver/lookup 为空，与 C# 默认参数一致；`exact` 副作用见 `try_metadata_method_name`）。
    fn is_generic_invoke_prelude(
        &self,
        arguments: &[SemanticExpression],
        assignments: &Definitions,
    ) -> bool {
        !arguments.is_empty()
            && arguments
                .iter()
                .all(|argument| self.is_method_pointer_like(argument, assignments))
    }

    fn is_method_pointer_like(
        &self,
        expression: &SemanticExpression,
        assignments: &Definitions,
    ) -> bool {
        let current = MethodInfoCallFolding::unwrap(&Arc::new(expression.clone()), assignments);
        if MethodInfoCallFolding::try_metadata_method_name(&current, assignments).is_some() {
            return true;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return false;
        };
        MethodInfoCallFolding::is_generic_invoke_helper(name)
            || (matches!(
                name.as_ref(),
                "load.unknown" | "load.compound" | "load.compound_part"
            ) && !arguments.is_empty()
                && self.is_method_pointer_like(&arguments[0], assignments))
    }

    /// C# `IsFreshDelegateAllocation`（5853–5880）。
    fn is_fresh_delegate_allocation(
        expression: &SemanticExpression,
        assignments: &Definitions,
    ) -> bool {
        let current = MethodInfoCallFolding::unwrap(&Arc::new(expression.clone()), assignments);
        if let SemanticExpressionKind::NewObject { object_type, .. } = &current.kind {
            return DelegateTypes::is_delegate(object_type, None);
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return false;
        };
        if name.as_ref() != "call.unknown" || arguments.is_empty() {
            return false;
        }
        let klass = MethodInfoCallFolding::unwrap(&Arc::new(arguments[0].clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: type_name, ..
        } = &klass.kind
        else {
            return false;
        };
        let Some((assembly, full_name)) = try_parse_type_usage_name(type_name) else {
            return false;
        };
        let Some(allocated) = type_key_from_full_name(&assembly, &full_name) else {
            return false;
        };
        DelegateTypes::is_delegate(&allocated, None)
    }

    /// C# `TryBind`（1615–1792）。`fields` 取 `self.fields`（C# 的
    /// `lookup as IInstanceFieldLookup`，见 `MethodInfoRun.fields` 的 NOTE）。
    #[allow(clippy::too_many_arguments)]
    fn try_bind(
        &self,
        usage_name: &str,
        prefix_in: &[SemanticExpression],
        assignments: &Definitions,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        evidence: &khymics_core::evidence::EvidenceSet,
        method_type_argument: Option<&TypeKey>,
        instance_only: bool,
        static_only: bool,
        allow_constructors: bool,
        usage_instance: Option<&MethodKey>,
        pinned: Option<&[DispatchMethodInfo]>,
        gpr_count: i32,
    ) -> Option<PlannedCall> {
        let before_drop = prefix_in.len() as i32;
        let prefix = Self::without_compiler_leftover_arguments(prefix_in, assignments);
        let adjusted_gpr_count = if gpr_count >= 0 {
            (gpr_count - (before_drop - prefix.len() as i32)).max(0)
        } else {
            -1
        };
        let mut candidates: Vec<DispatchMethodInfo> = match pinned {
            Some(pinned) => pinned.to_vec(),
            None => resolver
                .map(|resolver| resolver.resolve_named_methods(usage_name))
                .unwrap_or_default(),
        };
        if pinned.is_none()
            && candidates.len() > 1
            && let Some(spec_token) = usage_instance
                .and_then(|usage| usage.token)
                .filter(|token| *token != 0)
        {
            let by_token: Vec<DispatchMethodInfo> = candidates
                .iter()
                .filter(|candidate| candidate.method.token == Some(spec_token))
                .cloned()
                .collect();
            if !by_token.is_empty() {
                candidates = by_token;
            }
        }
        if candidates.is_empty() {
            return self.try_fallback_named_call(usage_name, &prefix, assignments);
        }

        let effective_method_type_argument: Option<TypeKey> = if method_type_argument.is_some() {
            method_type_argument.cloned()
        } else {
            usage_instance
                .filter(|usage| {
                    usage.generic_arguments.len() == 1
                        && !Self::is_open_parameter(&usage.generic_arguments[0])
                        && usage.generic_arguments[0].name.as_ref()
                            != "__Il2CppFullySharedGenericType"
                })
                .map(|usage| usage.generic_arguments[0].clone())
        };

        let fields = self.fields;
        let mut exact: Option<PlannedCall> = None;
        let mut residue: Option<PlannedCall> = None;
        let mut residue_consumed: i32 = -1;
        let mut residue_ambiguous = false;
        for candidate in &candidates {
            if candidate.name.as_ref() == ".cctor"
                || (candidate.name.as_ref() == ".ctor" && !allow_constructors)
                || (instance_only && candidate.is_static == Some(true))
                || (static_only && candidate.is_static == Some(false))
            {
                continue;
            }
            let instantiated = Self::instantiate(
                candidate,
                effective_method_type_argument.as_ref(),
                fields,
                usage_instance,
            );
            let matched = self.try_match(
                &instantiated,
                &prefix,
                assignments,
                abi,
                evidence,
                adjusted_gpr_count,
                gpr_count,
                Some(candidate),
            );
            let Some((mut next, unused)) = matched else {
                continue;
            };
            if Self::receiver_mismatch(&next, assignments, fields, &self.declaring) {
                continue;
            }
            if let Some(spec) = usage_instance
                && (spec.is_constructed() || spec.declaring_type.is_constructed())
            {
                next.usage_instance = Some(spec.clone());
            }
            if unused == 0 {
                if let Some(exact) = &exact
                    && !Self::same_shape(exact, &next)
                {
                    return None;
                }
                exact = Some(next);
                continue;
            }
            let consumed = next.arguments.len() as i32;
            if residue.is_none() {
                residue = Some(next);
                residue_consumed = consumed;
                continue;
            }
            if Self::same_shape(residue.as_ref().expect("checked above"), &next) {
                continue;
            }
            if consumed > residue_consumed {
                residue = Some(next);
                residue_consumed = consumed;
                residue_ambiguous = false;
                continue;
            }
            if consumed == residue_consumed {
                residue_ambiguous = true;
            }
        }

        if let Some(exact) = exact {
            return Some(exact);
        }
        if residue.is_none() || residue_ambiguous {
            return None;
        }
        residue
    }

    /// C# `TryBind` 内的局部函数 `IsInteriorFieldPointer`（1661–1677）。
    fn is_interior_field_pointer(
        expression: Option<&Arc<SemanticExpression>>,
        assignments: &Definitions,
    ) -> bool {
        let Some(expression) = expression else {
            return false;
        };
        let current = MethodInfoCallFolding::unwrap(expression, assignments);
        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ptr.add"
                || name.as_ref() == "arm64.add"
                || name.as_ref() == "arm64.address_writeback"
                || name.as_ref() == STORE_WRITEBACK)
                && arguments.len() == 2 =>
            {
                !(SemanticConstants::try_int64(&arguments[1]) == Some(0))
            }
            SemanticExpressionKind::Binary {
                operator, right, ..
            } if matches!(operator.as_ref(), "+" | "add") => {
                !(SemanticConstants::try_int64(right) == Some(0))
            }
            _ => false,
        }
    }

    /// C# `TryBind` 内的局部函数 `ReceiverMismatch`（1682–1701）。
    fn receiver_mismatch(
        planned: &PlannedCall,
        assignments: &Definitions,
        fields: Option<&dyn IInstanceFieldLookup>,
        declaring: &TypeKey,
    ) -> bool {
        if Self::is_interior_field_pointer(planned.receiver.as_ref(), assignments) {
            return false;
        }
        let mut receiver = planned.receiver.clone();
        for _ in 0..8 {
            let is_plain_local = matches!(&receiver, Some(r)
                if matches!(r.kind, SemanticExpressionKind::Local { .. })
                    && !matches!(r.ty, TypeConstraint::ManagedReference { .. }));
            if !is_plain_local {
                break;
            }
            let Some(r) = receiver.as_ref() else {
                break;
            };
            let SemanticExpressionKind::Local { id, .. } = &r.kind else {
                break;
            };
            match assignments.get(id) {
                Some(definition) => receiver = Some(definition.clone()),
                None => break,
            }
        }
        let Some(receiver) = receiver.as_ref() else {
            return false;
        };
        let TypeConstraint::ManagedReference {
            ty: Some(receiver_type),
            ..
        } = &receiver.ty
        else {
            return false;
        };
        match fields {
            Some(fields) => {
                fields.is_assignable_to(
                    receiver_type,
                    &planned.method.declaring_type,
                    Some(declaring),
                ) == Some(false)
                    && fields.is_assignable_to(
                        &planned.method.declaring_type,
                        receiver_type,
                        Some(declaring),
                    ) != Some(true)
            }
            None => false,
        }
    }

    /// C# `Instantiate`（1179–1411）+ `IsOpenParameter`（1413–1419）+
    /// `AttachHiddenInstantiation`（1421–1425）。
    /// NOTE(port): C# 的 `fields as IMethodReturnTypeLookup` 在 Rust 侧由
    /// `IInstanceFieldLookup` 的同名默认方法代行（见该 trait 的
    /// `method_parameter_types` / `method_return_type` 系列）。
    fn instantiate(
        candidate: &DispatchMethodInfo,
        single_argument: Option<&TypeKey>,
        fields: Option<&dyn IInstanceFieldLookup>,
        usage_instance: Option<&MethodKey>,
    ) -> DispatchMethodInfo {
        let method_args: Arc<[TypeKey]> = match usage_instance {
            Some(usage)
                if !usage.generic_arguments.is_empty()
                    && usage.generic_arguments.len() as i32 == candidate.method.generic_arity =>
            {
                usage.generic_arguments.clone()
            }
            _ => match single_argument {
                Some(single) if candidate.method.generic_arity == 1 => Arc::from([single.clone()]),
                _ => Arc::from(Vec::<TypeKey>::new()),
            },
        };
        let declaring_type: TypeKey = match usage_instance {
            Some(usage)
                if usage.declaring_type.is_constructed()
                    && TypeKey::same_definition(
                        &usage.declaring_type,
                        &candidate.method.declaring_type,
                    ) =>
            {
                usage.declaring_type.clone()
            }
            _ => candidate.method.declaring_type.clone(),
        };
        if method_args.is_empty() && !declaring_type.is_constructed() {
            return candidate.clone();
        }
        if method_args.iter().any(Self::contains_open_or_fgs)
            || declaring_type
                .generic_arguments
                .iter()
                .any(Self::contains_open_or_fgs)
        {
            return candidate.clone();
        }

        let mut closed_method = candidate.method.clone();
        closed_method.declaring_type = declaring_type.clone();
        if !method_args.is_empty() {
            closed_method.generic_arguments = method_args.clone();
        }
        let metadata_params = fields
            .and_then(|fields| fields.method_parameter_types(&closed_method))
            .or_else(|| {
                fields.and_then(|fields| fields.method_parameter_types_in_scope(&closed_method))
            });
        let metadata_return = fields
            .and_then(|fields| fields.method_return_type(&closed_method))
            .or_else(|| {
                fields.and_then(|fields| fields.method_return_type_in_scope(&closed_method))
            });

        let parameters: Arc<[TypeConstraint]> = if candidate.parameter_types.is_empty() {
            candidate.parameter_types.clone()
        } else {
            let builder: Vec<TypeConstraint> = candidate
                .parameter_types
                .iter()
                .enumerate()
                .map(|(index, declared)| {
                    if let Some(closed) = &metadata_params
                        && closed.len() == candidate.parameter_types.len()
                        && SharedGenericUseFolding::may_hold_shared_argument(declared)
                        && !SharedGenericUseFolding::may_hold_shared_argument(&closed[index])
                    {
                        closed[index].clone()
                    } else {
                        Self::close_instantiated_type(
                            declared,
                            &declaring_type,
                            &method_args,
                            fields,
                        )
                    }
                })
                .collect();
            Arc::from(builder)
        };

        let return_type = candidate.return_type.as_ref().map(|returned| {
            if let Some(metadata) = &metadata_return
                && SharedGenericUseFolding::may_hold_shared_argument(returned)
                && !SharedGenericUseFolding::may_hold_shared_argument(metadata)
            {
                metadata.clone()
            } else {
                Self::close_instantiated_type(returned, &declaring_type, &method_args, fields)
            }
        });

        let mut result = candidate.clone();
        result.method = closed_method;
        result.parameter_types = parameters;
        result.return_type = return_type;
        result
    }

    fn contains_open_or_fgs(key: &TypeKey) -> bool {
        Self::is_open_parameter(key)
            || FullySharedGenericAbi::is_fully_shared_generic_type(key)
            || key.generic_arguments.iter().any(Self::contains_open_or_fgs)
    }

    fn is_open_parameter(key: &TypeKey) -> bool {
        key.assembly.is_empty()
            && key.namespace.is_empty()
            && key.generic_arguments.is_empty()
            && !key.name.is_empty()
            && !key.name.contains('.')
            && key.name.as_ref() != "__Il2CppFullySharedGenericType"
    }

    fn attach_hidden_instantiation(planned: &mut PlannedCall, argument: &TypeKey) {
        planned.method.generic_arguments = Arc::from([argument.clone()]);
    }

    /// C# `Instantiate` 内的局部函数 `SubstituteOpenName`（1225–1288）。
    fn substitute_open_name(
        open: &TypeKey,
        declaring_type: &TypeKey,
        method_args: &[TypeKey],
    ) -> Option<TypeKey> {
        if !Self::is_open_parameter(open) {
            return None;
        }
        let name: &str = &open.name;
        if declaring_type.is_constructed() {
            if let Some(rest) = name.strip_prefix("TM") {
                let idx = if rest.is_empty() {
                    Some(0)
                } else {
                    rest.parse::<usize>().ok()
                };
                return idx.and_then(|idx| method_args.get(idx).cloned());
            }
            if name == "T" {
                return declaring_type.generic_arguments.first().cloned();
            }
            if let Some(class_pos) = name
                .strip_prefix('T')
                .and_then(|rest| rest.parse::<usize>().ok())
            {
                if class_pos < declaring_type.generic_arguments.len() {
                    return Some(declaring_type.generic_arguments[class_pos].clone());
                }
                if class_pos >= 1 && class_pos - 1 < declaring_type.generic_arguments.len() {
                    return Some(declaring_type.generic_arguments[class_pos - 1].clone());
                }
            }
            return None;
        }
        if method_args.len() == 1 {
            return Some(method_args[0].clone());
        }
        if name == "T" {
            return method_args.first().cloned();
        }
        if let Some(m_pos) = name
            .strip_prefix('T')
            .and_then(|rest| rest.parse::<usize>().ok())
        {
            if m_pos < method_args.len() {
                return Some(method_args[m_pos].clone());
            }
            if m_pos >= 1 && m_pos - 1 < method_args.len() {
                return Some(method_args[m_pos - 1].clone());
            }
        }
        None
    }

    /// C# `Instantiate` 内的局部函数 `CloseKey`（1290–1325）。
    fn close_instantiated_key(
        key: &TypeKey,
        depth: i32,
        declaring_type: &TypeKey,
        method_args: &[TypeKey],
    ) -> TypeKey {
        if depth > 8 {
            return key.clone();
        }
        let rank = ManagedArrayType::rank_of_name(&key.name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            let mut elem_key = key.clone();
            elem_key.name = Arc::from(&key.name[..key.name.len() - suffix.len()]);
            let closed_elem =
                Self::close_instantiated_key(&elem_key, depth + 1, declaring_type, method_args);
            if closed_elem == elem_key {
                return key.clone();
            }
            let mut closed = closed_elem;
            closed.name = Arc::from(format!("{}{}", closed.name, suffix));
            return closed;
        }
        if let Some(replaced) = Self::substitute_open_name(key, declaring_type, method_args) {
            return replaced;
        }
        if key.generic_arguments.is_empty() {
            return key.clone();
        }
        let mut changed = false;
        let new_args: Vec<TypeKey> = key
            .generic_arguments
            .iter()
            .map(|arg| {
                let closed_arg =
                    Self::close_instantiated_key(arg, depth + 1, declaring_type, method_args);
                changed |= closed_arg != *arg;
                closed_arg
            })
            .collect();
        if changed {
            let mut result = key.clone();
            result.generic_arguments = Arc::from(new_args);
            result
        } else {
            key.clone()
        }
    }

    /// C# `Instantiate` 内的局部函数 `Close`（1327–1368）。
    /// NOTE(port): `NativePointer` 臂 C# 按引用相等判未变；Rust 按结构相等近似。
    fn close_instantiated_type(
        ty: &TypeConstraint,
        declaring_type: &TypeKey,
        method_args: &[TypeKey],
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> TypeConstraint {
        match ty {
            TypeConstraint::ManagedReference {
                ty: Some(open),
                evidence,
            } if Self::is_open_parameter(open) => {
                if let Some(direct) = Self::substitute_open_name(open, declaring_type, method_args)
                {
                    if fields.map(|f| f.is_value_type(&direct, None)) == Some(Some(true)) {
                        ManagedArrayType::value_constraint_of(&direct, evidence)
                    } else {
                        TypeConstraint::ManagedReference {
                            ty: Some(direct),
                            evidence: evidence.clone(),
                        }
                    }
                } else {
                    ty.clone()
                }
            }
            TypeConstraint::ManagedReference {
                ty: Some(ref_key),
                evidence,
            } => {
                let closed_ref =
                    Self::close_instantiated_key(ref_key, 0, declaring_type, method_args);
                if closed_ref == *ref_key {
                    ty.clone()
                } else {
                    TypeConstraint::ManagedReference {
                        ty: Some(closed_ref),
                        evidence: evidence.clone(),
                    }
                }
            }
            TypeConstraint::ManagedValue {
                ty: val_key,
                evidence,
            } => {
                let closed_val =
                    Self::close_instantiated_key(val_key, 0, declaring_type, method_args);
                if closed_val == *val_key {
                    ty.clone()
                } else {
                    ManagedArrayType::value_constraint_of(&closed_val, evidence)
                }
            }
            TypeConstraint::ManagedByRef {
                ty: Some(by_ref_key),
                ..
            } => {
                let closed_by_ref =
                    Self::close_instantiated_key(by_ref_key, 0, declaring_type, method_args);
                if closed_by_ref == *by_ref_key {
                    ty.clone()
                } else {
                    let mut result = ty.clone();
                    if let TypeConstraint::ManagedByRef { ty: slot, .. } = &mut result {
                        *slot = Some(closed_by_ref);
                    }
                    result
                }
            }
            TypeConstraint::NativePointer {
                pointee: Some(ptr_elem),
                ..
            } => {
                let closed_ptr =
                    Self::close_instantiated_type(ptr_elem, declaring_type, method_args, fields);
                if closed_ptr == **ptr_elem {
                    ty.clone()
                } else {
                    let mut result = ty.clone();
                    if let TypeConstraint::NativePointer { pointee, .. } = &mut result {
                        *pointee = Some(Box::new(closed_ptr));
                    }
                    result
                }
            }
            _ => ty.clone(),
        }
    }

    /// C# `TryMatch`（2266–2553）。
    /// NOTE(port): `RegisterClassReorderStatus` 用本地枚举；`IsOpenSharedReturn`
    /// 在 Rust 的 `FullySharedGenericAbi` 里是私有助手，按其本体镜像在
    /// `is_open_shared_return`（见下方），判据不变。
    #[allow(clippy::too_many_arguments)]
    fn try_match(
        &self,
        candidate: &DispatchMethodInfo,
        prefix_in: &[SemanticExpression],
        assignments: &Definitions,
        abi: Option<&dyn AbiLayoutClassifier>,
        evidence: &khymics_core::evidence::EvidenceSet,
        gpr_count_in: i32,
        raw_gpr_count_in: i32,
        open_candidate: Option<&DispatchMethodInfo>,
    ) -> Option<(PlannedCall, i32)> {
        let before_trim = prefix_in.len() as i32;
        let mut prefix: Vec<SemanticExpression> =
            MethodInfoCallFolding::without_compiler_hidden_method_info_list_in(
                Arc::from(prefix_in.to_vec()),
                Some(assignments),
                Some(candidate.name.as_ref()),
            )
            .to_vec();
        prefix = Self::drop_leading_array_leftovers_candidate(prefix, candidate, assignments);
        let mut gpr_count = gpr_count_in;
        let mut raw_gpr_count = raw_gpr_count_in;
        if gpr_count >= 0 {
            gpr_count =
                (gpr_count - (before_trim - prefix.len() as i32)).clamp(0, prefix.len() as i32);
        }
        let types: Arc<[TypeConstraint]> = if !candidate.parameter_types.is_empty()
            && candidate.parameter_types.len() as i32 == candidate.parameter_count
        {
            candidate.parameter_types.clone()
        } else {
            Arc::from(Vec::<TypeConstraint>::new())
        };
        let defs_values: IndexMap<i32, SemanticExpression> = assignments
            .iter()
            .map(|(id, value)| (*id, (**value).clone()))
            .collect();

        let mut shared_return_buffer: Option<SemanticExpression> = None;
        let mut is_fgs_callee = false;
        let mut fgs_pointer_param_mask: u64 = 0;
        let open_ref = open_candidate.unwrap_or(candidate);
        let open_returns_shared = open_ref
            .return_type
            .as_ref()
            .is_some_and(Self::is_open_shared_return);
        if open_returns_shared
            && gpr_count >= 1
            && gpr_count <= prefix.len() as i32
            && candidate.is_static.is_some()
        {
            let fgs_is_static = candidate.is_static.expect("checked above");
            let mut expected_user_gprs: i32 = if fgs_is_static { 0 } else { 1 };
            if !types.is_empty() && abi.is_some() {
                let abi_ref = abi.expect("checked above");
                let open_params = &open_ref.parameter_types;
                let mut fgs_abi_types: Vec<Aapcs64Type> = Vec::with_capacity(types.len());
                for i in 0..types.len() {
                    let is_open_param = !open_params.is_empty()
                        && i < open_params.len()
                        && !matches!(open_params[i], TypeConstraint::ManagedByRef { .. })
                        && Self::is_open_shared_return(&open_params[i]);
                    if is_open_param {
                        fgs_abi_types.push(Aapcs64Type::pointer());
                        if i < 64 {
                            fgs_pointer_param_mask |= 1u64 << i;
                        }
                    } else {
                        fgs_abi_types.push(abi_ref.classify_parameter(&types[i]));
                    }
                }
                expected_user_gprs = call_abi::runtime_method_input_index(
                    fgs_is_static,
                    &fgs_abi_types,
                    false,
                )
                .unwrap_or(expected_user_gprs);
            } else {
                expected_user_gprs += candidate.parameter_count;
            }
            let candidate_ret_buf = prefix[(gpr_count - 1) as usize].clone();
            let explicitly_fgs =
                FullySharedGenericAbi::is_fully_shared_generic_method(&open_ref.method)
                    || FullySharedGenericAbi::is_fully_shared_generic_method(&candidate.method);
            if (explicitly_fgs && gpr_count == expected_user_gprs + 1)
                || (raw_gpr_count == expected_user_gprs + 1
                    && Self::is_likely_return_buffer_address(&candidate_ret_buf, assignments))
            {
                shared_return_buffer = Some(candidate_ret_buf);
                prefix.remove((gpr_count - 1) as usize);
                gpr_count -= 1;
                if raw_gpr_count > 0 {
                    raw_gpr_count -= 1;
                }
                is_fgs_callee = true;
            }
        }
        if !is_fgs_callee
            && raw_gpr_count >= 0
            && abi.is_some()
            && !types.is_empty()
            && candidate.is_static.is_some()
        {
            let abi_ref = abi.expect("checked above");
            let abi_types: Vec<Aapcs64Type> = types
                .iter()
                .map(|ty| abi_ref.classify_parameter(ty))
                .collect();
            if let Some(expected_gprs) = call_abi::runtime_method_input_index(
                candidate.is_static.expect("checked above"),
                &abi_types,
                false,
            ) && expected_gprs > raw_gpr_count
            {
                return None;
            }
        }

        let registers = &self.register_definitions;
        let is_lane = |argument: &SemanticExpression| {
            VirtualDispatchFolding::is_single_lane_register(
                &Arc::new(argument.clone()),
                assignments,
                Some(registers),
            )
        };
        let is_lane_ref: &dyn Fn(&SemanticExpression) -> bool = &is_lane;

        let mut instance_prefix = prefix.clone();
        let mut instance_register_mismatch = false;
        match Self::try_reorder_aapcs64_register_classes(
            &prefix,
            true,
            &types,
            abi,
            gpr_count,
            is_lane_ref,
            assignments,
            &defs_values,
            is_fgs_callee,
            fgs_pointer_param_mask,
        ) {
            (RegisterReorderStatus::Reordered, aligned) => instance_prefix = aligned,
            (RegisterReorderStatus::Mismatch, _) => instance_register_mismatch = true,
            (RegisterReorderStatus::NotInterleaved, _) => {}
        }
        if !is_fgs_callee
            && !instance_register_mismatch
            && !instance_prefix.is_empty()
            && let Some(packed) = HfaValuePacking::try_pack_arguments(
                &instance_prefix[1..],
                &types,
                abi,
                evidence,
                Some(is_lane_ref),
                Some(&defs_values),
            )
        {
            let mut next: Vec<SemanticExpression> = vec![instance_prefix[0].clone()];
            next.extend(packed.iter().cloned());
            instance_prefix = next;
        }
        if !is_fgs_callee
            && !instance_register_mismatch
            && !instance_prefix.is_empty()
            && let Some(packed) =
                Self::try_pack_two_register_arguments(&instance_prefix[1..], &types, abi, evidence)
        {
            let mut next: Vec<SemanticExpression> = vec![instance_prefix[0].clone()];
            next.extend(packed);
            instance_prefix = next;
        }

        let mut static_prefix = prefix.clone();
        let mut static_register_mismatch = false;
        match Self::try_reorder_aapcs64_register_classes(
            &prefix,
            false,
            &types,
            abi,
            gpr_count,
            is_lane_ref,
            assignments,
            &defs_values,
            is_fgs_callee,
            fgs_pointer_param_mask,
        ) {
            (RegisterReorderStatus::Reordered, aligned) => static_prefix = aligned,
            (RegisterReorderStatus::Mismatch, _) => static_register_mismatch = true,
            (RegisterReorderStatus::NotInterleaved, _) => {}
        }
        if !is_fgs_callee
            && !static_register_mismatch
            && let Some(packed) = HfaValuePacking::try_pack_arguments(
                &static_prefix,
                &types,
                abi,
                evidence,
                Some(is_lane_ref),
                Some(&defs_values),
            )
        {
            static_prefix = packed.to_vec();
        }
        if !is_fgs_callee
            && !static_register_mismatch
            && let Some(packed) =
                Self::try_pack_two_register_arguments(&static_prefix, &types, abi, evidence)
        {
            static_prefix = packed;
        }

        let instance_exact = !instance_register_mismatch
            && candidate.is_static != Some(true)
            && instance_prefix.len() as i32 == candidate.parameter_count + 1
            && !instance_prefix.is_empty()
            && !Self::is_metadata_usage(&instance_prefix[0]);
        let mut static_exact = !static_register_mismatch
            && candidate.is_static == Some(true)
            && static_prefix.len() as i32 == candidate.parameter_count
            && static_prefix
                .iter()
                .all(|argument| !Self::is_metadata_usage(argument));
        if !static_register_mismatch
            && candidate.is_static.is_none()
            && static_prefix.is_empty()
            && candidate.parameter_count == 0
        {
            static_exact = true;
        }
        if !static_register_mismatch
            && candidate.is_static.is_none()
            && static_prefix.len() as i32 == candidate.parameter_count
            && static_prefix.len() >= 2
            && static_prefix
                .iter()
                .all(|argument| !Self::is_metadata_usage(argument))
        {
            static_exact = true;
        }

        if instance_exact != static_exact {
            let (mut planned, unused) = Self::bind_matched_call(
                candidate,
                if instance_exact {
                    &instance_prefix
                } else {
                    &static_prefix
                },
                instance_exact,
                0,
            );
            if is_fgs_callee {
                if planned.structure_return.is_none() {
                    planned.structure_return = shared_return_buffer.clone().map(Arc::new);
                }
                planned.is_fully_shared_callee = true;
                planned.shared_generic_pointer_param_mask = fgs_pointer_param_mask;
            }
            return Some((planned, unused));
        }

        let instance_residue = !instance_register_mismatch
            && candidate.is_static == Some(false)
            && instance_prefix.len() as i32 > candidate.parameter_count + 1
            && !instance_prefix.is_empty()
            && !Self::is_metadata_usage(&instance_prefix[0]);
        let static_residue = !static_register_mismatch
            && candidate.is_static == Some(true)
            && static_prefix.len() as i32 > candidate.parameter_count
            && static_prefix
                .iter()
                .all(|argument| !Self::is_metadata_usage(argument));
        if instance_residue == static_residue {
            return None;
        }
        let (mut planned, unused) = Self::bind_matched_call(
            candidate,
            if instance_residue {
                &instance_prefix
            } else {
                &static_prefix
            },
            instance_residue,
            if instance_residue {
                instance_prefix.len() as i32 - (candidate.parameter_count + 1)
            } else {
                static_prefix.len() as i32 - candidate.parameter_count
            },
        );
        if is_fgs_callee {
            if planned.structure_return.is_none() {
                planned.structure_return = shared_return_buffer.clone().map(Arc::new);
            }
            planned.is_fully_shared_callee = true;
            planned.shared_generic_pointer_param_mask = fgs_pointer_param_mask;
        }
        Some((planned, unused))
    }

    /// C# `FullySharedGenericAbi.IsOpenSharedReturn` 的本体镜像
    /// （Rust 侧该助手在 fully_shared_generic_abi.rs 内为私有）。
    fn is_open_shared_return(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                super::fully_shared_generic_abi::is_type_parameter(key)
                    || (!ManagedArrayType::is_array_key(key)
                        && (FullySharedGenericAbi::contains_marker(Some(&key.name))
                            || FullySharedGenericAbi::contains_marker(Some(&key.namespace))))
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                super::fully_shared_generic_abi::is_type_parameter(key)
                    || FullySharedGenericAbi::layout_varies_with_shared(key)
            }
            _ => false,
        }
    }

    /// C# `IsLikelyReturnBufferAddress`（2555–2576）。
    fn is_likely_return_buffer_address(
        expression: &SemanticExpression,
        assignments: &Definitions,
    ) -> bool {
        if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref() == "runtime.shared_return")
        {
            return true;
        }
        let (root, _) = FrameAddresses::try_flatten(expression, assignments, None, false);
        match &root.kind {
            SemanticExpressionKind::Local {
                preferred_name: Some(name),
                ..
            } => {
                name.as_ref() == "sp"
                    || name.as_ref() == "fp"
                    || name.as_ref() == "x29"
                    || name.starts_with("sp#")
                    || name.starts_with("fp#")
            }
            SemanticExpressionKind::Unknown { reason, .. } => {
                reason.contains("sp#0") || reason.contains("x29#0")
            }
            _ => false,
        }
    }

    /// C# `TryReorderAapcs64RegisterClasses`（2591–2779）。
    #[allow(clippy::too_many_arguments)]
    fn try_reorder_aapcs64_register_classes(
        prefix: &[SemanticExpression],
        is_instance: bool,
        parameter_types: &[TypeConstraint],
        abi: Option<&dyn AbiLayoutClassifier>,
        gpr_count: i32,
        is_lane: &dyn Fn(&SemanticExpression) -> bool,
        assignments: &Definitions,
        defs_values: &IndexMap<i32, SemanticExpression>,
        is_fgs_callee: bool,
        fgs_pointer_param_mask: u64,
    ) -> (RegisterReorderStatus, Vec<SemanticExpression>) {
        let not_interleaved = (RegisterReorderStatus::NotInterleaved, Vec::new());
        let Some(abi_ref) = abi else {
            return not_interleaved;
        };
        if parameter_types.is_empty() {
            return not_interleaved;
        }
        let mut seen_simd_param = false;
        let mut has_interleaved = false;
        let mut layouts: Vec<Aapcs64Type> = Vec::with_capacity(parameter_types.len());
        let mut param_uses_simd: Vec<bool> = Vec::with_capacity(parameter_types.len());
        for (i, parameter_type) in parameter_types.iter().enumerate() {
            let is_fgs_pointer_param =
                is_fgs_callee && i < 64 && ((fgs_pointer_param_mask >> i) & 1) != 0;
            let layout = if is_fgs_pointer_param {
                Aapcs64Type::pointer()
            } else {
                abi_ref.classify_parameter(parameter_type)
            };
            let is_simd_param = !is_fgs_pointer_param
                && (matches!(
                    layout.kind,
                    Aapcs64TypeKind::Float16
                        | Aapcs64TypeKind::Float32
                        | Aapcs64TypeKind::Float64
                        | Aapcs64TypeKind::Vector64
                        | Aapcs64TypeKind::Vector128
                ) || layout.is_homogeneous_aggregate());
            layouts.push(layout);
            param_uses_simd.push(is_simd_param);
            if is_simd_param {
                seen_simd_param = true;
            } else if seen_simd_param {
                has_interleaved = true;
            }
        }
        if !has_interleaved {
            return not_interleaved;
        }
        if gpr_count < 0 {
            return not_interleaved;
        }
        if gpr_count as usize >= prefix.len() || (is_instance && gpr_count == 0) {
            return (RegisterReorderStatus::Mismatch, Vec::new());
        }
        let gpr_count_usize = gpr_count as usize;
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(prefix.len());
        let mut gpr_index: usize = 0;
        let mut simd_index: usize = gpr_count_usize;
        let mut simd_regs_used: i32 = 0;
        if is_instance {
            builder.push(prefix[gpr_index].clone());
            gpr_index += 1;
        }
        for i in 0..parameter_types.len() {
            let layout = &layouts[i];
            if param_uses_simd[i]
                && matches!(
                    layout.kind,
                    Aapcs64TypeKind::Float16
                        | Aapcs64TypeKind::Float32
                        | Aapcs64TypeKind::Float64
                        | Aapcs64TypeKind::Vector64
                        | Aapcs64TypeKind::Vector128
                )
            {
                if simd_regs_used >= 8 || simd_index >= prefix.len() {
                    return (RegisterReorderStatus::Mismatch, Vec::new());
                }
                builder.push(prefix[simd_index].clone());
                simd_index += 1;
                simd_regs_used += 1;
                continue;
            }
            if param_uses_simd[i]
                && layout.is_homogeneous_aggregate()
                && layout.homogeneous_element_count > 1
            {
                if simd_regs_used + layout.homogeneous_element_count > 8
                    || simd_index >= prefix.len()
                {
                    return (RegisterReorderStatus::Mismatch, Vec::new());
                }
                let first_simd = prefix[simd_index].clone();
                if HfaValuePacking::is_packed_value_with_abi(&first_simd, &parameter_types[i], abi)
                    && !is_lane(&first_simd)
                {
                    builder.push(first_simd.clone());
                    simd_index += 1;
                    let mut remaining_simd_params = 0;
                    for next in (i + 1)..layouts.len() {
                        if param_uses_simd[next] {
                            remaining_simd_params += 1;
                        }
                    }
                    let max_trailing = (layout.homogeneous_element_count - 1).max(0);
                    let mut skipped_trailing = 0;
                    while simd_index < prefix.len()
                        && skipped_trailing < max_trailing
                        && (prefix.len() - simd_index) as i32 > remaining_simd_params
                        && HfaValuePacking::is_trailing_lane_of(
                            &prefix[simd_index],
                            &first_simd,
                            Some(defs_values),
                        )
                    {
                        simd_index += 1;
                        skipped_trailing += 1;
                    }
                } else {
                    if simd_index + layout.homogeneous_element_count as usize > prefix.len() {
                        return (RegisterReorderStatus::Mismatch, Vec::new());
                    }
                    for _lane in 0..layout.homogeneous_element_count {
                        builder.push(prefix[simd_index].clone());
                        simd_index += 1;
                    }
                }
                simd_regs_used += layout.homogeneous_element_count;
                continue;
            }
            if !is_fgs_callee
                && let TypeConstraint::ManagedValue { ty: managed, .. } = &parameter_types[i]
                && is_two_register_aggregate(Some(layout))
            {
                if gpr_index >= gpr_count_usize {
                    return (RegisterReorderStatus::Mismatch, Vec::new());
                }
                let current = &prefix[gpr_index];
                if let TypeConstraint::ManagedValue {
                    ty: current_key, ..
                } = &current.ty
                    && TypeKey::same_definition(current_key, managed)
                {
                    builder.push(prefix[gpr_index].clone());
                    gpr_index += 1;
                } else if gpr_index + 1 < gpr_count_usize {
                    builder.push(prefix[gpr_index].clone());
                    gpr_index += 1;
                    builder.push(prefix[gpr_index].clone());
                    gpr_index += 1;
                } else {
                    return (RegisterReorderStatus::Mismatch, Vec::new());
                }
                continue;
            }
            if gpr_index >= gpr_count_usize {
                return (RegisterReorderStatus::Mismatch, Vec::new());
            }
            builder.push(prefix[gpr_index].clone());
            gpr_index += 1;
        }
        let _ = assignments;
        while gpr_index < gpr_count_usize {
            builder.push(prefix[gpr_index].clone());
            gpr_index += 1;
        }
        while simd_index < prefix.len() {
            builder.push(prefix[simd_index].clone());
            simd_index += 1;
        }
        (RegisterReorderStatus::Reordered, builder)
    }

    /// C# `TryPackTwoRegisterArguments`（2787–2854）。
    fn try_pack_two_register_arguments(
        arguments: &[SemanticExpression],
        parameter_types: &[TypeConstraint],
        abi: Option<&dyn AbiLayoutClassifier>,
        evidence: &khymics_core::evidence::EvidenceSet,
    ) -> Option<Vec<SemanticExpression>> {
        let abi_ref = abi?;
        if parameter_types.is_empty() || arguments.len() <= parameter_types.len() {
            return None;
        }
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        let mut arg_index: usize = 0;
        let mut packed_any = false;
        for parameter_type in parameter_types {
            if arg_index >= arguments.len() {
                return None;
            }
            if let TypeConstraint::ManagedValue { ty: managed, .. } = parameter_type
                && is_two_register_aggregate(Some(&abi_ref.classify_parameter(parameter_type)))
            {
                let current = &arguments[arg_index];
                if let TypeConstraint::ManagedValue {
                    ty: current_key, ..
                } = &current.ty
                    && TypeKey::same_definition(current_key, managed)
                {
                    builder.push(current.clone());
                    arg_index += 1;
                    continue;
                }
                if arg_index + 1 >= arguments.len()
                    || VirtualDispatchFolding::is_simd_register(&Arc::new(current.clone()))
                    || VirtualDispatchFolding::is_simd_register(&Arc::new(
                        arguments[arg_index + 1].clone(),
                    ))
                {
                    return None;
                }
                let seed = Arc::new(Self::default_intrinsic(parameter_type, evidence));
                let combined = RegisterLanes::insert_lane(&seed, 0, current, evidence);
                let combined =
                    RegisterLanes::insert_lane(&combined, 1, &arguments[arg_index + 1], evidence);
                builder.push((*combined).clone());
                arg_index += 2;
                packed_any = true;
                continue;
            }
            builder.push(arguments[arg_index].clone());
            arg_index += 1;
        }
        if !packed_any {
            return None;
        }
        while arg_index < arguments.len() {
            builder.push(arguments[arg_index].clone());
            arg_index += 1;
        }
        Some(builder)
    }

    /// C# `BindMatchedCall`（2856–2895）+ `ReturnsInRegister`（2901–2907）+
    /// `SameShape`（2909–2912）。
    fn bind_matched_call(
        candidate: &DispatchMethodInfo,
        prefix: &[SemanticExpression],
        instance: bool,
        unused: i32,
    ) -> (PlannedCall, i32) {
        let all_args: Vec<SemanticExpression> = if instance && !prefix.is_empty() {
            prefix[1..].to_vec()
        } else {
            prefix.to_vec()
        };
        let mut arguments = all_args.clone();
        if arguments.len() as i32 > candidate.parameter_count {
            arguments.truncate(candidate.parameter_count.max(0) as usize);
        }
        let mut planned = PlannedCall {
            method: candidate.method.clone(),
            name: candidate.name.clone(),
            receiver: if instance && !prefix.is_empty() {
                Some(Arc::new(prefix[0].clone()))
            } else {
                None
            },
            arguments: Arc::from(arguments),
            return_type: candidate.return_type.clone(),
            parameter_types: candidate.parameter_types.clone(),
            dispatch: CallDispatch::Direct,
            structure_return: None,
            usage_instance: None,
            consumed_arg_slots: Vec::new(),
            invoker_result: false,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
            receiver_read: None,
        };
        if unused > 0
            && all_args.len() as i32 == candidate.parameter_count + 1
            && !candidate.returns_void
            && !Self::returns_in_register(candidate.return_type.as_ref())
            && Self::is_pointer_like(&all_args[all_args.len() - 1], None)
            && !VirtualDispatchFolding::is_simd_register(&Arc::new(
                all_args[all_args.len() - 1].clone(),
            ))
        {
            planned.structure_return = Some(Arc::new(all_args[all_args.len() - 1].clone()));
        }
        (planned, unused)
    }

    fn returns_in_register(ty: Option<&TypeConstraint>) -> bool {
        matches!(
            ty,
            Some(
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. }
                    | TypeConstraint::ManagedByRef { .. }
            )
        )
    }

    fn same_shape(left: &PlannedCall, right: &PlannedCall) -> bool {
        left.name == right.name
            && left.receiver.is_none() == right.receiver.is_none()
            && left.arguments.len() == right.arguments.len()
    }

    /// C# `TryFallbackNamedCall`（2920–2962）+ `UnwrapEnumeratorThis`（2968–3001）+
    /// `IsBoxedObjectHeader`（3003–3004）。
    fn try_fallback_named_call(
        &self,
        usage_name: &str,
        prefix_in: &[SemanticExpression],
        assignments: &Definitions,
    ) -> Option<PlannedCall> {
        let (assembly, full_name, method_name) = try_parse_usage_name(usage_name)?;
        if method_name == ".ctor"
            || method_name == ".cctor"
            || self.is_method_info_only_arguments(prefix_in, assignments)
        {
            return None;
        }
        let mut prefix: Vec<SemanticExpression> =
            MethodInfoCallFolding::without_compiler_hidden_method_info_list_in(
                Arc::from(prefix_in.to_vec()),
                Some(assignments),
                Some(method_name.as_str()),
            )
            .to_vec();
        prefix = Self::drop_leading_array_leftovers_named(&prefix, &full_name, assignments);
        let mut receiver: Option<Arc<SemanticExpression>> = None;
        let mut arguments = prefix;
        if !arguments.is_empty() && !Self::is_metadata_usage(&arguments[0]) {
            receiver = Some(Arc::new(Self::unwrap_enumerator_this(
                &arguments[0],
                &full_name,
            )));
            arguments = arguments[1..].to_vec();
        }
        let arguments: Vec<SemanticExpression> =
            MethodInfoCallFolding::without_compiler_hidden_method_info_list_in(
                Arc::from(arguments),
                Some(assignments),
                Some(method_name.as_str()),
            )
            .to_vec();
        if arguments.iter().any(Self::is_metadata_usage) {
            return None;
        }
        let ty = type_key_from_full_name(&assembly, &full_name)
            .unwrap_or_else(|| TypeKey::new(assembly.clone(), "", full_name.clone()));
        Some(PlannedCall {
            method: MethodKey::new(ty, method_name.clone()),
            name: Arc::from(method_name.as_str()),
            receiver,
            arguments: Arc::from(arguments),
            return_type: None,
            parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
            dispatch: CallDispatch::Direct,
            structure_return: None,
            usage_instance: None,
            consumed_arg_slots: Vec::new(),
            invoker_result: false,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
            receiver_read: None,
        })
    }

    fn unwrap_enumerator_this(
        receiver: &SemanticExpression,
        type_name: &str,
    ) -> SemanticExpression {
        if !type_name.contains("Enumerator") {
            return receiver.clone();
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &receiver.kind
            && operator.as_ref() == "+"
            && matches!(right.kind, SemanticExpressionKind::Constant { .. })
            && Self::is_boxed_object_header(right)
        {
            return (**left).clone();
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &receiver.kind
            && matches!(name.as_ref(), "ptr.add" | "arm64.add")
            && arguments.len() == 2
            && Self::is_boxed_object_header(&arguments[1])
        {
            return arguments[0].clone();
        }
        receiver.clone()
    }

    fn is_boxed_object_header(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(16)
    }

    /// C# `IsUsageSlotLoad`（3006）、`IsRgctxSlotLoad`（3013–3051）、
    /// `IsMethodInfoOnlyArguments`（3053–3059）、`IsIntegerConstant`（3061–3064）。
    /// NOTE(port): `IsMethodInfoOnlyArguments` 的 `TryMetadataMethod` 判据走
    /// 静态名字投影（见 `try_metadata_method_name`）。
    fn is_usage_slot_load(arguments: &[SemanticExpression]) -> bool {
        arguments.is_empty() || arguments.iter().all(Self::is_integer_constant)
    }

    fn is_rgctx_slot_load(arguments: &[SemanticExpression], assignments: &Definitions) -> bool {
        if arguments.is_empty()
            || arguments.len() > 2
            || (arguments.len() == 2 && !Self::is_integer_constant(&arguments[1]))
        {
            return false;
        }
        let mut current = Arc::new(arguments[0].clone());
        for _ in 0..6 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = assignments.get(id)
            {
                current = definition.clone();
                continue;
            }
            if matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "runtime.methodinfo")
            {
                return true;
            }
            let load_base: Option<SemanticExpression> =
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments: inner,
                    ..
                } = &current.kind
                    && matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && !inner.is_empty()
                    && (inner.len() == 1 || Self::is_integer_constant(&inner[1]))
                {
                    Some(inner[0].clone())
                } else {
                    None
                };
            if let Some(base) = load_base {
                current = Arc::new(base);
                continue;
            }
            return false;
        }
        false
    }

    fn is_method_info_only_arguments(
        &self,
        arguments: &[SemanticExpression],
        assignments: &Definitions,
    ) -> bool {
        !arguments.is_empty()
            && arguments.iter().all(|argument| {
                Self::is_integer_constant(argument)
                    || MethodInfoCallFolding::try_metadata_method_name(
                        &Arc::new(argument.clone()),
                        assignments,
                    )
                    .is_some()
            })
    }

    fn is_integer_constant(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
            if matches!(value,
                ConstValue::Bool(_) | ConstValue::Char(_) | ConstValue::I8(_) | ConstValue::I16(_)
                | ConstValue::I32(_) | ConstValue::I64(_) | ConstValue::U8(_) | ConstValue::U16(_)
                | ConstValue::U32(_) | ConstValue::U64(_) | ConstValue::F32(_) | ConstValue::F64(_)))
    }

    /// C# `IsMetadataUsage`（5902–5905）。
    fn is_metadata_usage(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.") || name.starts_with("got."))
    }

    /// C# `DropLeadingArrayLeftovers`（3872–3911）+ `IsArrayLeftoverThis`
    /// （3913–3921）+ `LooksLikeArrayApi`（3923–3939）+ `TypeKeyOf`（3941–3948）。
    fn drop_leading_array_leftovers_candidate(
        prefix: Vec<SemanticExpression>,
        candidate: &DispatchMethodInfo,
        assignments: &Definitions,
    ) -> Vec<SemanticExpression> {
        if candidate.is_static == Some(true)
            || ManagedArrayType::is_array_api(&candidate.method.declaring_type)
        {
            return prefix;
        }
        Self::drop_leading_array_leftovers_named(
            &prefix,
            &candidate.method.declaring_type.full_name(),
            assignments,
        )
    }

    fn drop_leading_array_leftovers_named(
        prefix: &[SemanticExpression],
        declaring_full_name: &str,
        assignments: &Definitions,
    ) -> Vec<SemanticExpression> {
        if prefix.is_empty() || Self::looks_like_array_api(declaring_full_name) {
            return prefix.to_vec();
        }
        let mut index = 0;
        while index < prefix.len() && Self::is_array_leftover_this(&prefix[index], assignments) {
            index += 1;
        }
        if index == 0
            || index >= prefix.len()
            || Self::is_metadata_usage(&prefix[index])
            || matches!(
                MethodInfoCallFolding::unwrap(&Arc::new(prefix[index].clone()), assignments).kind,
                SemanticExpressionKind::Constant { .. }
            )
        {
            return prefix.to_vec();
        }
        prefix[index..].to_vec()
    }

    fn is_array_leftover_this(expression: &SemanticExpression, assignments: &Definitions) -> bool {
        let current = MethodInfoCallFolding::unwrap(&Arc::new(expression.clone()), assignments);
        ManagedArrayType::is_array(&current.ty)
            || ManagedArrayType::is_array(&expression.ty)
            || Self::type_key_of(&current).is_some_and(|ty| ManagedArrayType::is_array_key(&ty))
    }

    fn looks_like_array_api(full_name: &str) -> bool {
        if full_name.is_empty() {
            return false;
        }
        let name = match full_name.rfind('.') {
            Some(dot) => &full_name[dot + 1..],
            None => full_name,
        };
        ManagedArrayType::rank_of_name(name) >= 1 || name == "Array" || name == "Object"
    }

    fn type_key_of(expression: &SemanticExpression) -> Option<TypeKey> {
        match &expression.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }

    /// C# `WithoutCompilerLeftoverArguments`（3950–3966）+
    /// `IsCompilerLeftoverArgument`（3968–4002）。
    fn without_compiler_leftover_arguments(
        prefix: &[SemanticExpression],
        assignments: &Definitions,
    ) -> Vec<SemanticExpression> {
        let mut kept = prefix.to_vec();
        loop {
            let leftover = kept
                .last()
                .is_some_and(|last| Self::is_compiler_leftover_argument(last, assignments));
            if !leftover {
                break;
            }
            kept.pop();
        }
        kept
    }

    fn is_compiler_leftover_argument(
        expression: &SemanticExpression,
        assignments: &Definitions,
    ) -> bool {
        let mut current = Arc::new(expression.clone());
        for _ in 0..6 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = assignments.get(id)
            {
                current = definition.clone();
                continue;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
            {
                if matches!(
                    name.as_ref(),
                    "arm64.mrs"
                        | "stack_chk"
                        | "stack_chk_guard"
                        | "runtime.methodinfo"
                        | "runtime.shared_return"
                ) {
                    return true;
                }
                if name.starts_with("load.") && !arguments.is_empty() {
                    let base = arguments[0].clone();
                    current = Arc::new(base);
                    continue;
                }
            }
            return false;
        }
        false
    }

    /// C# `IsPointerLike`（5457–5472）。
    fn is_pointer_like(expression: &SemanticExpression, assignments: Option<&Definitions>) -> bool {
        if assignments.is_some_and(|defs| Self::try_address(expression, defs).is_some()) {
            return true;
        }
        matches!(expression.kind, SemanticExpressionKind::Local { .. })
            || matches!(expression.kind, SemanticExpressionKind::Binary { .. })
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(),
                    "runtime.shared_return" | "arm64.store_writeback" | "ptr.add" | "arm64.add" | "arm64.sub"))
    }

    /// C# `UnwrapStoredFrameArgs`（5371–5410）：把帧上存好的 args[] 格换回存进去的值。
    /// NOTE(port): C# 的 `call` 参数可空，Rust 侧既有签名恒传调用点；`Visible`
    /// 键按结构相等近似引用相等（见 `ArgArrayStores` 处 NOTE）。
    fn unwrap_stored_frame_args(
        arguments: Arc<[SemanticExpression]>,
        assignments: &Definitions,
        arg_stores: &ArgArrayStores,
        call: &Arc<SemanticExpression>,
        parameter_types: &[TypeConstraint],
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments;
        }
        let has_visible = Self::visible_entry(arg_stores, call).is_some();
        let visible = Self::stores_visible_to(arg_stores, call);
        let fallback = if has_visible {
            None
        } else {
            Some(&arg_stores.by_address)
        };
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        for (index, argument) in arguments.iter().enumerate() {
            if Self::keeps_frame_address(parameter_types.get(index), abi) {
                builder.push(argument.clone());
                continue;
            }
            builder.push(Self::unwrap_stored_frame_arg(
                argument,
                assignments,
                visible,
                fallback,
            ));
        }
        Arc::from(builder)
    }

    /// C# `KeepsFrameAddress`（5419–5448）。
    fn keeps_frame_address(
        ty: Option<&TypeConstraint>,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> bool {
        if matches!(
            ty,
            Some(
                TypeConstraint::ManagedByRef { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. }
            )
        ) {
            return true;
        }
        if let Some(TypeConstraint::ManagedValue { ty: key, .. }) = ty {
            if let Some(abi) = abi {
                let layout = abi.classify(ty.expect("checked above"));
                if layout.is_homogeneous_floating_aggregate()
                    || matches!(
                        layout.kind,
                        Aapcs64TypeKind::Integer
                            | Aapcs64TypeKind::Float32
                            | Aapcs64TypeKind::Float64
                    )
                {
                    return false;
                }
                // 分类器对非 HFA 大结构体常退回 Pointer：AAPCS64 按值传的就是副本指针。
                return layout.kind != Aapcs64TypeKind::Aggregate || layout.size > 16;
            }
            return !key.name.is_empty() && !Self::is_system_numeric_primitive(key);
        }
        false
    }

    /// C# `IsSystemNumericPrimitive`（5450–5455）。
    fn is_system_numeric_primitive(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "System"
            && !key.is_constructed()
            && matches!(
                key.name.as_ref(),
                "Boolean"
                    | "SByte"
                    | "Byte"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "IntPtr"
                    | "UIntPtr"
                    | "Char"
                    | "Single"
                    | "Double"
            )
    }

    /// C# `UnwrapStoredFrameArg`（5474–5513）。
    fn unwrap_stored_frame_arg(
        argument: &SemanticExpression,
        assignments: &Definitions,
        stores: &IndexMap<(i32, i64), SemanticExpression>,
        fallback: Option<&IndexMap<(i32, i64), SemanticExpression>>,
    ) -> SemanticExpression {
        let mut current = Arc::new(argument.clone());
        let mut settled = argument.clone();
        for _ in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                let id = *id;
                if Self::try_stored_slot(stores, fallback, id, 0).is_none()
                    && let Some(definition) = assignments.get(&id)
                    && !matches!(&definition.kind, SemanticExpressionKind::Local { id: peeled, .. } if *peeled == id)
                    && Self::is_address_definition(definition, assignments)
                {
                    current = definition.clone();
                    continue;
                }
            }
            let Some((base_id, offset)) = Self::try_address(&current, assignments) else {
                break;
            };
            let Some(stored) = Self::try_stored_slot(stores, fallback, base_id, offset) else {
                break;
            };
            if Self::same_stored(&current, &stored, assignments) {
                break;
            }
            current = Arc::new(stored.clone());
            settled = stored;
        }
        settled
    }

    /// C# `IsAddressDefinition`（5515–5543）。
    fn is_address_definition(expression: &SemanticExpression, assignments: &Definitions) -> bool {
        let mut current = expression.clone();
        for _ in 0..4 {
            match &current.kind {
                SemanticExpressionKind::Binary { operator, .. }
                    if matches!(operator.as_ref(), "+" | "-") =>
                {
                    return true;
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(
                        name.as_ref(),
                        "ptr.add"
                            | "arm64.add"
                            | "arm64.sub"
                            | "arm64.store_writeback"
                            | "runtime.shared_return"
                    ) =>
                {
                    return true;
                }
                SemanticExpressionKind::Local { id, .. } => {
                    let id = *id;
                    match assignments.get(&id) {
                        Some(nested) if !matches!(&nested.kind, SemanticExpressionKind::Local { id: nid, .. } if *nid == id) =>
                        {
                            current = (**nested).clone();
                        }
                        _ => return false,
                    }
                }
                _ => return false,
            }
        }
        false
    }

    /// C# `TryStoredSlot`（5545–5564）。
    fn try_stored_slot(
        stores: &IndexMap<(i32, i64), SemanticExpression>,
        fallback: Option<&IndexMap<(i32, i64), SemanticExpression>>,
        base_id: i32,
        offset: i64,
    ) -> Option<SemanticExpression> {
        if let Some(stored) = stores.get(&(base_id, offset)) {
            return Some(stored.clone());
        }
        if let Some(fallback) = fallback
            && let Some(stored) = fallback.get(&(base_id, offset))
        {
            return Some(stored.clone());
        }
        None
    }

    /// C# `SameStored`（5566–5574）：两边都剥到定义后按结构相等（C# `Equals`）。
    fn same_stored(
        left: &SemanticExpression,
        right: &SemanticExpression,
        assignments: &Definitions,
    ) -> bool {
        let a = MethodInfoCallFolding::unwrap(&Arc::new(left.clone()), assignments);
        let b = MethodInfoCallFolding::unwrap(&Arc::new(right.clone()), assignments);
        *a == *b
    }

    /// C# `TryAddress`（5576–5622）：帧基址局部 + 位移的地址形。
    fn try_address(
        expression: &SemanticExpression,
        assignments: &Definitions,
    ) -> Option<(i32, i64)> {
        let current = MethodInfoCallFolding::unwrap(&Arc::new(expression.clone()), assignments);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        {
            let op = operator.as_ref();
            if op == "+" || op == "-" {
                if let (Some(base), Some(delta)) = (
                    Self::try_frame_base(left, assignments),
                    SemanticConstants::try_int64(right),
                ) {
                    return Some((base, if op == "-" { -delta } else { delta }));
                }
                if op == "+"
                    && let (Some(addend), Some(base)) = (
                        SemanticConstants::try_int64(left),
                        Self::try_frame_base(right, assignments),
                    )
                {
                    return Some((base, addend));
                }
            }
            return None;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        {
            if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 {
                if let (Some(base), Some(plus)) = (
                    Self::try_frame_base(&arguments[0], assignments),
                    SemanticConstants::try_int64(&arguments[1]),
                ) {
                    return Some((base, plus));
                }
            }
            if name.as_ref() == "arm64.sub" && arguments.len() == 2 {
                if let (Some(base), Some(minus)) = (
                    Self::try_frame_base(&arguments[0], assignments),
                    SemanticConstants::try_int64(&arguments[1]),
                ) {
                    return Some((base, -minus));
                }
            }
            return None;
        }
        if let SemanticExpressionKind::Local { id, .. } = &current.kind {
            return Some((*id, 0));
        }
        None
    }

    /// C# `TryFrameBase`（5628–5633）。
    fn try_frame_base(expression: &SemanticExpression, assignments: &Definitions) -> Option<i32> {
        if let Some(id) = Self::try_local_id(expression) {
            return Some(id);
        }
        let unwrapped = MethodInfoCallFolding::unwrap(&Arc::new(expression.clone()), assignments);
        Self::try_local_id(&unwrapped)
    }

    /// C# `LocalIds`（5635–5649）。
    fn local_ids(expression: &Arc<SemanticExpression>, assignments: &Definitions) -> Vec<i32> {
        let mut ids: Vec<i32> = Vec::new();
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            ids.push(*id);
        }
        let unwrapped = MethodInfoCallFolding::unwrap(expression, assignments);
        if let SemanticExpressionKind::Local { id, .. } = &unwrapped.kind {
            let same = matches!(&expression.kind, SemanticExpressionKind::Local { id: own, .. } if *own == *id);
            if !same {
                ids.push(*id);
            }
        }
        ids
    }

    /// C# `TryLocalId`（5651–5661）。
    fn try_local_id(expression: &SemanticExpression) -> Option<i32> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            Some(*id)
        } else {
            None
        }
    }

    /// C# `CallType`（2162–2224）。
    /// NOTE(port): `layout as IMethodReturnTypeLookup` 的 `FixedReturnType` 臂
    /// （2175–2180）跳过——Rust 侧 `fixed_return_type` 只在独立的
    /// `IMethodReturnTypeLookup` trait 对象上，`dyn IInstanceFieldLookup` 取不到
    /// 该面；值类型实参的 `IsValueType` 臂（2220）已接（`layout` 为空时不生效）。
    fn call_type(
        planned: &PlannedCall,
        intrinsic: &Arc<SemanticExpression>,
        layout: Option<&dyn IInstanceFieldLookup>,
    ) -> TypeConstraint {
        let declared = &planned.return_type;
        if let Some(fixed) = declared
            && Self::is_fixed_return(fixed)
        {
            return Self::inflate_return(fixed.clone(), planned, &intrinsic.evidence);
        }
        if planned.method.generic_arguments.len() != 1 {
            return declared.clone().unwrap_or_else(|| intrinsic.ty.clone());
        }
        let argument = &planned.method.generic_arguments[0];
        let reference = TypeConstraint::ManagedReference {
            ty: Some(argument.clone()),
            evidence: intrinsic.evidence.clone(),
        };
        if (SharedGenericUseFolding::is_array_returning_query(Some(&planned.name))
            || SharedGenericUseFolding::is_array_returning_query(Some(&planned.method.name)))
            && let Some(array) = ManagedArrayType::try_create(&reference)
        {
            return TypeConstraint::ManagedReference {
                ty: Some(array),
                evidence: intrinsic.evidence.clone(),
            };
        }
        if SharedGenericUseFolding::is_sequence_returning_query(Some(&planned.name))
            || SharedGenericUseFolding::is_sequence_returning_query(Some(&planned.method.name))
        {
            return TypeConstraint::ManagedReference {
                ty: Some(SharedGenericUseFolding::enumerable_of(argument.clone())),
                evidence: intrinsic.evidence.clone(),
            };
        }
        let declared_or_intrinsic = declared.clone().unwrap_or_else(|| intrinsic.ty.clone());
        if let Some(closed) = SharedGenericUseFolding::try_close_container(
            &declared_or_intrinsic,
            argument,
            &intrinsic.evidence,
        ) {
            return closed;
        }
        if let Some(declared) = declared
            && let Some(container) = SharedGenericUseFolding::close_container_over_parameter(
                declared,
                argument,
                &intrinsic.evidence,
            )
        {
            return container;
        }
        match declared {
            None => {
                if layout.map(|l| l.is_value_type(argument, None)) == Some(Some(true)) {
                    ManagedArrayType::value_constraint_of(argument, &intrinsic.evidence)
                } else {
                    reference
                }
            }
            Some(declared) if Self::is_open_return(declared) => {
                if layout.map(|l| l.is_value_type(argument, None)) == Some(Some(true)) {
                    ManagedArrayType::value_constraint_of(argument, &intrinsic.evidence)
                } else {
                    reference
                }
            }
            Some(declared) => Self::inflate_return(declared.clone(), planned, &intrinsic.evidence),
        }
    }

    /// C# `IsFixedReturn`（2230–2239）。
    fn is_fixed_return(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
        ) || Self::is_void(ty)
            || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() != "Object")
            || matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if !SharedGenericUseFolding::is_system_object(key)
                    && !SharedGenericUseFolding::is_type_parameter(key)
                    && !SharedGenericUseFolding::has_open_generic_argument(key))
    }

    /// C# `IsOpenReturn`（2241）。
    fn is_open_return(ty: &TypeConstraint) -> bool {
        SharedGenericUseFolding::is_open_type(ty)
    }

    /// C# `InflateReturn`（2243–2257）。
    fn inflate_return(
        declared: TypeConstraint,
        planned: &PlannedCall,
        evidence: &khymics_core::evidence::EvidenceSet,
    ) -> TypeConstraint {
        if planned.method.generic_arguments.len() != 1 {
            return declared;
        }
        SharedGenericUseFolding::try_close_container(
            &declared,
            &planned.method.generic_arguments[0],
            evidence,
        )
        .unwrap_or(declared)
    }

    /// C# `IsVoid`（2259–2264）。
    fn is_void(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System" && key.name.as_ref() == "Void")
    }

    /// C# `AssignmentsForMethodInfo`（5914–5948）：单赋值基底上跑四轮多赋值合意。
    fn assignments_for_method_info(
        &mut self,
        method: &SemanticMethod,
        dispatch_resolver: Option<&dyn IVirtualDispatchResolver>,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> Definitions {
        let mut assignments = Self::single_assignments(method);
        let all = Self::all_assignments(method);
        for _round in 0..4 {
            let mut changed = false;
            for (id, values) in &all {
                if values.len() < 2 || assignments.contains_key(id) {
                    continue;
                }
                // NOTE(compile-fix): sequential lets instead of an `or_else`
                // chain whose closure captures `&mut self` while `assignments`
                // is borrowed — same lazy order, borrows end before `insert`.
                let mut agreed = Self::try_agree_interface_lookup(values, &assignments);
                if agreed.is_none() {
                    agreed =
                        self.try_agree_method_info(values, &assignments, dispatch_resolver, lookup);
                }
                if agreed.is_none() {
                    agreed = Self::try_agree_rgctx_table(values, &assignments);
                }
                if agreed.is_none() {
                    agreed = Self::try_agree_metadata_entity(values, &assignments);
                }
                if let Some(agreed) = agreed {
                    assignments.insert(*id, agreed);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        assignments
    }

    /// C# `TryAgreeRgctxTable`（5956–5986）。
    /// NOTE(port): C# 按 `SemanticDump.Expression` 的打印形比较两条链；Rust 无
    /// dump 移植，按 `structurally_equal` 比较（忽略 evidence/宽度）。
    fn try_agree_rgctx_table(
        values: &[Arc<SemanticExpression>],
        assignments: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let mut shape: Option<Arc<SemanticExpression>> = None;
        let mut agreed: Option<Arc<SemanticExpression>> = None;
        for value in values {
            let current = MethodInfoCallFolding::unwrap(value, assignments);
            if !Self::is_rgctx_slot_load(std::slice::from_ref(current.as_ref()), assignments)
                || matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "runtime.methodinfo")
            {
                return None;
            }
            match &shape {
                None => {
                    shape = Some(current.clone());
                    agreed = Some(current.clone());
                }
                Some(shape_arc) => {
                    if !SemanticDefinitions::structurally_equal(shape_arc, &current) {
                        return None;
                    }
                }
            }
        }
        if shape.is_some() { agreed } else { None }
    }

    /// C# `TryAgreeMetadataEntity`（5994–6020）：每一路都是同一个 metadata 实体。
    fn try_agree_metadata_entity(
        values: &[Arc<SemanticExpression>],
        assignments: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let mut first: Option<Arc<SemanticExpression>> = None;
        for value in values {
            let current = MethodInfoCallFolding::unwrap(value, assignments);
            let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind else {
                return None;
            };
            if !name.starts_with("metadata.") {
                return None;
            }
            if let Some(known) = &first
                && !SemanticDefinitions::structurally_equal(known, &current)
            {
                return None;
            }
            if first.is_none() {
                first = Some(current);
            }
        }
        first
    }

    /// C# `TryAgreeInterfaceLookup`（6022–6070）：各臂定出同一个接口槽，或与
    /// 快路径 invoke-data 臂兼容，取能定名的那条 lookup。
    fn try_agree_interface_lookup(
        values: &[Arc<SemanticExpression>],
        assignments: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let mut name: Option<String> = None;
        let mut assembly: Option<String> = None;
        let mut slot: Option<i32> = None;
        let mut lookup: Option<Arc<SemanticExpression>> = None;
        for value in values {
            if let Some((interface_name, image, found_slot)) =
                MethodInfoCallFolding::try_read_interface_lookup(value, assignments)
            {
                if name.is_none() {
                    name = Some(interface_name);
                    assembly = Some(image);
                    slot = Some(found_slot);
                    lookup = Some(MethodInfoCallFolding::unwrap(value, assignments));
                    continue;
                }
                let mismatch = name.as_deref() != Some(interface_name.as_str())
                    || slot != Some(found_slot)
                    || (!Self::same_assembly_name(assembly.as_deref().unwrap_or(""), &image)
                        && !assembly.as_deref().unwrap_or("").is_empty()
                        && !image.is_empty());
                if mismatch {
                    return None;
                }
                continue;
            }
            if !Self::is_compatible_invoke_data_arm(value, assignments) {
                return None;
            }
        }
        lookup
    }

    /// C# `TryAgreeMethodInfo`（6072–6121）：各臂认出同一个 MethodInfo usage。
    fn try_agree_method_info(
        &mut self,
        values: &[Arc<SemanticExpression>],
        assignments: &Definitions,
        dispatch_resolver: Option<&dyn IVirtualDispatchResolver>,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut usage: Option<String> = None;
        let mut chosen: Option<Arc<SemanticExpression>> = None;
        for value in values {
            if let Some((found_name, _, _)) =
                self.try_metadata_method(value, assignments, dispatch_resolver, lookup, None)
            {
                if usage.is_none() {
                    usage = Some(found_name);
                    chosen = Some(value.clone());
                    continue;
                }
                if usage.as_deref() != Some(found_name.as_str()) {
                    return None;
                }
                continue;
            }
            if !Self::is_compatible_invoke_data_arm(value, assignments) {
                return None;
            }
        }
        chosen
    }

    /// C# `IsCompatibleInvokeDataArm`（6127–6143）：快路径臂的指针加减 / 再 ldr 形状。
    fn is_compatible_invoke_data_arm(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> bool {
        let current = MethodInfoCallFolding::unwrap(expression, assignments);
        match &current.kind {
            SemanticExpressionKind::Local { .. } => false,
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "+" | "-")
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => matches!(
                name.as_ref(),
                "load.unknown"
                    | "load.compound"
                    | "load.compound_part"
                    | "ptr.add"
                    | "arm64.add"
                    | "arm64.sub"
            ),
            _ => false,
        }
    }

    /// C# `AllAssignments`（6145–6164）。
    fn all_assignments(method: &SemanticMethod) -> IndexMap<i32, Vec<Arc<SemanticExpression>>> {
        let mut values: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    values.entry(*id).or_default().push(value.clone());
                }
            }
        }
        values
    }

    /// C# `SingleAssignments`（6166–6231）：单赋值与同值（含同名 metadata.method）多赋值合意三轮。
    fn single_assignments(method: &SemanticMethod) -> Definitions {
        let all = Self::all_assignments(method);
        let mut values: Definitions = IndexMap::new();
        for (id, list) in &all {
            if list.len() == 1 {
                values.insert(*id, list[0].clone());
            }
        }
        for _round in 0..3 {
            let mut added = false;
            for (id, list) in &all {
                if list.len() < 2 || values.contains_key(id) {
                    continue;
                }
                let first = SemanticDefinitions::deref(&list[0], &values);
                let mut agree = true;
                for other in &list[1..] {
                    let other_derefed = SemanticDefinitions::deref(other, &values);
                    let same_metadata_name = matches!(
                        (&first.kind, &other_derefed.kind),
                        (
                            SemanticExpressionKind::RuntimeIntrinsic { name: n1, .. },
                            SemanticExpressionKind::RuntimeIntrinsic { name: n2, .. }
                        ) if n1.as_ref() == n2.as_ref()
                            && n1.starts_with(METADATA_METHOD_PREFIX)
                    );
                    if !SemanticDefinitions::structurally_equal(&first, &other_derefed)
                        && !same_metadata_name
                    {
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

    /// C# `FactDbVirtualDispatchResolver.SameAssemblyName`（1055–1064）的本地镜像。
    fn same_assembly_name(left: &str, right: &str) -> bool {
        fn strip_dll(name: &str) -> &str {
            if name.len() >= 4 && name[name.len() - 4..].eq_ignore_ascii_case(".dll") {
                &name[..name.len() - 4]
            } else {
                name
            }
        }
        !left.is_empty()
            && !right.is_empty()
            && strip_dll(left).eq_ignore_ascii_case(strip_dll(right))
    }

    /// C# `CollectMethodInfoLocals`（5690–5720）：扫 call.unknown/call.indirect 的
    /// MethodInfo 实参（经 `TryFindMethodInfo`），收它顺定义链用到的局部。
    fn collect_method_info_locals(
        &mut self,
        method: &SemanticMethod,
        assignments: &Definitions,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> HashSet<i32> {
        let mut locals: HashSet<i32> = HashSet::new();
        let dispatch_resolver = self.dispatch_resolver.clone();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in Self::call_expressions(statement) {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                    else {
                        continue;
                    };
                    if !matches!(name.as_ref(), "call.unknown" | "call.indirect") {
                        continue;
                    }
                    let Some((index, _, _, _, _)) = self.try_find_method_info(
                        arguments,
                        assignments,
                        dispatch_resolver.as_deref(),
                        lookup,
                    ) else {
                        continue;
                    };
                    Self::collect_locals(
                        &Arc::new(arguments[index].clone()),
                        assignments,
                        &mut locals,
                    );
                }
            }
        }
        locals
    }

    /// C# `CollectLocals`（5741–5771）：从 MethodInfo 实参顺定义链收局部 id。
    pub fn collect_locals(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
        locals: &mut HashSet<i32>,
    ) {
        let mut current = expression.clone();
        for _ in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    locals.insert(*id);
                    match assignments.get(id) {
                        Some(definition) => current = definition.clone(),
                        None => return,
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "load.unknown" | "load.compound" | "load.compound_part"
                ) && !arguments.is_empty() =>
                {
                    current = Arc::new(arguments[0].clone());
                }
                _ => return,
            }
        }
    }

    /// C# `CallExpressions`（5722–5739）：语句顶层值（Assign/Expression/Return/Throw）。
    fn call_expressions(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => vec![value.clone()],
            SemanticStatementKind::Expression { value } => vec![value.clone()],
            SemanticStatementKind::Return { value: Some(value) } => vec![value.clone()],
            SemanticStatementKind::Throw { value, .. } => vec![value.clone()],
            _ => Vec::new(),
        }
    }

    /// `WithStackPassedTail` 的停步判据（C# 320–325）：顶层值里已有一次调用。
    fn statement_has_call(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. } => {
                    true
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    matches!(name.as_ref(), "call.unknown" | "call.indirect")
                }
                _ => false,
            })
            || Self::call_expressions(statement)
                .iter()
                .any(|value| matches!(value.kind, SemanticExpressionKind::Call { .. }))
    }

    /// C# `IsGenericInvokePreludeCall`（5773–5775）。
    fn is_generic_invoke_prelude_call(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if MethodInfoCallFolding::is_generic_invoke_helper(name)
                || MethodInfoCallFolding::is_unbound_generic_invoke(expression, None))
    }

    /// C# `CollectConstrainedPreps`（4424–4468）。
    /// NOTE(port): `RuntimeOperation.ConstrainedCallData`/`StaticConstrainedCallData`
    /// 判据在 Rust IR 无 `Operation` 字段，按名字降级（原始 codegen 名与
    /// `il2cpp.` 规范名各一组）。
    fn collect_constrained_preps(method: &SemanticMethod) -> IndexMap<i32, ConstrainedCallPrep> {
        let mut preps: IndexMap<i32, ConstrainedCallPrep> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                    continue;
                };
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                else {
                    continue;
                };
                let is_instance_prep = name.as_ref()
                    == "il2cpp_codegen_get_runtime_constrained_call_data"
                    || name.as_ref() == "il2cpp.constrained_call_data";
                let is_static_prep = name.as_ref()
                    == "il2cpp_codegen_get_runtime_static_constrained_call_data"
                    || name.as_ref() == "il2cpp.static_constrained_call_data";
                if is_instance_prep && arguments.len() >= 4 {
                    preps.insert(
                        *target_id,
                        ConstrainedCallPrep {
                            target_local_id: *target_id,
                            is_static: false,
                            type_arg: arguments[0].clone(),
                            method_arg: arguments[1].clone(),
                            obj_buffer_arg: Some(arguments[2].clone()),
                            data_buffer_arg: arguments[3].clone(),
                            box_buffer_arg: (arguments.len() >= 5).then(|| arguments[4].clone()),
                        },
                    );
                } else if is_static_prep && arguments.len() >= 3 {
                    preps.insert(
                        *target_id,
                        ConstrainedCallPrep {
                            target_local_id: *target_id,
                            is_static: true,
                            type_arg: arguments[0].clone(),
                            method_arg: arguments[1].clone(),
                            obj_buffer_arg: None,
                            data_buffer_arg: arguments[2].clone(),
                            box_buffer_arg: None,
                        },
                    );
                }
            }
        }
        preps
    }

    /// C# `TryPlanConstrainedCallData`（4470–4576）。
    #[allow(clippy::too_many_arguments)]
    fn try_plan_constrained_call_data(
        &mut self,
        call: &Arc<SemanticExpression>,
        assignments: &Definitions,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        _lookup: Option<&dyn IStaticFieldLookup>,
        arg_stores: &ArgArrayStores,
    ) -> Option<PlannedCall> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: call_name,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        let preps = arg_stores.constrained_preps.as_ref()?;
        if call_name.as_ref() != "call.indirect" || preps.is_empty() || arguments.is_empty() {
            return None;
        }
        // 直接间接调用以末格为目标；或经 invoker_method 间接调用时 x0 是该指针。
        let mut prep: Option<ConstrainedCallPrep> = None;
        let mut invoked_via_target = false;
        if let SemanticExpressionKind::Local { id, .. } = &arguments[arguments.len() - 1].kind
            && let Some(found) = preps.get(id)
        {
            prep = Some(found.clone());
            invoked_via_target = true;
        } else if arguments.len() >= 5
            && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
            && let Some(found) = preps.get(id)
        {
            prep = Some(found.clone());
        }
        let prep = prep?;
        let (usage_name, method_type_argument, _) = self.try_metadata_method(
            &Arc::new(prep.method_arg.clone()),
            assignments,
            None,
            None,
            None,
        )?;

        let mut user_args: Vec<SemanticExpression>;
        let mut structure_return: Option<SemanticExpression> = None;
        let mut consumed_slots: Vec<(i32, i64)> = Vec::new();
        if invoked_via_target {
            let mut call_args: Vec<SemanticExpression> = arguments[..arguments.len() - 1].to_vec();
            if !call_args.is_empty()
                && Self::references_buffer(
                    &call_args[call_args.len() - 1],
                    &prep.data_buffer_arg,
                    assignments,
                )
            {
                call_args.pop();
            }
            if !prep.is_static
                && !call_args.is_empty()
                && Self::references_buffer(&call_args[0], &prep.data_buffer_arg, assignments)
            {
                call_args.remove(0);
            }
            user_args = call_args;
        } else {
            let args_ptr = Arc::new(arguments[3].clone());
            if arguments.len() >= 6 {
                structure_return = Some(arguments[4].clone());
            }
            let (raw, slots, _) = Self::read_arg_array(&args_ptr, call, assignments, arg_stores);
            user_args = raw;
            consumed_slots = slots;
            if user_args.is_empty() && Self::is_scalar_forwarded_arg(&args_ptr, assignments) {
                user_args = vec![arguments[3].clone()];
            }
        }

        if prep.is_static {
            let mut planned = self.try_bind(
                &usage_name,
                &user_args,
                assignments,
                resolver,
                abi,
                &call.evidence,
                method_type_argument.as_ref(),
                false,
                false,
                false,
                None,
                None,
                -1,
            )?;
            planned.dispatch = CallDispatch::Direct;
            planned.structure_return = structure_return.clone().map(Arc::new);
            planned.consumed_arg_slots = consumed_slots;
            planned.invoker_result = structure_return.is_some();
            if let Some(consumed) = &arg_stores.consumed_constrained_preps {
                consumed.borrow_mut().insert(prep.target_local_id);
            }
            return Some(planned);
        }

        let constrained_type =
            Self::constrained_receiver_type(&prep.type_arg, assignments, &call.evidence);
        let obj_buffer = prep.obj_buffer_arg.as_ref()?;
        let receiver = Self::build_constrained_receiver(
            obj_buffer,
            &constrained_type,
            assignments,
            &call.evidence,
        );
        let mut user_with_receiver: Vec<SemanticExpression> = vec![receiver];
        user_with_receiver.extend(user_args.iter().cloned());
        let mut planned = self.try_bind(
            &usage_name,
            &user_with_receiver,
            assignments,
            resolver,
            abi,
            &call.evidence,
            method_type_argument.as_ref(),
            true,
            false,
            false,
            None,
            None,
            -1,
        )?;
        planned.dispatch = CallDispatch::Virtual;
        planned.structure_return = structure_return.clone().map(Arc::new);
        planned.consumed_arg_slots = consumed_slots;
        planned.invoker_result = structure_return.is_some();
        if let Some(consumed) = &arg_stores.consumed_constrained_preps {
            consumed.borrow_mut().insert(prep.target_local_id);
        }
        Some(planned)
    }

    /// C# `ReferencesBuffer`（4577–4601）。
    fn references_buffer(
        candidate: &SemanticExpression,
        buffer: &SemanticExpression,
        assignments: &Definitions,
    ) -> bool {
        let mut unwrapped =
            MethodInfoCallFolding::unwrap(&Arc::new(candidate.clone()), assignments);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &unwrapped.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && !arguments.is_empty()
        {
            let ptr = arguments[0].clone();
            unwrapped = MethodInfoCallFolding::unwrap(&Arc::new(ptr), assignments);
        }
        let buf = MethodInfoCallFolding::unwrap(&Arc::new(buffer.clone()), assignments);
        if SemanticDefinitions::structurally_equal(&unwrapped, &buf) {
            return true;
        }
        if let SemanticExpressionKind::Binary { operator, left, .. } = &unwrapped.kind
            && matches!(operator.as_ref(), "+" | "add")
        {
            let left_unwrapped = MethodInfoCallFolding::unwrap(left, assignments);
            return SemanticDefinitions::structurally_equal(&left_unwrapped, &buf);
        }
        false
    }

    /// C# `IsConstrainedMethod`（1553–1558）：方法实参来自约束调用 RGCTX 项。
    fn is_constrained_method(method: &SemanticExpression, assignments: &Definitions) -> bool {
        let unwrapped = MethodInfoCallFolding::unwrap(&Arc::new(method.clone()), assignments);
        unwrapped
            .evidence
            .items()
            .iter()
            .any(|item| item.rule_id.as_ref() == RgctxTypeFolding::CONSTRAINED_CALL_RULE)
    }

    /// C# `ConstrainedReceiverType`（1561–1569）。
    fn constrained_receiver_type(
        ty: &SemanticExpression,
        assignments: &Definitions,
        evidence: &khymics_core::evidence::EvidenceSet,
    ) -> TypeConstraint {
        let unwrapped = MethodInfoCallFolding::unwrap(&Arc::new(ty.clone()), assignments);
        if let TypeConstraint::ManagedReference { ty: Some(key), .. } = &unwrapped.ty {
            return TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            };
        }
        TypeConstraint::Unknown {
            evidence: evidence.clone(),
        }
    }

    /// C# `BuildConstrainedReceiver`（4098–4160）。
    fn build_constrained_receiver(
        obj: &SemanticExpression,
        constrained_type: &TypeConstraint,
        assignments: &Definitions,
        evidence: &khymics_core::evidence::EvidenceSet,
    ) -> SemanticExpression {
        // 1. obj 已是同定义的值类型，直接作接收者。
        if let TypeConstraint::ManagedValue { ty: obj_type, .. } = &obj.ty
            && let TypeConstraint::ManagedValue {
                ty: target_type, ..
            } = constrained_type
            && TypeKey::same_definition(obj_type, target_type)
        {
            return obj.clone();
        }
        // 2. obj 是取地址表达式 `&target`，直接解引用。
        let unwrapped = MethodInfoCallFolding::unwrap(&Arc::new(obj.clone()), assignments);
        if let SemanticExpressionKind::Unary { operator, operand } = &unwrapped.kind
            && matches!(operator.as_ref(), "&" | "address_of")
        {
            return (**operand).clone();
        }
        // 3. obj 是托管 ref 形参/引用（如 `Start<TStateMachine>(ref TStateMachine)`），直接作接收者。
        if let TypeConstraint::ManagedByRef {
            ty: by_ref_type, ..
        } = &obj.ty
            && (matches!(obj.kind, SemanticExpressionKind::Parameter { .. })
                || matches!(constrained_type, TypeConstraint::Unknown { .. })
                || (by_ref_type.is_some()
                    && matches!(constrained_type, TypeConstraint::ManagedValue { .. })
                    && TypeKey::same_definition(
                        by_ref_type.as_ref().expect("checked above"),
                        match constrained_type {
                            TypeConstraint::ManagedValue { ty, .. } => ty,
                            _ => unreachable!(),
                        },
                    )))
        {
            return obj.clone();
        }
        // 4. obj 是静态栈帧上的具体值类型地址：保留帧地址并标为 ManagedByRef(T)。
        if let TypeConstraint::ManagedValue { ty: frame_type, .. } = constrained_type
            && AddressForm::of(&Arc::new(obj.clone()), assignments).is_frame()
        {
            let by_ref = TypeConstraint::ManagedByRef {
                ty: Some(frame_type.clone()),
                evidence: evidence.clone(),
                direction: ByRefDirection::Ref,
                erased_reference: false,
            };
            return match &obj.kind {
                SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                    let mut result = obj.clone();
                    result.ty = by_ref;
                    result
                }
                _ => obj.clone(),
            };
        }
        // 5. 约束类型未解析且 obj 本身已是局部/形参，直接沿用。
        if matches!(constrained_type, TypeConstraint::Unknown { .. })
            && matches!(
                obj.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
        {
            return obj.clone();
        }
        SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.unknown"),
                arguments: Arc::from(vec![obj.clone()]),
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
            constrained_type.clone(),
            evidence.clone(),
        )
    }

    /// C# `DropSpentConstrainedPreps`（4603–4645）。
    fn drop_spent_constrained_preps(
        method: SemanticMethod,
        consumed_locals: &HashSet<i32>,
    ) -> SemanticMethod {
        let mut reads: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let is_local_assign = matches!(
                    &statement.kind,
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. })
                );
                let walked: Vec<Arc<SemanticExpression>> = if is_local_assign {
                    if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
                        SemanticExpressionWalk::all(Some(value))
                    } else {
                        Vec::new()
                    }
                } else {
                    SemanticExpressionWalk::all_statement(statement)
                };
                for expr in walked {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                        *reads.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut builder: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && consumed_locals.contains(id)
                    && reads.get(id).copied().unwrap_or(0) == 0
                {
                    changed = true;
                    continue;
                }
                builder.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        builder,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `CollectArgArrayStores`（4647–4765）。
    /// NOTE(port): C# 签名还带 `assignments`，但 `EnumerateArgStores`/
    /// `TryArgArrayStore` 本体只用 store 的直写实参（从不读该表），故已落地的
    /// 无 assignments 签名行为等价。
    fn collect_arg_array_stores(
        method: &SemanticMethod,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> ArgArrayStores {
        let pointer_size = lookup
            .and_then(|l| l.pointer_size())
            .filter(|size| *size > 0 && *size <= 8)
            .unwrap_or(8);
        let mut slots: IndexMap<i32, IndexMap<i32, SemanticExpression>> = IndexMap::new();
        let mut addresses: IndexMap<(i32, i64), SemanticExpression> = IndexMap::new();
        let mut visible: Vec<(
            Arc<SemanticExpression>,
            IndexMap<(i32, i64), SemanticExpression>,
        )> = Vec::new();
        let mut block_writes: IndexMap<i32, IndexMap<(i32, i64), SemanticExpression>> =
            IndexMap::new();
        let mut calls_in_block: IndexMap<
            i32,
            Vec<(
                Arc<SemanticExpression>,
                IndexMap<(i32, i64), SemanticExpression>,
            )>,
        > = IndexMap::new();
        for block in &method.blocks {
            let mut prefix: IndexMap<(i32, i64), SemanticExpression> = IndexMap::new();
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind
                    && matches!(name.as_ref(), "store.unknown" | "store.compound")
                {
                    for (base_id, offset, value) in
                        Self::enumerate_arg_stores(statement, pointer_size)
                    {
                        prefix.insert((base_id, offset), value.clone());
                        addresses.insert((base_id, offset), value.clone());
                        if offset >= 0 && Self::is_pointer_aligned(offset, pointer_size) {
                            slots
                                .entry(base_id)
                                .or_default()
                                .insert((offset / pointer_size) as i32, value);
                        }
                    }
                }
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    let is_call_site = match &expression.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                            name.as_ref() == "call.unknown"
                                || name.as_ref() == "call.indirect"
                                || name.as_ref() == "il2cpp_codegen_runtime_constrained_call"
                                || name.as_ref() == "il2cpp.constrained_call"
                                || name.as_ref() == "il2cpp.delegate_invoke"
                                || name.as_ref().starts_with("il2cpp_codegen_delegate_invoke_")
                        }
                        SemanticExpressionKind::Call { .. } => true,
                        _ => false,
                    };
                    if is_call_site {
                        calls_in_block
                            .entry(block.id)
                            .or_default()
                            .push((expression.clone(), prefix.clone()));
                    }
                }
            }
            block_writes.insert(block.id, prefix);
        }

        let reaching = Self::reaching_stores(method, &block_writes);
        for (block_id, listed) in &calls_in_block {
            let incoming = reaching.get(block_id).cloned().unwrap_or_default();
            for (call, prefix) in listed {
                let overlaid = Self::overlay_stores(&incoming, prefix);
                if let Some(existing) = visible.iter_mut().find(|(site, _)| **site == **call) {
                    existing.1 = overlaid;
                } else {
                    visible.push((call.clone(), overlaid));
                }
            }
        }

        let mut by_local: IndexMap<i32, Arc<[SemanticExpression]>> = IndexMap::new();
        for (base_id, by_slot) in &slots {
            let max = by_slot.keys().copied().max().unwrap_or(-1);
            if max < 0 {
                continue;
            }
            let mut builder: Vec<SemanticExpression> = Vec::new();
            let mut complete = true;
            for index in 0..=max {
                match by_slot.get(&index) {
                    Some(value) => builder.push(value.clone()),
                    None => {
                        builder.clear();
                        complete = false;
                        break;
                    }
                }
            }
            if complete && builder.len() as i32 == max + 1 {
                by_local.insert(*base_id, Arc::from(builder));
            }
        }

        let constrained_preps = Self::collect_constrained_preps(method);
        let has_preps = !constrained_preps.is_empty();
        ArgArrayStores {
            by_local,
            by_address: addresses,
            visible,
            pointer_size,
            all_definitions: Self::all_assignments(method),
            constrained_preps: if has_preps {
                Some(constrained_preps)
            } else {
                None
            },
            consumed_constrained_preps: if has_preps {
                Some(RefCell::new(HashSet::new()))
            } else {
                None
            },
        }
    }

    /// C# `ReachingStores`（4772–4824）。
    fn reaching_stores(
        method: &SemanticMethod,
        block_writes: &IndexMap<i32, IndexMap<(i32, i64), SemanticExpression>>,
    ) -> IndexMap<i32, IndexMap<(i32, i64), SemanticExpression>> {
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in &method.blocks {
            predecessors.insert(block.id, Vec::new());
        }
        for block in &method.blocks {
            for successor in SemanticReachability::statement_successors(block) {
                if let Some(listed) = predecessors.get_mut(&successor) {
                    listed.push(block.id);
                }
            }
        }
        let mut outgoing: IndexMap<i32, IndexMap<(i32, i64), SemanticExpression>> = IndexMap::new();
        for block in &method.blocks {
            outgoing.insert(
                block.id,
                block_writes.get(&block.id).cloned().unwrap_or_default(),
            );
        }
        let mut incoming: IndexMap<i32, IndexMap<(i32, i64), SemanticExpression>> = IndexMap::new();
        let mut changed = true;
        for _pass in 0..(method.blocks.len() + 2) {
            if !changed {
                break;
            }
            changed = false;
            for block in &method.blocks {
                let preds = predecessors.get(&block.id).cloned().unwrap_or_default();
                let merged = Self::merge_stores(&preds, &outgoing);
                incoming.insert(block.id, merged.clone());
                let written = block_writes.get(&block.id).cloned().unwrap_or_default();
                let next = Self::overlay_stores(&merged, &written);
                let current_outgoing = outgoing.get(&block.id).cloned().unwrap_or_default();
                if !Self::same_store_map(&current_outgoing, &next) {
                    outgoing.insert(block.id, next);
                    changed = true;
                }
            }
        }
        incoming
    }

    /// C# `MergeStores`（4826–4859）。
    fn merge_stores(
        predecessors: &[i32],
        outgoing: &IndexMap<i32, IndexMap<(i32, i64), SemanticExpression>>,
    ) -> IndexMap<(i32, i64), SemanticExpression> {
        if predecessors.is_empty() {
            return IndexMap::new();
        }
        let mut merged: Option<IndexMap<(i32, i64), SemanticExpression>> = None;
        for predecessor in predecessors {
            let Some(stores) = outgoing.get(predecessor) else {
                return IndexMap::new();
            };
            if merged.is_none() {
                merged = Some(stores.clone());
                continue;
            }
            let merged_map = merged.as_mut().expect("checked above");
            let keys: Vec<(i32, i64)> = merged_map.keys().copied().collect();
            for key in keys {
                let mismatch = match stores.get(&key) {
                    Some(value) => merged_map.get(&key) != Some(value),
                    None => true,
                };
                if mismatch {
                    merged_map.shift_remove(&key);
                }
            }
        }
        merged.unwrap_or_default()
    }

    /// C# `OverlayStores`（4861–4877）。
    fn overlay_stores(
        incoming: &IndexMap<(i32, i64), SemanticExpression>,
        local: &IndexMap<(i32, i64), SemanticExpression>,
    ) -> IndexMap<(i32, i64), SemanticExpression> {
        if incoming.is_empty() {
            return local.clone();
        }
        let mut overlay = incoming.clone();
        for (key, value) in local {
            overlay.insert(*key, value.clone());
        }
        overlay
    }

    /// C# `SameStoreMap`（4879–4897）。
    fn same_store_map(
        left: &IndexMap<(i32, i64), SemanticExpression>,
        right: &IndexMap<(i32, i64), SemanticExpression>,
    ) -> bool {
        if left.len() != right.len() {
            return false;
        }
        for (key, value) in left {
            match right.get(key) {
                Some(other) if other == value => {}
                _ => return false,
            }
        }
        true
    }

    /// C# `EnumerateArgStores`（4899–4919）。语句身份按 (块, 序号) 键近似引用相等（见 `without_consumed_arg_arrays`）。
    fn enumerate_arg_stores(
        statement: &SemanticStatement,
        pointer_size: i64,
    ) -> Vec<(i32, i64, SemanticExpression)> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return Vec::new();
        };
        if name.as_ref() == "store.compound"
            && arguments.len() >= 4
            && let Some(pair_base) = Self::try_local_id(&arguments[2])
            && let Some(pair_offset) = SemanticConstants::try_int64(&arguments[3])
            && Self::is_pointer_aligned(pair_offset, pointer_size)
        {
            return vec![
                (pair_base, pair_offset, arguments[0].clone()),
                (pair_base, pair_offset + pointer_size, arguments[1].clone()),
            ];
        }
        match Self::try_arg_array_store(statement) {
            Some(slot) => vec![slot],
            None => Vec::new(),
        }
    }

    /// C# `IsPointerAligned`（4921–4922）。
    fn is_pointer_aligned(offset: i64, pointer_size: i64) -> bool {
        pointer_size != 0 && offset % pointer_size == 0
    }

    /// C# `TryArgArrayStore`（4924–4954）。
    fn try_arg_array_store(
        statement: &SemanticStatement,
    ) -> Option<(i32, i64, SemanticExpression)> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return None;
        };
        if arguments.is_empty() {
            return None;
        }
        let value = arguments[0].clone();
        if arguments.len() >= 3
            && let Some(base_id) = Self::try_local_id(&arguments[1])
            && let Some(offset) = SemanticConstants::try_int64(&arguments[2])
        {
            return Some((base_id, offset, value));
        }
        if arguments.len() >= 2
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments: add_args,
                ..
            } = &arguments[1].kind
            && matches!(name.as_ref(), "ptr.add" | "arm64.add")
            && add_args.len() == 2
            && let Some(base_id) = Self::try_local_id(&add_args[0])
            && let Some(offset) = SemanticConstants::try_int64(&add_args[1])
        {
            return Some((base_id, offset, value));
        }
        None
    }

    /// C# `ReadArgArray`（4956–5009）：返回 (已解帧值, 槽, 原样指针值)。
    fn read_arg_array(
        args_ptr: &Arc<SemanticExpression>,
        call: &Arc<SemanticExpression>,
        assignments: &Definitions,
        arg_stores: &ArgArrayStores,
    ) -> (
        Vec<SemanticExpression>,
        Vec<(i32, i64)>,
        Vec<SemanticExpression>,
    ) {
        let visible = Self::stores_visible_to(arg_stores, call);
        let fallback = if Self::visible_entry(arg_stores, call).is_some() {
            None
        } else {
            Some(&arg_stores.by_address)
        };
        let pointer = arg_stores.pointer_size;
        let make_slots = |base_id: i32, start: i64, count: usize| -> Vec<(i32, i64)> {
            (0..count)
                .map(|index| (base_id, start + index as i64 * pointer))
                .collect()
        };
        for id in Self::local_ids(args_ptr, assignments) {
            let local_slots = Self::try_sequential_slots(id, 0, visible, pointer);
            if !local_slots.is_empty() {
                let slots = make_slots(id, 0, local_slots.len());
                let unwrapped =
                    Self::unwrap_arg_slots(&local_slots, assignments, visible, fallback);
                return (unwrapped, slots, local_slots);
            }
            if let Some(values) = arg_stores.by_local.get(&id) {
                let values: Vec<SemanticExpression> = values.iter().cloned().collect();
                let slots = make_slots(id, 0, values.len());
                let unwrapped = Self::unwrap_arg_slots(&values, assignments, visible, fallback);
                return (unwrapped, slots, values);
            }
        }
        if let Some((base_id, start)) = Self::try_address(args_ptr, assignments)
            && Self::is_pointer_aligned(start, pointer)
        {
            let frame_slots = Self::try_sequential_slots(base_id, start, visible, pointer);
            if !frame_slots.is_empty() {
                let slots = make_slots(base_id, start, frame_slots.len());
                let unwrapped =
                    Self::unwrap_arg_slots(&frame_slots, assignments, visible, fallback);
                return (unwrapped, slots, frame_slots);
            }
        }
        for id in Self::local_ids(args_ptr, assignments) {
            let run = Self::try_contiguous_store_run(id, visible, pointer);
            if !run.is_empty() {
                let first = visible
                    .keys()
                    .filter(|key| key.0 == id && Self::is_pointer_aligned(key.1, pointer))
                    .map(|key| key.1)
                    .min()
                    .expect("run non-empty implies an aligned key");
                let slots = make_slots(id, first, run.len());
                let unwrapped = Self::unwrap_arg_slots(&run, assignments, visible, fallback);
                return (unwrapped, slots, run);
            }
        }
        (Vec::new(), Vec::new(), Vec::new())
    }

    /// C# `IsScalarForwardedArg`（5011–5028）。
    fn is_scalar_forwarded_arg(
        args_ptr: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> bool {
        let unwrapped = MethodInfoCallFolding::unwrap(args_ptr, assignments);
        if SemanticConstants::try_int64(&unwrapped) == Some(0)
            || Self::try_address(args_ptr, assignments).is_some()
            || AddressForm::of(args_ptr, assignments).is_frame()
        {
            return false;
        }
        matches!(
            args_ptr.ty,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::Enum { .. }
        ) || matches!(&args_ptr.ty, TypeConstraint::Integer { width, .. } if *width < 64)
            || matches!(
                &args_ptr.ty,
                TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Signed | Signedness::Unsigned,
                    ..
                }
            )
    }

    /// C# `WithoutConsumedArgArrays`（5037–5183）。
    /// NOTE(port): C# 的语句身份字典按引用相等，Rust 侧按 (块号, 语句序号) 键近似；
    /// `IL2CPP_TRACE_INVOKER` 诊断输出未移植（纯诊断）。
    fn without_consumed_arg_arrays(
        &self,
        method: SemanticMethod,
        assignments: &Definitions,
        pointer_size: i64,
    ) -> SemanticMethod {
        if self.consumed_arg_slots.is_empty() {
            return method;
        }
        let consumed = &self.consumed_arg_slots;

        let mut read: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let target_arc: Option<Arc<SemanticExpression>> = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        Some(target.clone())
                    }
                    _ => None,
                };
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && !target_arc
                            .as_ref()
                            .is_some_and(|target| Arc::ptr_eq(&node, target))
                    {
                        read.insert(*id);
                    }
                }
            }
        }

        let mut touches: IndexMap<(i32, usize), HashSet<(i32, i64)>> = IndexMap::new();
        let mut escapes: IndexMap<(i32, usize), Vec<(i32, i64)>> = IndexMap::new();
        for block in &method.blocks {
            for (stmt_index, statement) in block.statements.iter().enumerate() {
                let key = (block.id, stmt_index);
                let mut escaped: Vec<(i32, i64)> = Vec::new();
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &node.kind
                        && name.starts_with("call.")
                    {
                        for argument in arguments.iter() {
                            if let Some(slot) = Self::try_address(argument, assignments) {
                                escaped.push(slot);
                            }
                        }
                    }
                }
                if !escaped.is_empty() {
                    escapes.insert(key, escaped);
                }

                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && !read.contains(id)
                {
                    continue;
                }

                let is_store = matches!(
                    &statement.kind,
                    SemanticStatementKind::StoreIntrinsic { name, .. }
                        if matches!(name.as_ref(), "store.unknown" | "store.compound")
                ) && !Self::enumerate_arg_stores(statement, pointer_size).is_empty();

                let mut touched: HashSet<(i32, i64)> = HashSet::new();
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && name.starts_with("load.")
                        && arguments.len() >= 2
                        && let Some(load_base) = Self::try_local_id(&arguments[0])
                        && let Some(load_offset) = SemanticConstants::try_int64(&arguments[1])
                    {
                        touched.insert((load_base, load_offset));
                    }
                    if !is_store && let Some(slot) = Self::try_address(&expression, assignments) {
                        touched.insert(slot);
                    }
                }
                if !touched.is_empty() {
                    touches.insert(key, touched);
                }
            }
        }

        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut removed: HashSet<(i32, usize)> = HashSet::new();
        let mut narrowed: IndexMap<(i32, usize), SemanticStatement> = IndexMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                else {
                    continue;
                };
                if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
                    continue;
                }
                let written = Self::enumerate_arg_stores(statement, pointer_size);
                if written.is_empty()
                    || !written
                        .iter()
                        .any(|slot| consumed.contains(&(slot.0, slot.1)))
                {
                    continue;
                }
                let reached: Option<Vec<Option<(i32, usize)>>> = if written
                    .iter()
                    .all(|slot| consumed.contains(&(slot.0, slot.1)))
                {
                    Some(
                        written
                            .iter()
                            .map(|slot| {
                                let mut single: HashSet<(i32, i64)> = HashSet::new();
                                single.insert((slot.0, slot.1));
                                Self::reached_touch(
                                    &blocks,
                                    block.id,
                                    index,
                                    single,
                                    &touches,
                                    &escapes,
                                    assignments,
                                    pointer_size,
                                )
                            })
                            .collect(),
                    )
                } else {
                    None
                };
                if let Some(reached_slots) = &reached
                    && reached_slots.iter().all(|use_site| use_site.is_none())
                {
                    removed.insert((block.id, index));
                    continue;
                }
                // 成对写的两格里只有一格之后还有用处：没用处的那一格只为这次调用而写，去掉它。
                if let Some(reached_slots) = &reached
                    && ((reached_slots.first().is_some_and(|slot| slot.is_none())
                        && reached_slots.get(1).is_some_and(|slot| slot.is_some()))
                        || (reached_slots.first().is_some_and(|slot| slot.is_some())
                            && reached_slots.get(1).is_some_and(|slot| slot.is_none())))
                    && name.as_ref() == "store.compound"
                    && arguments.len() >= 4
                {
                    let kept = if reached_slots[0].is_none() {
                        &written[1]
                    } else {
                        &written[0]
                    };
                    let pair_offset_expr = &arguments[3];
                    narrowed.insert(
                        (block.id, index),
                        SemanticStatement {
                            kind: SemanticStatementKind::StoreIntrinsic {
                                name: Arc::from("store.unknown"),
                                arguments: Arc::from(vec![
                                    kept.2.clone(),
                                    arguments[2].clone(),
                                    SemanticExpression::new(
                                        SemanticExpressionKind::Constant {
                                            value: ConstValue::I64(kept.1),
                                            written_to_register: false,
                                        },
                                        pair_offset_expr.ty.clone(),
                                        pair_offset_expr.evidence.clone(),
                                    ),
                                ]),
                                access_width: pointer_size as i32,
                                value_count: 1,
                                zero_from: 0,
                            },
                            evidence: statement.evidence.clone(),
                        },
                    );
                }
            }
        }

        if removed.is_empty() && narrowed.is_empty() {
            return method;
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let affected = block.statements.iter().enumerate().any(|(index, _)| {
                removed.contains(&(block.id, index)) || narrowed.contains_key(&(block.id, index))
            });
            if !affected {
                continue;
            }
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !removed.contains(&(block.id, *index)))
                .map(|(index, statement)| {
                    narrowed
                        .get(&(block.id, index))
                        .cloned()
                        .unwrap_or_else(|| statement.clone())
                })
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }
        SemanticReachability::keep_reachable(&method, &rewritten)
    }

    /// C# `ReachedTouch`（5190–5269）。
    fn reached_touch(
        blocks: &IndexMap<i32, &SemanticBlock>,
        start_block: i32,
        start_index: usize,
        slots: HashSet<(i32, i64)>,
        touches: &IndexMap<(i32, usize), HashSet<(i32, i64)>>,
        escapes: &IndexMap<(i32, usize), Vec<(i32, i64)>>,
        _assignments: &Definitions,
        pointer_size: i64,
    ) -> Option<(i32, usize)> {
        fn visit(
            pending: &mut Vec<(i32, usize, HashSet<(i32, i64)>)>,
            explored: &mut IndexMap<i32, HashSet<(i32, i64)>>,
            successor: i32,
            live: HashSet<(i32, i64)>,
        ) {
            if live.is_empty() {
                return;
            }
            let had = explored.entry(successor).or_default();
            if live.is_subset(had) {
                return;
            }
            had.extend(live.iter().copied());
            pending.push((successor, 0, live));
        }
        let mut pending: Vec<(i32, usize, HashSet<(i32, i64)>)> =
            vec![(start_block, start_index + 1, slots)];
        let mut explored: IndexMap<i32, HashSet<(i32, i64)>> = IndexMap::new();
        while let Some((block_id, start_at, entry)) = pending.pop() {
            let Some(block) = blocks.get(&block_id) else {
                continue;
            };
            let mut live = entry.clone();
            let mut index = start_at;
            while index < block.statements.len() && !live.is_empty() {
                let statement = &block.statements[index];
                let key = (block_id, index);
                let touched_hit = touches
                    .get(&key)
                    .is_some_and(|touched| touched.iter().any(|slot| live.contains(slot)));
                let escaped_hit = escapes.get(&key).is_some_and(|escaped| {
                    live.iter().any(|slot| {
                        escaped
                            .iter()
                            .any(|address| address.0 == slot.0 && slot.1 >= address.1)
                    })
                });
                if touched_hit || escaped_hit {
                    return Some(key);
                }
                if let SemanticStatementKind::StoreIntrinsic {
                    name, access_width, ..
                } = &statement.kind
                    && matches!(name.as_ref(), "store.unknown" | "store.compound")
                    && (name.as_ref() == "store.compound" || (*access_width as i64) >= pointer_size)
                {
                    let killed: Vec<(i32, i64)> =
                        Self::enumerate_arg_stores(statement, pointer_size)
                            .into_iter()
                            .map(|slot| (slot.0, slot.1))
                            .filter(|slot| live.contains(slot))
                            .collect();
                    if !killed.is_empty() {
                        for slot in &killed {
                            live.remove(slot);
                        }
                    }
                }
                index += 1;
            }
            for successor in SemanticReachability::statement_successors(block) {
                visit(&mut pending, &mut explored, successor, live.clone());
            }
            if !block.exception_successors.is_empty() {
                for successor in block.exception_successors.iter().copied() {
                    visit(&mut pending, &mut explored, successor, entry.clone());
                }
            }
        }
        None
    }

    /// C# `TryContiguousStoreRun`（5276–5306）。
    fn try_contiguous_store_run(
        base_id: i32,
        stores: &IndexMap<(i32, i64), SemanticExpression>,
        pointer_size: i64,
    ) -> Vec<SemanticExpression> {
        if stores.contains_key(&(base_id, 0)) {
            return Vec::new();
        }
        let mut offsets: Vec<i64> = stores
            .keys()
            .filter(|key| key.0 == base_id && Self::is_pointer_aligned(key.1, pointer_size))
            .map(|key| key.1)
            .collect();
        offsets.sort_unstable();
        offsets.dedup();
        if offsets.is_empty() {
            return Vec::new();
        }
        for index in 1..offsets.len() {
            if offsets[index] != offsets[index - 1] + pointer_size {
                return Vec::new();
            }
        }
        Self::try_sequential_slots(base_id, offsets[0], stores, pointer_size)
    }

    /// C# `StoresVisibleTo`（5312–5322）。
    fn stores_visible_to<'a>(
        arg_stores: &'a ArgArrayStores,
        call: &Arc<SemanticExpression>,
    ) -> &'a IndexMap<(i32, i64), SemanticExpression> {
        Self::visible_entry(arg_stores, call).unwrap_or(&arg_stores.by_address)
    }

    /// C# `Visible` 表的按值查找（引用相等近似，见 `ArgArrayStores` 处 NOTE）。
    fn visible_entry<'a>(
        arg_stores: &'a ArgArrayStores,
        call: &Arc<SemanticExpression>,
    ) -> Option<&'a IndexMap<(i32, i64), SemanticExpression>> {
        arg_stores
            .visible
            .iter()
            .find(|(site, _)| **site == **call)
            .map(|(_, stores)| stores)
    }

    /// C# `TrySequentialSlots`（5324–5343）。
    fn try_sequential_slots(
        base_id: i32,
        start: i64,
        stores: &IndexMap<(i32, i64), SemanticExpression>,
        pointer_size: i64,
    ) -> Vec<SemanticExpression> {
        let mut builder: Vec<SemanticExpression> = Vec::new();
        for slot in 0..64 {
            match stores.get(&(base_id, start + slot * pointer_size)) {
                Some(value) => builder.push(value.clone()),
                None => break,
            }
        }
        builder
    }

    /// C# `UnwrapArgSlots`（5345–5363）。
    fn unwrap_arg_slots(
        values: &[SemanticExpression],
        assignments: &Definitions,
        stores: &IndexMap<(i32, i64), SemanticExpression>,
        fallback: Option<&IndexMap<(i32, i64), SemanticExpression>>,
    ) -> Vec<SemanticExpression> {
        if values.is_empty() {
            return Vec::new();
        }
        values
            .iter()
            .map(|value| Self::unwrap_stored_frame_arg(value, assignments, stores, fallback))
            .collect()
    }

    /// C# `TryMetadataMethod`（3179–3293）的实例投影（写 `t_exactMethod`）。
    fn try_metadata_method(
        &mut self,
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
        dispatch_resolver: Option<&dyn IVirtualDispatchResolver>,
        lookup: Option<&dyn IStaticFieldLookup>,
        dispatch_objects: Option<&HashSet<i32>>,
    ) -> Option<(String, Option<TypeKey>, CallDispatch)> {
        MethodInfoCallFolding::try_metadata_method_core(
            expression,
            assignments,
            dispatch_resolver,
            lookup,
            dispatch_objects,
            &mut self.exact_method,
        )
    }

    /// C# `TryFindMethodInfoAt`（3077–3113）。
    fn try_find_method_info_at(
        &mut self,
        arguments: &[SemanticExpression],
        index: usize,
        assignments: &Definitions,
        dispatch_resolver: Option<&dyn IVirtualDispatchResolver>,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> Option<(
        String,
        Option<TypeKey>,
        CallDispatch,
        Option<DispatchMethodInfo>,
    )> {
        self.exact_method = None;
        let dispatch_objects =
            MethodInfoCallFolding::dispatch_objects(arguments, index, assignments);
        let expression = Arc::new(arguments[index].clone());
        match self.try_metadata_method(
            &expression,
            assignments,
            dispatch_resolver,
            lookup,
            Some(&dispatch_objects),
        ) {
            Some((name, method_type_argument, dispatch)) => {
                let exact = self.exact_method.take();
                Some((name, method_type_argument, dispatch, exact))
            }
            None => {
                self.exact_method = None;
                None
            }
        }
    }

    /// C# `TryFindMethodInfo`（3116–3151）：从最右侧起找第一个能认出的 MethodInfo。
    fn try_find_method_info(
        &mut self,
        arguments: &[SemanticExpression],
        assignments: &Definitions,
        dispatch_resolver: Option<&dyn IVirtualDispatchResolver>,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> Option<(
        usize,
        String,
        Option<TypeKey>,
        CallDispatch,
        Option<DispatchMethodInfo>,
    )> {
        for index in (0..arguments.len()).rev() {
            if let Some((usage_name, method_type_argument, dispatch, exact)) = self
                .try_find_method_info_at(arguments, index, assignments, dispatch_resolver, lookup)
            {
                return Some((index, usage_name, method_type_argument, dispatch, exact));
            }
        }
        None
    }

    /// C# `TryPlanInvoker`（3499–3762）。
    /// NOTE(port): `IL2CPP_TRACE_INVOKER` 环境变量诊断输出未移植（纯诊断）；
    /// `resolver as IVirtualDispatchResolver` 走 `dispatch_resolver` 槽
    /// （既有入口下恒 `None`，vtable/接口槽臂不触发）。
    #[allow(clippy::too_many_arguments)]
    fn try_plan_invoker(
        &mut self,
        call: &Arc<SemanticExpression>,
        assignments: &Definitions,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IStaticFieldLookup>,
        arg_stores: &ArgArrayStores,
    ) -> Option<PlannedCall> {
        let (protocol_call_arc, protocol_registers) =
            MethodInfoCallFolding::protocol_call_with_registers(call, assignments);
        let stripped = MethodInfoCallFolding::try_strip_invoker_target(
            &protocol_call_arc,
            assignments,
            lookup,
        );
        let stripped_target = stripped.is_some();
        let arguments: Vec<SemanticExpression> = match &stripped {
            Some(protocol) => protocol.iter().cloned().collect(),
            None => match &protocol_call_arc.kind {
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                    arguments.iter().cloned().collect()
                }
                _ => return None,
            },
        };
        let call_name = match &call.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.to_string(),
            _ => return None,
        };

        let pointer_is_method = stripped_target
            && arguments.len() >= 5
            && SemanticDefinitions::structurally_equal(
                &Arc::new(arguments[0].clone()),
                &Arc::new(arguments[1].clone()),
            );
        let operand_registers: Option<Arc<[Arc<str>]>> = match &protocol_registers {
            Some(registers) if registers.len() >= arguments.len() => {
                Some(Arc::from(registers[..arguments.len()].to_vec()))
            }
            _ => None,
        };

        let dispatch_resolver = self.dispatch_resolver.clone();
        let vtable_slot = if stripped_target
            && arguments.len() >= 5
            && dispatch_resolver.is_some()
            && self
                .try_find_method_info(
                    &arguments,
                    assignments,
                    dispatch_resolver.as_deref(),
                    lookup,
                )
                .is_none()
        {
            let resolver_ref = dispatch_resolver.as_deref().expect("checked above");
            Self::try_invoker_operands(
                &arguments,
                operand_registers.as_deref(),
                1,
                lookup,
                stripped_target,
                false,
                false,
            )
            .and_then(|(receiver, _, _)| {
                let receiver_arc = Arc::new(receiver.clone());
                let method_info_arc = Arc::new(arguments[1].clone());
                VirtualDispatchFolding::vtable_slot_method_full(
                    &method_info_arc,
                    &receiver_arc,
                    &self.declaring,
                    assignments,
                    resolver_ref,
                )
                .or_else(|| {
                    VirtualDispatchFolding::vtable_slot_method_merged_full(
                        &method_info_arc,
                        &receiver_arc,
                        &self.declaring,
                        assignments,
                        &arg_stores.all_definitions,
                        resolver_ref,
                    )
                })
            })
        } else {
            None
        };

        let mut pinned: Option<Vec<DispatchMethodInfo>> = None;
        let (mut method_index, usage_name, method_type_argument, dispatch): (
            usize,
            String,
            Option<TypeKey>,
            CallDispatch,
        );
        if let Some(slot_method) = vtable_slot {
            usage_name = format!("vtable:{}", slot_method.method);
            pinned = Some(vec![slot_method]);
            method_index = 1;
            method_type_argument = None;
            dispatch = CallDispatch::Virtual;
        } else {
            let interface_slot = if stripped_target
                && arguments.len() >= 5
                && dispatch_resolver.is_some()
                && self
                    .try_find_method_info(
                        &arguments,
                        assignments,
                        dispatch_resolver.as_deref(),
                        lookup,
                    )
                    .is_none()
            {
                let resolver_ref = dispatch_resolver.as_deref().expect("checked above");
                Self::try_invoker_operands(
                    &arguments,
                    operand_registers.as_deref(),
                    1,
                    lookup,
                    stripped_target,
                    false,
                    false,
                )
                .and_then(|(receiver, _, _)| {
                    VirtualDispatchFolding::interface_slot_method_full(
                        &Arc::new(arguments[1].clone()),
                        &Arc::new(receiver.clone()),
                        &self.declaring,
                        assignments,
                        resolver_ref,
                    )
                })
            } else {
                None
            };
            if let Some(slot_method) = interface_slot {
                usage_name = format!("interface:{}", slot_method.method);
                pinned = Some(vec![slot_method]);
                method_index = 1;
                method_type_argument = None;
                dispatch = CallDispatch::Interface;
            } else {
                if arguments.len() < 4 {
                    return None;
                }
                let found = self.try_find_method_info(
                    &arguments,
                    assignments,
                    dispatch_resolver.as_deref(),
                    lookup,
                )?;
                method_index = found.0;
                usage_name = found.1;
                method_type_argument = found.2;
                dispatch = found.3;
            }
        }

        // NOTE(port): `Operation` 判据无字段，按名字降级（原始 codegen 名与 `il2cpp.` 规范名）。
        let is_constrained_call = call_name == "il2cpp_codegen_runtime_constrained_call"
            || call_name == "il2cpp.constrained_call"
            || Self::is_constrained_method(&arguments[method_index], assignments);
        let is_delegate_invoke_helper = call_name.starts_with("il2cpp_codegen_delegate_invoke_")
            || call_name == "il2cpp.delegate_invoke";

        if pointer_is_method && method_index == 0 {
            method_index = 1;
        }
        if usage_name.contains("b__") || method_index > 2 {
            return None;
        }
        if method_index == 1
            && !pointer_is_method
            && matches!(
                arguments[0].ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. }
            )
            && !is_constrained_call
            && !is_delegate_invoke_helper
        {
            return None;
        }
        let (obj, args_ptr, ret) = Self::try_invoker_operands(
            &arguments,
            operand_registers.as_deref(),
            method_index,
            lookup,
            stripped_target,
            is_constrained_call,
            is_delegate_invoke_helper,
        )?;

        let args_ptr_arc = Arc::new(args_ptr.clone());
        // NOTE(compile-fix): sequential lets instead of an `||` chain mixing
        // two `&mut self` calls (the second inside an `is_some_and` closure) —
        // same short-circuit order, each mutable borrow ends before the next.
        let args_is_metadata = self
            .try_metadata_method(&args_ptr_arc, assignments, None, None, None)
            .is_some();
        let ret_is_metadata = !args_is_metadata
            && ret.as_ref().is_some_and(|ret_expr| {
                self.try_metadata_method(&Arc::new(ret_expr.clone()), assignments, None, None, None)
                    .is_some()
            });
        if args_is_metadata
            || ret_is_metadata
            || Self::is_float_like(&obj)
            || Self::is_float_like(&args_ptr)
            || ret
                .as_ref()
                .is_some_and(|ret_expr| Self::is_float_like(ret_expr))
            || Self::is_metadata_usage(&obj)
        {
            return None;
        }

        let (raw_unwrapped, arg_slots, arg_pointers) =
            Self::read_arg_array(&args_ptr_arc, call, assignments, arg_stores);
        let mut raw = raw_unwrapped;
        if raw.is_empty() && Self::is_scalar_forwarded_arg(&args_ptr_arc, assignments) {
            raw = vec![args_ptr.clone()];
        }

        if is_constrained_call {
            let constrained_type =
                Self::constrained_receiver_type(&arguments[0], assignments, &call.evidence);
            let receiver = Self::build_constrained_receiver(
                &obj,
                &constrained_type,
                assignments,
                &call.evidence,
            );
            let mut user_with_receiver: Vec<SemanticExpression> = vec![receiver];
            user_with_receiver.extend(raw.iter().cloned());
            let mut planned = self.try_bind(
                &usage_name,
                &user_with_receiver,
                assignments,
                resolver,
                abi,
                &call.evidence,
                method_type_argument.as_ref(),
                true,
                false,
                false,
                None,
                None,
                -1,
            )?;
            planned.dispatch = CallDispatch::Virtual;
            planned.structure_return = ret.clone().map(Arc::new);
            planned.consumed_arg_slots = arg_slots;
            planned.invoker_result = ret.is_some();
            return Some(planned);
        }

        let usage_instance = Self::usage_instance_of(&arguments, &usage_name, assignments);
        let mut used_every_slot: bool;
        let mut planned: PlannedCall;
        if usage_name.contains("[0x") || pinned.is_some() {
            // 方法定死了：args[] 就是按形参顺序排的那几格，从全长往短试前缀。
            let mut length = raw.len() as i32;
            let mut found: Option<PlannedCall> = None;
            while length >= 0 {
                if let Some(bound) = self.try_bind_invoker_users(
                    &usage_name,
                    &obj,
                    &raw[..length as usize],
                    assignments,
                    resolver,
                    abi,
                    &call.evidence,
                    usage_instance.as_ref(),
                    pinned.as_deref(),
                ) {
                    found = Some(bound);
                    break;
                }
                length -= 1;
            }
            let bound = found?;
            used_every_slot = length as usize == raw.len()
                || Self::is_shared_return_slot(
                    &raw,
                    &raw[..length as usize],
                    ret.as_ref(),
                    &bound,
                    assignments,
                );
            planned = bound;
        } else {
            let user: Vec<SemanticExpression> = match &ret {
                Some(returned) => Self::without_overlapping_slot(&raw, returned, assignments),
                None => raw.clone(),
            };
            used_every_slot = user.len() == raw.len();
            let bound = self.try_bind_invoker_users(
                &usage_name,
                &obj,
                &user,
                assignments,
                resolver,
                abi,
                &call.evidence,
                usage_instance.as_ref(),
                pinned.as_deref(),
            );
            match bound {
                Some(bound) => {
                    if !used_every_slot
                        && Self::is_shared_return_slot(
                            &raw,
                            &user,
                            ret.as_ref(),
                            &bound,
                            assignments,
                        )
                    {
                        used_every_slot = true;
                    }
                    planned = bound;
                }
                None => {
                    if user.len() == raw.len() {
                        return None;
                    }
                    planned = self.try_bind_invoker_users(
                        &usage_name,
                        &obj,
                        &raw,
                        assignments,
                        resolver,
                        abi,
                        &call.evidence,
                        usage_instance.as_ref(),
                        pinned.as_deref(),
                    )?;
                }
            }
        }

        planned.dispatch = if matches!(&arguments[0].kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.type:"))
        {
            CallDispatch::Virtual
        } else if dispatch != CallDispatch::Direct {
            dispatch
        } else if planned.dispatch == CallDispatch::Direct {
            CallDispatch::Recovered
        } else {
            planned.dispatch
        };
        if let Some(argument) = &method_type_argument {
            planned.method.generic_arguments = Arc::from([argument.clone()]);
        }
        if let Some(ret_ptr) = &ret {
            planned.structure_return = Some(Arc::new(ret_ptr.clone()));
            planned.invoker_result = true;
        }
        if used_every_slot {
            planned.consumed_arg_slots = arg_slots.clone();
        }
        planned = Self::with_by_ref_pointers(planned, &raw, &arg_pointers);
        Some(planned)
    }

    /// C# `WithByRefPointers`（3770–3801）。
    /// NOTE(port): 按引用对格子 C# 用引用相等，Rust 侧按结构相等近似。
    fn with_by_ref_pointers(
        mut planned: PlannedCall,
        unwrapped: &[SemanticExpression],
        pointers: &[SemanticExpression],
    ) -> PlannedCall {
        if planned.parameter_types.is_empty()
            || pointers.is_empty()
            || pointers.len() != unwrapped.len()
            || !planned
                .parameter_types
                .iter()
                .any(|ty| matches!(ty, TypeConstraint::ManagedByRef { .. }))
        {
            return planned;
        }
        let mut arguments: Vec<SemanticExpression> = planned.arguments.to_vec();
        let limit = arguments.len().min(planned.parameter_types.len());
        for index in 0..limit {
            if !matches!(
                planned.parameter_types[index],
                TypeConstraint::ManagedByRef { .. }
            ) {
                continue;
            }
            let slot = if index < unwrapped.len() && unwrapped[index] == arguments[index] {
                Some(index)
            } else {
                unwrapped
                    .iter()
                    .position(|value| *value == arguments[index])
            };
            if let Some(slot) = slot {
                arguments[index] = pointers[slot].clone();
            }
        }
        planned.arguments = Arc::from(arguments);
        planned
    }

    /// C# `TryInvokerOperands`（4162–4299）。
    fn try_invoker_operands(
        arguments: &[SemanticExpression],
        registers: Option<&[Arc<str>]>,
        method_index: usize,
        lookup: Option<&dyn IStaticFieldLookup>,
        stripped_target: bool,
        is_constrained: bool,
        is_delegate_invoke: bool,
    ) -> Option<(
        SemanticExpression,
        SemanticExpression,
        Option<SemanticExpression>,
    )> {
        fn register_index(registers: Option<&[Arc<str>]>, name: &str) -> Option<usize> {
            registers.and_then(|regs| regs.iter().position(|reg| reg.as_ref() == name))
        }
        let has_return = lookup
            .and_then(|l| l.method_info_invoker_has_return_pointer())
            .unwrap_or_else(|| {
                lookup
                    .map(|l| {
                        l.method_info_virtual_method_pointer_displacement()
                            .is_some()
                    })
                    .unwrap_or(true)
                    || (stripped_target && arguments.len() >= 5)
            });

        if is_constrained {
            if let (Some(obj_at), Some(args_at)) = (
                register_index(registers, "x3"),
                register_index(registers, "x4"),
            ) {
                let ret = register_index(registers, "x5").map(|at| arguments[at].clone());
                return Some((arguments[obj_at].clone(), arguments[args_at].clone(), ret));
            }
            if arguments.len() >= method_index + 5 {
                return Some((
                    arguments[method_index + 2].clone(),
                    arguments[method_index + 3].clone(),
                    Some(arguments[method_index + 4].clone()),
                ));
            }
            if arguments.len() == method_index + 4 {
                return Some((
                    arguments[method_index + 2].clone(),
                    arguments[method_index + 3].clone(),
                    None,
                ));
            }
            return None;
        }

        if is_delegate_invoke {
            if let (Some(obj_at), Some(args_at)) = (
                register_index(registers, "x2"),
                register_index(registers, "x3"),
            ) {
                let ret = register_index(registers, "x4").map(|at| arguments[at].clone());
                return Some((arguments[obj_at].clone(), arguments[args_at].clone(), ret));
            }
            if arguments.len() >= method_index + 4 {
                return Some((
                    arguments[method_index + 1].clone(),
                    arguments[method_index + 2].clone(),
                    Some(arguments[method_index + 3].clone()),
                ));
            }
            if arguments.len() == method_index + 3 {
                return Some((
                    arguments[method_index + 1].clone(),
                    arguments[method_index + 2].clone(),
                    None,
                ));
            }
            return None;
        }

        if stripped_target
            && has_return
            && method_index == 1
            && let (Some(obj_at), Some(args_at), Some(ret_at)) = (
                register_index(registers, "x2"),
                register_index(registers, "x3"),
                register_index(registers, "x4"),
            )
        {
            return Some((
                arguments[obj_at].clone(),
                arguments[args_at].clone(),
                Some(arguments[ret_at].clone()),
            ));
        }

        if has_return && arguments.len() >= method_index + 4 && method_index + 2 < arguments.len() {
            let len = arguments.len();
            return Some((
                arguments[len - 3].clone(),
                arguments[len - 2].clone(),
                Some(arguments[len - 1].clone()),
            ));
        }
        if !has_return && arguments.len() >= method_index + 3 && method_index + 1 < arguments.len()
        {
            let len = arguments.len();
            return Some((arguments[len - 2].clone(), arguments[len - 1].clone(), None));
        }
        if lookup.is_none() && arguments.len() >= 4 && method_index + 1 < arguments.len() {
            let len = arguments.len();
            return Some((arguments[len - 2].clone(), arguments[len - 1].clone(), None));
        }
        None
    }

    /// C# `TryBindInvokerUsers`（3827–3852）。
    #[allow(clippy::too_many_arguments)]
    fn try_bind_invoker_users(
        &self,
        usage_name: &str,
        obj: &SemanticExpression,
        user: &[SemanticExpression],
        assignments: &Definitions,
        resolver: Option<&dyn INamedMethodResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
        evidence: &khymics_core::evidence::EvidenceSet,
        usage_instance: Option<&MethodKey>,
        pinned: Option<&[DispatchMethodInfo]>,
    ) -> Option<PlannedCall> {
        if Self::is_invoker_null_object(obj) {
            return self.try_bind(
                usage_name,
                user,
                assignments,
                resolver,
                abi,
                evidence,
                None,
                false,
                false,
                false,
                usage_instance,
                pinned,
                -1,
            );
        }
        let mut instance_prefix: Vec<SemanticExpression> = vec![obj.clone()];
        instance_prefix.extend(user.iter().cloned());
        self.try_bind(
            usage_name,
            &instance_prefix,
            assignments,
            resolver,
            abi,
            evidence,
            None,
            false,
            false,
            true,
            usage_instance,
            pinned,
            -1,
        )
        .or_else(|| {
            self.try_bind(
                usage_name,
                user,
                assignments,
                resolver,
                abi,
                evidence,
                None,
                false,
                true,
                false,
                usage_instance,
                pinned,
                -1,
            )
        })
    }

    /// C# `IsInvokerNullObject`（3857–3859）。
    fn is_invoker_null_object(obj: &SemanticExpression) -> bool {
        matches!(
            &obj.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(obj) == Some(0)
    }

    /// C# `IsSharedReturnSlot`（4010–4022）。
    fn is_shared_return_slot(
        raw: &[SemanticExpression],
        bound: &[SemanticExpression],
        ret: Option<&SemanticExpression>,
        planned: &PlannedCall,
        assignments: &Definitions,
    ) -> bool {
        let Some(ret_expr) = ret else {
            return false;
        };
        !raw.is_empty()
            && bound.len() == raw.len() - 1
            && Self::same_stored(&raw[raw.len() - 1], ret_expr, assignments)
            && planned.return_type.as_ref().is_some_and(|returned| {
                !Self::is_void(returned) && IndirectResultAbi::may_return_indirectly(Some(returned))
            })
    }

    /// C# `WithoutOverlappingSlot`（4024–4036）。
    fn without_overlapping_slot(
        values: &[SemanticExpression],
        ret: &SemanticExpression,
        assignments: &Definitions,
    ) -> Vec<SemanticExpression> {
        if values.is_empty() {
            return Vec::new();
        }
        let kept: Vec<SemanticExpression> = values
            .iter()
            .filter(|value| !Self::same_stored(value, ret, assignments))
            .cloned()
            .collect();
        if kept.len() == values.len() {
            values.to_vec()
        } else {
            kept
        }
    }

    /// C# `IsFloatLike`（5663–5665）。
    fn is_float_like(expression: &SemanticExpression) -> bool {
        matches!(expression.ty, TypeConstraint::Float { .. })
            || matches!(
                &expression.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::F32(_) | ConstValue::F64(_),
                    ..
                }
            )
    }
}
