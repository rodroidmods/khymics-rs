//! Port of `Khymics.Decompiler/Semantics/DelegateInvokeFolding.cs` (1,766 lines).
//!
//! 把委托 `Invoke` 内联调用折回一次方法调用：`call.indirect` 主折叠（`TryFold`）、
//! 外联委托助手（`TryFoldDelegateInvokeHelper`）、未定型 Delegate 调用补全
//! （`TryRefineDelegateCall`），以及 AAPCS64 寄存器绑定 / FGS 泛型委托绑定。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::disasm::call_abi;
use khymics_frontend::disasm::aapcs64_models::{
    Aapcs64HiddenArgumentKind, Aapcs64LocationKind, Aapcs64MethodSignature, Aapcs64Parameter,
    Aapcs64Type, Aapcs64TypeKind,
};

use super::delegate_constructor::DelegateConstructor;
use super::delegate_types::{DelegateTypes, IDelegateTypeLookup};
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_layout_helper::SemanticLayoutHelper;
use super::frame_addresses::FrameAddresses;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::hfa_value_packing::HfaValuePacking;
use super::integer_aggregate_argument_packing::IntegerAggregateArgumentPacking;
use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::register_lanes::RegisterLanes;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    DelegateInvokeFacts, IDelegateSignatureLookup, IInstanceFieldLookup,
    IVirtualDispatchResolver,
};
use super::stack_argument_binding::{OutgoingArea, OutgoingCell, StackArgumentBinding};
use super::virtual_dispatch_folding::VirtualDispatchFolding;

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;

#[derive(Clone, Debug)]
pub struct DelegateInvokeFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 委托 `Invoke` 折叠（`handler?.Invoke(arg)`）。
pub struct DelegateInvokeFolding;

impl DelegateInvokeFolding {
    pub fn apply(
        method: SemanticMethod,
        resolver: Option<&dyn IVirtualDispatchResolver>,
        signatures: Option<&dyn IDelegateSignatureLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> DelegateInvokeFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::DELEGATE) {
            return DelegateInvokeFoldingResult {
                method,
                folded: 0,
            };
        }
        // C# `Apply` 入口门：无 delegate layout 直接返回。
        let Some(layout) = resolver.and_then(|r| r.delegate_layout()) else {
            return DelegateInvokeFoldingResult { method, folded: 0 };
        };
        let method = Self::split_tail_merged_delegate_indirect_blocks(method, layout);
        let reachable = SemanticReachability::assignment_reachable(&method);
        let definitions = SemanticDefinitions::collect_reachable(&method, Some(&reachable));
        let constructor = if method.method.name.as_ref() == ".ctor" {
            fields.and_then(|fields| {
                let runtime = fields.runtime_delegate_lookup()?;
                DelegateConstructor::try_bind(
                    &method,
                    runtime,
                    fields,
                    &definitions,
                    Some(layout),
                )
            })
        } else {
            None
        };
        let all_definitions = Self::all_definitions(&method);
        let register_definitions = VirtualDispatchFolding::collect_register_definitions(&method);
        let by_parameter = Self::delegate_types_by_parameter(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0i32;
        let mut outgoing: Option<OutgoingArea> = None;

        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                if let Some((replacement, nested_folded)) = Self::rewrite_statement(
                    statement,
                    &method,
                    block,
                    index,
                    &reachable,
                    &definitions,
                    &all_definitions,
                    &register_definitions,
                    layout,
                    constructor.as_ref(),
                    signatures,
                    fields,
                    &by_parameter,
                    &mut outgoing,
                ) {
                    statements.push(replacement);
                    folded += nested_folded;
                    changed = true;
                    continue;
                }

                statements.push(statement.clone());
            }

            if changed {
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
            DelegateInvokeFoldingResult { method, folded: 0 }
        } else if rewritten.is_empty() {
            DelegateInvokeFoldingResult { method, folded }
        } else {
            let kept = SemanticReachability::keep_reachable(&method, &rewritten);
            DelegateInvokeFoldingResult {
                method: kept,
                folded,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite_statement(
        statement: &SemanticStatement,
        method: &SemanticMethod,
        block: &SemanticBlock,
        statement_index: usize,
        reachable: &indexmap::IndexSet<i32>,
        definitions: &Definitions,
        all_definitions: &IndexMap<i32, Vec<ExprRef>>,
        register_definitions: &IndexMap<i32, Vec<ExprRef>>,
        layout: DelegateInvokeFacts,
        constructor: Option<&DelegateConstructor<'_>>,
        signatures: Option<&dyn IDelegateSignatureLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
        by_parameter: &IndexMap<i32, TypeKey>,
        outgoing: &mut Option<OutgoingArea>,
    ) -> Option<(SemanticStatement, i32)> {
        let current_outgoing = std::cell::RefCell::new(outgoing.take());
        let count = std::cell::Cell::new(0i32);
        // 统一递归改写语句内所有嵌套的 call.indirect 与未定型 Delegate 调用（含 Binary / Unary / ConditionalBranch / Call 实参 / NewObject），
        // 避免遗漏 if (pred(x)) 或 1 + fn(x) 等内嵌委托调用。
        let mapped = SemanticExpressionRewrite::statement(
            statement,
            &|expression: ExprRef| {
                if let Some(constructor) = constructor
                    && let Some(rewritten) = constructor.rewrite(&expression)
                {
                    count.set(count.get() + 1);
                    return Arc::new(rewritten);
                }

                if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
                    && name.as_ref() == "call.indirect"
                {
                    let mut guard = current_outgoing.borrow_mut();
                    if let Some(folded) = Self::try_fold(
                        &expression,
                        method,
                        block,
                        statement_index,
                        reachable,
                        definitions,
                        all_definitions,
                        register_definitions,
                        layout,
                        signatures,
                        fields,
                        by_parameter,
                        &mut guard,
                    ) {
                        drop(guard);
                        count.set(count.get() + 1);
                        return folded;
                    }
                }

                // Unity 6000.6 外联委托调用助手：il2cpp_codegen_delegate_invoke_*(methodPtr, method, thisPtr, args, result)
                if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
                    && (name.as_ref() == "il2cpp.delegate_invoke"
                        || name.starts_with("il2cpp_codegen_delegate_invoke_"))
                    && let Some(helper) = Self::try_fold_delegate_invoke_helper(
                        &expression,
                        method,
                        block,
                        statement_index,
                        definitions,
                        signatures,
                        fields,
                        by_parameter,
                    )
                {
                    count.set(count.get() + 1);
                    return helper;
                }

                if let SemanticExpressionKind::Call {
                    dispatch: CallDispatch::Delegate,
                    ..
                } = &expression.kind
                    && let Some(refined) = Self::try_refine_delegate_call(
                        &expression,
                        method,
                        block,
                        statement_index,
                        reachable,
                        definitions,
                        signatures,
                        fields,
                        by_parameter,
                    )
                {
                    count.set(count.get() + 1);
                    return refined;
                }

                expression
            },
            false,
        );
        *outgoing = current_outgoing.into_inner();
        if count.get() == 0 {
            None
        } else {
            Some((mapped, count.get()))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_fold(
        call: &SemanticExpression,
        method: &SemanticMethod,
        block: &SemanticBlock,
        statement_index: usize,
        reachable: &indexmap::IndexSet<i32>,
        definitions: &Definitions,
        all_definitions: &IndexMap<i32, Vec<ExprRef>>,
        register_definitions: &IndexMap<i32, Vec<ExprRef>>,
        layout: DelegateInvokeFacts,
        signatures: Option<&dyn IDelegateSignatureLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
        by_parameter: &IndexMap<i32, TypeKey>,
        outgoing: &mut Option<OutgoingArea>,
    ) -> Option<ExprRef> {
        // blr invoke_impl(invoke_impl_this, userArgs…, method)
        // 目标寄存器常是 x8，lowering 必须把它从 sret 规则里豁免；即便目标仍
        // 没进实参表，invoke_impl_this + method 两格已经能定这次是委托 Invoke。
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            argument_registers,
            structure_return: call_structure_return,
            ..
        } = &call.kind
        else {
            return None;
        };
        if arguments.len() < 2 {
            return None;
        }

        let trace = Self::trace_delegate();
        if trace {
            let args_desc: Vec<String> = arguments
                .iter()
                .map(|a| match &a.kind {
                    SemanticExpressionKind::Local { id, .. } => id.to_string(),
                    _ => "expr".to_string(),
                })
                .collect();
            eprintln!(
                "[delegate] examine block={} idx={}/{} args=[{}]",
                block.id,
                statement_index,
                block.statements.len(),
                args_desc.join(",")
            );
        }

        let mut receiver: Option<SemanticExpression> = None;
        let mut seen: HashSet<i64> = HashSet::new();
        let mut method_register_index: i32 = -1;
        let mut user: Vec<ExprRef> = Vec::new();
        // 降层记下的各实参寄存器（与 call.Arguments 一一对应）：形参类型已知时按 AAPCS64 逐个形参取，见 BindByRegisters。
        let mut user_by_register: IndexMap<Arc<str>, ExprRef> = IndexMap::new();
        let registers: Option<&[Arc<str>]> =
            if !argument_registers.is_empty() && argument_registers.len() == arguments.len() {
                Some(argument_registers)
            } else {
                None
            };
        // 按定义式代进实参的访存（字段、元素、load.*）→ 装着它的局部，见 RelocalizeReads。
        let mut read_holders: Vec<(ExprRef, SemanticExpression)> = Vec::new();
        for (argument_index, argument) in arguments.iter().enumerate() {
            let argument_arc = Arc::new(argument.clone());
            let reached = SemanticDefinitions::reaching(
                &argument_arc,
                method,
                block,
                statement_index,
                Some(reachable),
            );
            let resolved = SemanticDefinitions::deref(&reached, definitions);
            let matched = Self::try_delegate_field_offset(
                &resolved,
                layout,
                fields,
                definitions,
            )
            .or_else(|| {
                Self::try_merged_delegate_field_offset(
                    &resolved,
                    layout,
                    definitions,
                    all_definitions,
                    fields,
                )
            });
            if trace {
                eprintln!(
                    "[delegate] arg {} matched={} layout(invThis={:?} method={} invImpl={} mPtr={:?})",
                    Self::describe_shape(&resolved, definitions),
                    matched
                        .as_ref()
                        .map(|(offset, _)| offset.to_string())
                        .unwrap_or_else(|| "no".to_string()),
                    layout.invoke_impl_this,
                    layout.method,
                    layout.invoke_impl,
                    layout.method_ptr
                );
                if let SemanticExpressionKind::Local { id: dbg_local_id, .. } = &argument.kind {
                    if !Arc::ptr_eq(&reached, &argument_arc) {
                        eprintln!(
                            "[delegate]   local {} reached {}",
                            dbg_local_id,
                            Self::describe_shape(&reached, definitions)
                        );
                    } else {
                        eprintln!(
                            "[delegate]   local {} NOT reached; inDefs={}",
                            dbg_local_id,
                            definitions.contains_key(dbg_local_id)
                        );
                        for dbg_block in &method.blocks {
                            for (dbg_index, dbg_statement) in
                                dbg_block.statements.iter().enumerate()
                            {
                                if let SemanticStatementKind::Assign { target, value } =
                                    &dbg_statement.kind
                                    && let SemanticExpressionKind::Local {
                                        id: dbg_target, ..
                                    } = &target.kind
                                    && dbg_target == dbg_local_id
                                {
                                    let dbg_detail = match &value.kind {
                                        SemanticExpressionKind::RuntimeIntrinsic {
                                            name,
                                            arguments,
                                            ..
                                        } => {
                                            let mut text = format!(
                                                "intrinsic:{} args={}",
                                                name,
                                                arguments.len()
                                            );
                                            if arguments.len() >= 2
                                                && let Some(dbg_const) =
                                                    Self::small_constant(&arguments[1])
                                            {
                                                text.push_str(&format!(" c1={dbg_const}"));
                                            }
                                            if name.as_ref() == "load.compound_part"
                                                && !arguments.is_empty()
                                            {
                                                let dbg_token = SemanticDefinitions::deref(
                                                    &Arc::new(arguments[0].clone()),
                                                    definitions,
                                                );
                                                text.push_str(&format!(
                                                    " a0={}",
                                                    Self::describe_shape(
                                                        &dbg_token,
                                                        definitions
                                                    )
                                                ));
                                            }
                                            text
                                        }
                                        SemanticExpressionKind::Local { id, .. } => {
                                            format!("local:{id}")
                                        }
                                        SemanticExpressionKind::Field { key, .. } => {
                                            format!("field:{}", key.name)
                                        }
                                        _ => "other".to_string(),
                                    };
                                    eprintln!(
                                        "[delegate]   def in block {}[{}] {}",
                                        dbg_block.id, dbg_index, dbg_detail
                                    );
                                    if let SemanticExpressionKind::RuntimeIntrinsic {
                                        name,
                                        arguments,
                                        ..
                                    } = &value.kind
                                        && name.as_ref() == "load.compound_part"
                                        && !arguments.is_empty()
                                    {
                                        let dbg_compound = SemanticDefinitions::deref(
                                            &Arc::new(arguments[0].clone()),
                                            definitions,
                                        );
                                        if let SemanticExpressionKind::RuntimeIntrinsic {
                                            name: compound_name,
                                            arguments: compound_args,
                                            ..
                                        } = &dbg_compound.kind
                                            && compound_name.as_ref() == "load.compound"
                                            && !compound_args.is_empty()
                                        {
                                            let dbg_base = SemanticDefinitions::deref(
                                                &Arc::new(compound_args[0].clone()),
                                                definitions,
                                            );
                                            if let SemanticExpressionKind::Local {
                                                id: base_id, ..
                                            } = &dbg_base.kind
                                            {
                                                if let Some(dbg_base_defs) =
                                                    all_definitions.get(base_id)
                                                {
                                                    for dbg_base_def in dbg_base_defs {
                                                        eprintln!(
                                                            "[delegate]     base {} := {}",
                                                            base_id,
                                                            Self::describe_shape(
                                                                dbg_base_def,
                                                                definitions
                                                            )
                                                        );
                                                    }
                                                } else {
                                                    eprintln!(
                                                        "[delegate]     base {} := (无定义)",
                                                        base_id
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if let Some((offset, from)) = matched {
                match &receiver {
                    None => receiver = Some(from),
                    Some(existing) => {
                        if !Self::same_delegate(existing, &from, definitions)
                            && !Self::same_delegate(
                                &SemanticDefinitions::reaching(
                                    &Arc::new(existing.clone()),
                                    method,
                                    block,
                                    statement_index,
                                    Some(reachable),
                                ),
                                &SemanticDefinitions::reaching(
                                    &Arc::new(from.clone()),
                                    method,
                                    block,
                                    statement_index,
                                    Some(reachable),
                                ),
                                definitions,
                            )
                        {
                            return None;
                        }
                    }
                }

                seen.insert(offset);
                if offset == layout.method
                    && let Some(registers) = registers
                    && let Some(m_reg_idx) =
                        Self::try_general_register_index(registers[argument_index].as_ref())
                {
                    method_register_index = m_reg_idx;
                }

                continue;
            }

            // 定义里有调用或分配（`x0 = object_new(T)` 之后还往 x0 写了字段）：内联会复制出第二次调用，
            // 原来那次和它的字段写都脱离了实参。定义里引用到多定义局部（如循环内被覆盖的寄存器 φ）时，
            // 把循环前算好的 callee-saved 局部内联到循环体内的调用点也会读到错误版本并保活死 φ。实参仍用原来的局部。
            let user_value: ExprRef = if !Arc::ptr_eq(&resolved, &argument_arc)
                && (Self::has_side_effects(&resolved)
                    || Self::references_multi_assigned_local(
                        &resolved,
                        all_definitions,
                        register_definitions,
                    ))
            {
                argument_arc.clone()
            } else {
                resolved.clone()
            };
            if !Arc::ptr_eq(&user_value, &argument_arc)
                && Self::reads_memory(&user_value)
                && let Some(holder) = Self::holding_local(&argument_arc, &reached, definitions)
            {
                if !read_holders
                    .iter()
                    .any(|(existing, _)| Arc::ptr_eq(existing, &user_value))
                {
                    read_holders.push((user_value.clone(), holder));
                }
            }

            user.push(user_value.clone());
            if let Some(registers) = registers {
                user_by_register
                    .entry(registers[argument_index].clone())
                    .or_insert(user_value);
            }
        }

        let has_code = layout
            .invoke_impl_this
            .is_some_and(|invoke_this| seen.contains(&invoke_this))
            || layout
                .method_ptr
                .is_some_and(|method_ptr| seen.contains(&method_ptr));
        // AAPCS64 只有 x0..x7 八个整数参数寄存器：x0 是 method_code、用户实参把 x1..x7 装满（或 NGRN==7 时 9–16B 结构体溢出留空 x7）时，
        // 最后那个 delegate->method 走栈，寄存器里看不到它。
        let method_on_stack = registers.is_some_and(|registers| {
            registers
                .iter()
                .any(|register| matches!(register.as_ref(), "x7" | "w7"))
                || (registers
                    .iter()
                    .any(|register| matches!(register.as_ref(), "x6" | "w6"))
                    && user.len() >= 6)
                || (call_abi::is_arm32()
                    && registers.iter().any(|register| {
                        matches!(
                            register.as_ref(),
                            "x0" | "w0" | "x1" | "w1" | "x2" | "w2" | "x3" | "w3"
                        )
                    }))
        });
        if receiver.is_none()
            || !has_code
            || (!seen.contains(&layout.method) && !method_on_stack)
            || (!seen.contains(&layout.invoke_impl)
                && !Self::looks_like_delegate_receiver(
                    receiver.as_ref().unwrap(),
                    definitions,
                ))
        {
            if trace {
                let receiver_desc = receiver
                    .as_ref()
                    .map(|r| Self::describe_shape(r, definitions))
                    .unwrap_or_else(|| "null".to_string());
                let seen_desc: Vec<String> = seen.iter().map(|v| v.to_string()).collect();
                eprintln!(
                    "[delegate] bail receiver={} hasCode={} seen=[{}] method={}",
                    receiver_desc,
                    has_code,
                    seen_desc.join(","),
                    layout.method
                );
            }

            return None;
        }
        let receiver = receiver.unwrap();
        let reached_receiver = SemanticDefinitions::reaching(
            &Arc::new(receiver.clone()),
            method,
            block,
            statement_index,
            Some(reachable),
        );
        let receiver_changed = !std::ptr::eq(reached_receiver.as_ref(), &receiver);
        let mut typed = Self::resolve_delegate_receiver_type(&receiver, definitions, by_parameter)
            .or_else(|| {
                if receiver_changed {
                    Self::resolve_delegate_receiver_type(
                        &reached_receiver,
                        definitions,
                        by_parameter,
                    )
                } else {
                    None
                }
            });
        if let Some(current) = &typed
            && current.namespace.as_ref() == "System"
            && matches!(current.name.as_ref(), "Delegate" | "MulticastDelegate")
            && receiver_changed
            && let Some(refined) = Self::resolve_delegate_receiver_type(
                &reached_receiver,
                definitions,
                by_parameter,
            )
            && !(refined.namespace.as_ref() == "System"
                && matches!(refined.name.as_ref(), "Delegate" | "MulticastDelegate"))
        {
            typed = Some(refined);
        }

        let mut user_arguments = Self::trim_to_delegate_arity(
            user,
            &receiver,
            definitions,
            typed.as_ref(),
        );
        // 自定义委托的形参个数在 metadata 的 Invoke 上（LeanTween 的 EaseTypeDelegate 没有形参）：多出来的是上一次调用留在
        // v0–v2 里的残值（`easeMethod(position, position.y, position.z)`）。常见委托名的表认不出它。
        if let Some(declared) = &typed
            && let Some(arity) = signatures.and_then(|signatures| signatures.invoke_arity(declared))
            && user_arguments.len() > arity.max(0) as usize
        {
            user_arguments.truncate(arity.max(0) as usize);
        }

        // 形参类型只在委托类型的 Invoke 上。有了它就按 AAPCS64 逐个形参取（寄存器、栈上的出参区），与按位置收到几个实参无关：
        // 寄存器放不下的形参在栈上，按位置收集的个数本来就比形参少（cd MMScaleShakeEvent 的 28 个形参只有 15 个在寄存器里）。
        // 绑不上时才按位置——个数对不上就不贴类型，那会把实参逐个错位定型。
        let mut parameter_types: Arc<[TypeConstraint]> = match &typed {
            Some(declaring) => signatures
                .map(|signatures| signatures.invoke_parameter_types(declaring))
                .unwrap_or_else(|| Arc::from(Vec::<TypeConstraint>::new())),
            None => Arc::from(Vec::<TypeConstraint>::new()),
        };
        if parameter_types.is_empty()
            && let Some(well_known) = &typed
        {
            parameter_types = Arc::from(Self::well_known_delegate_parameters(
                well_known,
                fields,
                &call.evidence,
            ));
        }

        let mut local_outgoing: Option<OutgoingArea> = outgoing.take();
        let core_lib = SemanticLayoutHelper::core_lib_assembly(method, fields);
        let pointer_size = SemanticLayoutHelper::resolve_pointer_size(method, fields);
        let declared_return = typed.as_ref().and_then(|returning| {
            Self::well_known_delegate_return(returning, fields, &core_lib, &call.evidence)
                .or_else(|| signatures.and_then(|signatures| signatures.invoke_return_type(returning)))
        });
        let mut fgs_structure_return: Option<ExprRef> = None;
        let mut is_fully_shared_delegate = false;
        let mut fgs_pointer_param_mask: u64 = 0;

        // Unity 6000.4 (md39) 等默认开启 Full Generic Sharing 时，泛型委托（Func<T, TResult> / Action<T> / Predicate<T> 等）
        // 的 invoke_impl 走 FGS 约定：开放 T 值类型参数按 void* 栈指针在 GPR 传入，开放返回值通过末尾紧邻 delegate->method
        // 之前的隐藏 il2cppRetVal 栈指针返回。必须先于常规 AAPCS64 绑定识别，避免丢弃 il2cppRetVal 或把浮点/值槽错位。
        let mut bound_via_fgs = false;
        if typed.as_ref().is_some_and(|ty| ty.is_constructed())
            && registers.is_some()
            && let Some(generic_delegate) = &typed
        {
            let mut fgs_args: Vec<ExprRef> = Vec::new();
            let mut fgs_return: Option<ExprRef> = None;
            let mut fgs_mask: u64 = 0;
            if Self::try_bind_fully_shared_generic_delegate(
                generic_delegate,
                &parameter_types,
                declared_return.as_ref(),
                &user_by_register,
                method_register_index,
                method_on_stack,
                fields,
                definitions,
                register_definitions,
                &call.evidence,
                &mut fgs_args,
                &mut fgs_return,
                &mut fgs_mask,
            ) {
                user_arguments = fgs_args;
                is_fully_shared_delegate = true;
                fgs_structure_return = fgs_return;
                fgs_pointer_param_mask = fgs_mask;
                bound_via_fgs = true;
            }
        }

        if !bound_via_fgs {
            if !parameter_types.is_empty() && registers.is_some() {
                let mut resolve = || -> Option<HashMap<i64, OutgoingCell>> {
                    let frame_cells = OutgoingArea::cells_before(
                        method,
                        block,
                        statement_index,
                        &mut local_outgoing,
                        false,
                    )
                    .map(|(cells, _why)| cells);
                    let (stack_definitions, body_sp) = match &local_outgoing {
                        Some(area) => (&area.definitions, area.body_sp),
                        None => (definitions, None),
                    };
                    let moved = StackArgumentBinding::moved_stack_pointer_cells(
                        block,
                        statement_index,
                        stack_definitions,
                        body_sp,
                    );
                    match moved {
                        Some(moved) if !moved.is_empty() => Some(moved),
                        _ => frame_cells,
                    }
                };
                if let Some(bound) = Self::bind_by_registers(
                    call,
                    &user_by_register,
                    &parameter_types,
                    fields,
                    definitions,
                    register_definitions,
                    pointer_size,
                    Some(&mut resolve),
                ) {
                    user_arguments = bound;
                } else if Self::has_mixed_register_classes(&parameter_types, fields) {
                    // 已知委托签名混合了浮点/HFA/多寄存器与通用寄存器形参、但按寄存器精确绑定失败时，
                    // 绝不能退回按 [GPR..., SIMD...] 原始位置顺序硬塞（会静默错位实参，如 Action<float, Matrix4x4>）。
                    *outgoing = local_outgoing;
                    return None;
                } else if parameter_types.len() != user_arguments.len()
                    && let Some(constructed) = &typed
                {
                    parameter_types = Arc::from(Self::well_known_delegate_parameters(
                        constructed,
                        fields,
                        &call.evidence,
                    ));
                }
            } else if parameter_types.len() != user_arguments.len()
                && let Some(constructed) = &typed
            {
                parameter_types = Arc::from(Self::well_known_delegate_parameters(
                    constructed,
                    fields,
                    &call.evidence,
                ));
            }
        }

        *outgoing = local_outgoing;

        user_arguments = Self::relocalize_reads(user_arguments, &read_holders);
        let return_type = match &declared_return {
            Some(declared) if Self::should_adopt_declared_return(&call.ty, declared) => {
                declared.clone()
            }
            _ => call.ty.clone(),
        };
        let final_parameter_types: Arc<[TypeConstraint]> =
            if parameter_types.len() == user_arguments.len() {
                parameter_types.clone()
            } else {
                Arc::from(Vec::<TypeConstraint>::new())
            };
        let structure_return = fgs_structure_return.or_else(|| call_structure_return.clone());
        let mut effective_receiver = receiver;
        if let Some(concrete) = &typed
            && !(concrete.namespace.as_ref() == "System"
                && matches!(concrete.name.as_ref(), "Delegate" | "MulticastDelegate"))
            && Self::type_key_of(&effective_receiver).is_some_and(|key| {
                key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Delegate" | "MulticastDelegate")
            })
        {
            effective_receiver = SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: Arc::new(effective_receiver),
                },
                ty: TypeConstraint::ManagedReference {
                    ty: Some(concrete.clone()),
                    evidence: call.evidence.clone(),
                },
                evidence: call.evidence.clone(),
            };
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: typed
                    .as_ref()
                    .map(|ty| MethodKey::new(ty.clone(), "Invoke")),
                display_name: Arc::from("Invoke"),
                receiver: Some(Arc::new(effective_receiver)),
                arguments: Arc::from(
                    user_arguments
                        .iter()
                        .map(|argument| (**argument).clone())
                        .collect::<Vec<_>>(),
                ),
                dispatch: CallDispatch::Delegate,
                parameter_types: final_parameter_types,
                structure_return,
                inlined_accessor: Default::default(),
                inlined_field: None,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: false,
                instance_value_return: None,
                usage_instance: None,
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: is_fully_shared_delegate,
                shared_generic_pointer_param_mask: fgs_pointer_param_mask,
            },
            ty: return_type,
            evidence: call.evidence.clone(),
        }))
    }

    fn trace_delegate() -> bool {
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *TRACE.get_or_init(|| {
            crate::cached_env!("IL2CPP_TRACE_DELEGATE") == Some("1")
        })
    }

    fn try_general_register_index(register: &str) -> Option<i32> {
        let bytes = register.as_bytes();
        if bytes.len() >= 2
            && (bytes[0] == b'x' || bytes[0] == b'w')
            && let Ok(parsed) = register[1..].parse::<i32>()
            && (0..=7).contains(&parsed)
        {
            return Some(parsed);
        }
        None
    }

    /// 识别 Unity 2022+/6000.4 (md39) 完整泛型共享（FGS）泛型委托调用。
    #[allow(clippy::too_many_arguments)]
    fn try_bind_fully_shared_generic_delegate(
        delegate_type: &TypeKey,
        parameter_types: &[TypeConstraint],
        declared_return: Option<&TypeConstraint>,
        user_by_register: &IndexMap<Arc<str>, ExprRef>,
        method_register_index: i32,
        method_on_stack: bool,
        fields: Option<&dyn IInstanceFieldLookup>,
        definitions: &Definitions,
        register_definitions: &IndexMap<i32, Vec<ExprRef>>,
        evidence: &EvidenceSet,
        bound_arguments: &mut Vec<ExprRef>,
        structure_return: &mut Option<ExprRef>,
        pointer_param_mask: &mut u64,
    ) -> bool {
        *structure_return = None;
        *pointer_param_mask = 0;

        let Some((open_param_mask, open_return_varies)) =
            Self::is_known_or_generic_delegate_open_layout(
                delegate_type,
                parameter_types.len(),
                fields,
            )
        else {
            return false;
        };

        // 在 FGS 委托调用约定里：x0 = target，每个用户参数若为开放 T（位在 openParamMask）则占 1 个 GPR（void*）；
        // 其余固定类型参数按正常 AAPCS64 分配。常见 BCL 泛型委托（Func/Action/Predicate/Comparison/Converter）全部形参均为开放 T。
        let mut gpr_slots: Vec<i32> = vec![0; parameter_types.len()];
        let mut simd_counts: Vec<i32> = vec![0; parameter_types.len()];
        let mut next_gpr: i32 = 1;
        let mut next_simd: i32 = 0;
        for i in 0..parameter_types.len() {
            if i < 64 && (open_param_mask & (1u64 << i)) != 0 {
                if next_gpr >= 8 {
                    return false;
                }

                gpr_slots[i] = next_gpr;
                next_gpr += 1;
                if Self::is_fgs_stack_buffered_value_type(&parameter_types[i], fields) {
                    *pointer_param_mask |= 1u64 << i;
                }
            } else if let Some(abi) = fields {
                let p_abi = abi.classify_parameter(&parameter_types[i]);
                if matches!(
                    p_abi.kind,
                    Aapcs64TypeKind::Float16
                        | Aapcs64TypeKind::Float32
                        | Aapcs64TypeKind::Float64
                ) || p_abi.is_homogeneous_aggregate()
                {
                    let count = if p_abi.is_homogeneous_aggregate() {
                        p_abi.homogeneous_element_count
                    } else {
                        1
                    };
                    if next_simd + count > 8 {
                        return false;
                    }

                    gpr_slots[i] = -(1 + next_simd);
                    simd_counts[i] = count;
                    next_simd += count;
                } else {
                    let count = if p_abi.kind == Aapcs64TypeKind::Aggregate
                        && p_abi.size > 8
                        && p_abi.size <= 16
                    {
                        2
                    } else {
                        1
                    };
                    if next_gpr + count > 8 {
                        return false;
                    }

                    gpr_slots[i] = next_gpr;
                    next_gpr += count;
                }
            } else {
                if next_gpr >= 8 {
                    return false;
                }

                gpr_slots[i] = next_gpr;
                next_gpr += 1;
            }
        }

        let has_non_void_open_return = open_return_varies
            && declared_return.is_some_and(|declared| {
                !matches!(
                    declared,
                    TypeConstraint::ManagedValue { ty, .. }
                        if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void"
                ) && !matches!(declared, TypeConstraint::ManagedByRef { .. })
            });

        // 1) 检查是否存在隐藏 il2cppRetVal：位于 x{nextGpr}，紧接着 delegate->method 在 x{nextGpr + 1}（或溢出上栈）。
        let mut has_shared_return_buffer = false;
        if has_non_void_open_return
            && next_gpr < 8
            && (method_register_index == next_gpr + 1 || (next_gpr == 7 && method_on_stack))
            && let Some(ret_expr) = Self::try_get_general_register(user_by_register, next_gpr)
            && Self::is_frame_address_candidate(ret_expr, definitions)
        {
            has_shared_return_buffer = true;
            *structure_return = Some(ret_expr.clone());
        }

        // 2) 检查是否存在按帧指针传入的值类型 FGS 参数（排除 >16B 常规按指针传副本的大结构体）。
        let mut has_buffered_value_param = false;
        let mut builder: Vec<ExprRef> = Vec::with_capacity(parameter_types.len());
        for i in 0..parameter_types.len() {
            if gpr_slots[i] < 0 {
                let simd_idx = -gpr_slots[i] - 1;
                let simd_count = simd_counts[i].max(1);
                if simd_count == 1 {
                    let key = format!("v{simd_idx}");
                    let Some(simd_expr) = user_by_register.get(key.as_str()) else {
                        return false;
                    };
                    builder.push(simd_expr.clone());
                    continue;
                }
                let mut simd_values: Vec<SemanticExpression> =
                    Vec::with_capacity(simd_count as usize);
                for lane in 0..simd_count {
                    let key = format!("v{}", simd_idx + lane);
                    let Some(lane_expr) = user_by_register.get(key.as_str()) else {
                        return false;
                    };
                    simd_values.push((**lane_expr).clone());
                }
                if let Some(abi) = fields {
                    let first_arc = Arc::new(simd_values[0].clone());
                    let single_lane = VirtualDispatchFolding::is_single_lane_register(
                        &first_arc,
                        definitions,
                        Some(register_definitions),
                    );
                    if !single_lane
                        && HfaValuePacking::is_packed_value_with_abi(
                            &simd_values[0],
                            &parameter_types[i],
                            Some(abi),
                        )
                    {
                        let packed = HfaValuePacking::try_insert_scalar_lanes(
                            &simd_values[0],
                            &simd_values,
                            &parameter_types[i],
                            Some(abi),
                            evidence,
                            false,
                        )
                        .unwrap_or_else(|| Arc::new(simd_values[0].clone()));
                        builder.push(packed);
                        continue;
                    }
                    if let Some(packed_hfa) = HfaValuePacking::try_pack_register_lanes(
                        &simd_values,
                        &parameter_types[i],
                        Some(abi),
                        evidence,
                        false,
                    ) {
                        builder.push(packed_hfa);
                        continue;
                    }
                    if single_lane
                        && HfaValuePacking::homogeneous_count(&parameter_types[i], Some(abi))
                            == simd_values.len() as i32
                        && simd_values.iter().all(|value| {
                            !matches!(value.kind, SemanticExpressionKind::Unknown { .. })
                        })
                    {
                        let elem = HfaValuePacking::element_type(
                            &parameter_types[i],
                            Some(abi),
                            evidence,
                        );
                        let parts: Vec<SemanticExpression> = simd_values
                            .iter()
                            .map(|value| {
                                (*HfaValuePacking::replace_placeholder(
                                    &Arc::new(value.clone()),
                                    &elem,
                                    evidence,
                                ))
                                .clone()
                            })
                            .collect();
                        if let Some(created) =
                            HfaValuePacking::create(&parameter_types[i], &parts, evidence)
                        {
                            builder.push(created);
                            continue;
                        }
                    }
                }
                return false;
            }

            let Some(gpr_expr) = Self::try_get_general_register(user_by_register, gpr_slots[i])
            else {
                return false;
            };

            if i < 64
                && (*pointer_param_mask & (1u64 << i)) != 0
                && !Self::is_large_non_hfa_struct(&parameter_types[i], fields)
                && Self::is_frame_address_candidate(gpr_expr, definitions)
            {
                has_buffered_value_param = true;
            }

            builder.push(gpr_expr.clone());
        }

        if !has_shared_return_buffer && !has_buffered_value_param {
            return false;
        }

        *bound_arguments = builder;
        true
    }

    fn try_get_general_register<'a>(
        user_by_register: &'a IndexMap<Arc<str>, ExprRef>,
        index: i32,
    ) -> Option<&'a ExprRef> {
        let x = format!("x{index}");
        if let Some(expression) = user_by_register.get(x.as_str()) {
            return Some(expression);
        }
        let w = format!("w{index}");
        user_by_register.get(w.as_str())
    }

    fn is_known_or_generic_delegate_open_layout(
        delegate_type: &TypeKey,
        parameter_count: usize,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<(u64, bool)> {
        let mut open_param_mask: u64 = 0;
        let mut open_return_varies = false;
        if !delegate_type.is_constructed() || parameter_count > 64 {
            return None;
        }

        let stem = PrintedGenericTypeKeys::strip_arity(&delegate_type.name);
        if delegate_type.namespace.as_ref() == "System" {
            if stem == "Func"
                && delegate_type.generic_arguments.len() == parameter_count + 1
            {
                for i in 0..parameter_count {
                    open_param_mask |= 1u64 << i;
                }

                return Some((open_param_mask, true));
            }

            if matches!(
                stem.as_str(),
                "Action" | "Predicate" | "Comparison" | "EventHandler" | "Converter"
            ) {
                for i in 0..parameter_count {
                    open_param_mask |= 1u64 << i;
                }

                open_return_varies = stem == "Converter";
                return Some((open_param_mask, open_return_varies));
            }
        }

        // 自定义泛型委托（如 DOGetter<T> / DOSetter<T> / MyTransform<TIn, TOut>）：查开放定义的 Invoke 签名判定开放形参位与开放返回值。
        if let Some(fields) = fields {
            let open_invoke = MethodKey::new(delegate_type.definition(), "Invoke");
            let open_params = fields.method_parameter_types_in_scope(&open_invoke);
            let open_ret = fields.method_return_type_in_scope(&open_invoke);
            if let Some(open_param_array) = open_params
                && open_param_array.len() == parameter_count
            {
                for i in 0..parameter_count {
                    if !matches!(open_param_array[i], TypeConstraint::ManagedByRef { .. })
                        && FullySharedGenericAbi::is_open_shared_return(&open_param_array[i])
                    {
                        open_param_mask |= 1u64 << i;
                    }
                }
            }

            if let Some(open_ret) = open_ret
                && FullySharedGenericAbi::is_open_shared_return(&open_ret)
            {
                open_return_varies = true;
            }

            if open_param_mask != 0 || open_return_varies {
                return Some((open_param_mask, open_return_varies));
            }
        }

        None
    }

    fn is_fgs_stack_buffered_value_type(
        ty: &TypeConstraint,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        match ty {
            TypeConstraint::Integer { .. }
            | TypeConstraint::Float { .. }
            | TypeConstraint::Enum { .. } => true,
            TypeConstraint::ManagedValue { ty: key, .. } => {
                !matches!(
                    fields.and_then(|fields| fields.is_value_type(key, None)),
                    Some(false)
                )
            }
            _ => false,
        }
    }

    fn give_up(why: &str) -> Option<Vec<ExprRef>> {
        if Self::trace_delegate() {
            eprintln!("[delegate] cannot bind with AAPCS64: {why}");
        }
        None
    }

    /// 形参类型已知时按 AAPCS64 逐个形参取寄存器：`invoke_impl(target, 形参…, method)` 里 target 占 x0，用户形参从 x1 / v0 起各按
    /// 各的类排，最后是隐藏的 method（与 `VirtualDispatchFolding` 按寄存器绑定虚调用实参是同一条规则）。
    #[allow(clippy::too_many_arguments)]
    fn bind_by_registers(
        call: &SemanticExpression,
        user_by_register: &IndexMap<Arc<str>, ExprRef>,
        parameter_types: &[TypeConstraint],
        fields: Option<&dyn IInstanceFieldLookup>,
        definitions: &Definitions,
        register_definitions: &IndexMap<i32, Vec<ExprRef>>,
        pointer_size: i32,
        mut stack: Option<&mut dyn FnMut() -> Option<HashMap<i64, OutgoingCell>>>,
    ) -> Option<Vec<ExprRef>> {
        let Some(abi) = fields else {
            return Self::give_up("形参类型说不清");
        };
        if parameter_types.iter().any(|ty| {
            matches!(
                ty,
                TypeConstraint::Unknown { .. }
                    | TypeConstraint::ManagedReference { ty: None, .. }
            )
        }) {
            return Self::give_up("形参类型说不清");
        }

        let mut by_register: IndexMap<Arc<str>, ExprRef> = user_by_register.clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            float_registers, ..
        } = &call.kind
            && !float_registers.is_empty()
        {
            let hole = SemanticExpression::float_register_hole();
            for (index, register) in float_registers.iter().enumerate() {
                if *register != **hole {
                    by_register
                        .entry(Arc::from(format!("v{index}")))
                        .or_insert_with(|| Arc::new(register.clone()));
                }
            }
        }

        let parameters: Vec<Aapcs64Parameter> = parameter_types
            .iter()
            .enumerate()
            .map(|(index, ty)| {
                Aapcs64Parameter::new(format!("p{index}"), abi.classify_parameter(ty))
            })
            .collect();
        let layout = call_abi::classify(&Aapcs64MethodSignature::full(
            Aapcs64Type::void(),
            parameters,
            true,
            true,
            false,
        ));

        let mut builder: Vec<ExprRef> = Vec::with_capacity(parameter_types.len());
        let mut user: usize = 0;
        let mut outgoing_cells: Option<HashMap<i64, OutgoingCell>> = None;
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind != Aapcs64HiddenArgumentKind::None {
                continue;
            }

            let declared = &parameter_types[user];
            user += 1;
            let location = &parameter.location;
            if matches!(
                location.kind,
                Aapcs64LocationKind::Stack | Aapcs64LocationKind::IndirectStack
            ) && let Some(stack_offset) = location.stack_offset
            {
                let slot_size = if location.kind == Aapcs64LocationKind::IndirectStack {
                    if pointer_size > 0 { pointer_size } else { 8 }
                } else {
                    location.size
                };
                if outgoing_cells.is_none() {
                    outgoing_cells = Some(match stack.as_mut() {
                        Some(stack) => stack().unwrap_or_default(),
                        None => HashMap::new(),
                    });
                }
                let cells = outgoing_cells.as_ref().unwrap();
                let Some(stacked) = StackArgumentBinding::value_at_with_pointer_size(
                    declared,
                    stack_offset,
                    slot_size,
                    cells,
                    fields,
                    &call.evidence,
                    None,
                    pointer_size,
                ) else {
                    return Self::give_up(&format!(
                        "形参 {} 在栈上 +{}（{} 字节），出参区里没有",
                        user - 1,
                        stack_offset,
                        slot_size
                    ));
                };

                builder.push(Arc::new(stacked));
                continue;
            }

            if !matches!(
                location.kind,
                Aapcs64LocationKind::GeneralRegisters
                    | Aapcs64LocationKind::VectorRegisters
                    | Aapcs64LocationKind::IndirectGeneralRegister
            ) || location.registers.is_empty()
            {
                return Self::give_up(&format!("形参 {} 在 {:?}", user - 1, location.kind));
            }

            let mut values: Vec<ExprRef> = Vec::with_capacity(location.registers.len());
            for register in &location.registers {
                let Some(value) = by_register.get(register.as_str()) else {
                    return Self::give_up(&format!(
                        "形参 {} 的 {} 不在实参里",
                        user - 1,
                        register
                    ));
                };

                values.push(value.clone());
            }

            if call_abi::is_arm32()
                && location.kind == Aapcs64LocationKind::GeneralRegisters
                && let Some(stack_offset) = location.stack_offset
                && location.size > (values.len() as i32) * 4
            {
                let register_bytes = values.len() as i32 * 4;
                let remaining = location.size - register_bytes;
                if remaining <= 0 || remaining % 4 != 0 || location.size > 16 {
                    return Self::give_up(&format!(
                        "形参 {} 的 arm32 拆分聚合 {} 字节绑不上",
                        user - 1,
                        location.size
                    ));
                }
                if outgoing_cells.is_none() {
                    outgoing_cells = Some(match stack.as_mut() {
                        Some(stack) => stack().unwrap_or_default(),
                        None => HashMap::new(),
                    });
                }
                let cells = outgoing_cells.as_ref().unwrap();
                let mut words: Vec<SemanticExpression> =
                    values.iter().map(|value| (**value).clone()).collect();
                let word_ty = TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Unsigned,
                    evidence: call.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                let mut offset = i64::from(stack_offset);
                let end = offset + i64::from(remaining);
                while offset < end {
                    let Some(cell) = cells.get(&offset) else {
                        return Self::give_up(&format!(
                            "形参 {} 在栈上 +{}，出参区里没有",
                            user - 1,
                            offset
                        ));
                    };
                    if cell.width == 4 {
                        words.push(cell.value.clone());
                    } else if cell.width > 4 {
                        let Some(piece) = IntegerAggregateArgumentPacking::slice(
                            &cell.value,
                            0,
                            4,
                            &word_ty,
                            &call.evidence,
                        ) else {
                            return Self::give_up("形参的栈上字切不出来");
                        };
                        words.push((*piece).clone());
                    } else {
                        return Self::give_up("形参的栈上字太窄");
                    }
                    offset += 4;
                }
                if let Some(packed) = IntegerAggregateArgumentPacking::try_pack_arm32_words(
                    declared,
                    location.size,
                    &words,
                    abi,
                    None,
                    &call.evidence,
                ) {
                    builder.push(packed);
                    continue;
                }
                return Self::give_up(&format!(
                    "形参 {} 的 arm32 聚合 {} 字节拼不出",
                    user - 1,
                    location.size
                ));
            }

            if values.len() == 1 {
                builder.push(values[0].clone());
                continue;
            }

            if location.kind == Aapcs64LocationKind::VectorRegisters {
                let values_expr: Vec<SemanticExpression> =
                    values.iter().map(|value| (**value).clone()).collect();
                let first_arc = Arc::new(values_expr[0].clone());
                let single_lane = VirtualDispatchFolding::is_single_lane_register(
                    &first_arc,
                    definitions,
                    Some(register_definitions),
                );
                if !single_lane
                    && HfaValuePacking::is_packed_value_with_abi(
                        &values_expr[0],
                        declared,
                        Some(abi),
                    )
                {
                    let packed = HfaValuePacking::try_insert_scalar_lanes(
                        &values_expr[0],
                        &values_expr,
                        declared,
                        Some(abi),
                        &call.evidence,
                        false,
                    )
                    .unwrap_or_else(|| Arc::new(values_expr[0].clone()));
                    builder.push(packed);
                    continue;
                }

                if let Some(hfa) = HfaValuePacking::try_pack_register_lanes(
                    &values_expr,
                    declared,
                    Some(abi),
                    &call.evidence,
                    false,
                ) {
                    builder.push(hfa);
                    continue;
                }

                // 若首寄存器只承载单条标量通道（其 .Type 被错误标成目标 HFA），直接把各通道按元素打包为 HFA 构造。
                if single_lane
                    && HfaValuePacking::homogeneous_count(declared, Some(abi))
                        == values_expr.len() as i32
                    && values_expr
                        .iter()
                        .all(|value| !matches!(&value.kind, SemanticExpressionKind::Unknown { .. }))
                {
                    let elem = HfaValuePacking::element_type(declared, Some(abi), &call.evidence);
                    let parts: Vec<SemanticExpression> = values_expr
                        .iter()
                        .map(|value| {
                            (*HfaValuePacking::replace_placeholder(
                                &Arc::new(value.clone()),
                                &elem,
                                &call.evidence,
                            ))
                            .clone()
                        })
                        .collect();
                    if let Some(created) =
                        HfaValuePacking::create(declared, &parts, &call.evidence)
                    {
                        builder.push(created);
                        continue;
                    }
                }
            }

            if values.len() == 1
                && let TypeConstraint::ManagedValue {
                    ty: value_type, ..
                } = declared
                && let TypeConstraint::ManagedValue { ty: carried, .. } = &values[0].ty
                && TypeKey::same_definition(carried, value_type)
            {
                builder.push(values[0].clone());
                continue;
            }

            if values.len() == 2
                && let TypeConstraint::ManagedValue { .. } = declared
            {
                if let Some(packed) = IntegerAggregateArgumentPacking::try_pack(
                    declared,
                    location.size,
                    &values[0],
                    &values[1],
                    abi,
                    None,
                    &call.evidence,
                ) {
                    builder.push(packed);
                    continue;
                }

                // 9–16 字节非 HFA 值类型在 AAPCS64 下占两个连续通用寄存器（含子字节打包字段如 2 个 bool + 引用）：
                // 若按字段对齐的整字打包失败，保留双寄存器 lane 链交由后续 RegisterValueConstructionFolding.TryConstructPair 逐位拆回字段，
                // 绝不退回放弃 AAPCS64 绑定而丢弃第二个寄存器实参。
                if location.kind == Aapcs64LocationKind::GeneralRegisters {
                    let seed = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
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
                        ty: declared.clone(),
                        evidence: call.evidence.clone(),
                    });
                    let with_low =
                        RegisterLanes::insert_lane(&seed, 0, &values[0], &call.evidence);
                    let with_both =
                        RegisterLanes::insert_lane(&with_low, 1, &values[1], &call.evidence);
                    builder.push(with_both);
                    continue;
                }
            }

            if values.len() > 1
                && let TypeConstraint::ManagedValue {
                    ty: multi_value_type,
                    ..
                } = declared
                && let TypeConstraint::ManagedValue {
                    ty: multi_carried, ..
                } = &values[0].ty
                && TypeKey::same_definition(multi_carried, multi_value_type)
                && values[1..]
                    .iter()
                    .all(|value| matches!(value.kind, SemanticExpressionKind::Unknown { .. }))
            {
                builder.push(values[0].clone());
                continue;
            }

            return Self::give_up(&format!(
                "形参 {} 的 {} 格拼不出",
                user - 1,
                values.len()
            ));
        }

        if builder.len() == parameter_types.len() {
            Some(builder)
        } else {
            None
        }
    }

    fn has_mixed_register_classes(
        parameter_types: &[TypeConstraint],
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let mut has_simd = false;
        let mut has_gpr = false;
        for ty in parameter_types {
            let classified = fields.map(|abi| abi.classify_parameter(ty));
            let is_simd = matches!(ty, TypeConstraint::Float { .. })
                || matches!(
                    &classified,
                    Some(classified)
                        if matches!(
                            classified.kind,
                            Aapcs64TypeKind::Float16
                                | Aapcs64TypeKind::Float32
                                | Aapcs64TypeKind::Float64
                                | Aapcs64TypeKind::Vector64
                                | Aapcs64TypeKind::Vector128
                        ) || classified.is_homogeneous_aggregate()
                );
            if is_simd {
                has_simd = true;
            } else {
                has_gpr = true;
            }

            if matches!(
                &classified,
                Some(classified)
                    if classified.kind == Aapcs64TypeKind::Aggregate && classified.size > 8
            ) {
                return true;
            }
        }

        has_simd && has_gpr
    }

    fn try_merged_delegate_field_offset(
        expression: &ExprRef,
        layout: DelegateInvokeFacts,
        definitions: &Definitions,
        all_definitions: &IndexMap<i32, Vec<ExprRef>>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<(i64, SemanticExpression)> {
        let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
            return None;
        };
        let root_values = all_definitions.get(id)?;
        if root_values.len() < 2 {
            return None;
        }

        let mut worklist: VecDeque<ExprRef> = root_values.iter().cloned().collect();
        let mut visited_locals: HashSet<i32> = HashSet::new();
        visited_locals.insert(*id);
        let mut leaf_count = 0;
        let mut offset: i64 = 0;
        let mut receiver: Option<SemanticExpression> = None;
        while let Some(value) = worklist.pop_front() {
            let deref = SemanticDefinitions::deref(&value, definitions);
            if let SemanticExpressionKind::Local {
                id: inner_id, ..
            } = &deref.kind
                && let Some(inner_values) = all_definitions.get(inner_id)
                && inner_values.len() >= 2
            {
                if !visited_locals.insert(*inner_id) {
                    return None;
                }
                for inner in inner_values {
                    worklist.push_back(inner.clone());
                }
                continue;
            }

            let (candidate_offset, candidate_receiver) =
                Self::try_delegate_field_offset(&deref, layout, fields, definitions)?;
            leaf_count += 1;
            if receiver.is_none() {
                offset = candidate_offset;
                // 各臂各有一个临时局部装着同一个委托；接收者取它们共同的来源（字段 / 形参），
                // 不取某一臂的临时局部——那个局部在另一臂上没有定义。
                let source = SemanticDefinitions::deref(
                    &Arc::new(candidate_receiver.clone()),
                    definitions,
                );
                receiver = Some(
                    if matches!(
                        &source.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) {
                        (*source).clone()
                    } else {
                        candidate_receiver
                    },
                );
                continue;
            }

            if candidate_offset != offset
                || !Self::same_delegate(
                    receiver.as_ref().unwrap(),
                    &candidate_receiver,
                    definitions,
                )
            {
                return None;
            }
        }

        if leaf_count >= 2 {
            Some((offset, receiver.unwrap()))
        } else {
            None
        }
    }

    fn try_delegate_field_offset(
        expression: &ExprRef,
        layout: DelegateInvokeFacts,
        fields: Option<&dyn IInstanceFieldLookup>,
        definitions: &Definitions,
    ) -> Option<(i64, SemanticExpression)> {
        let current = SemanticDefinitions::deref(expression, definitions);
        // 槽名要配上声明它的类：这些槽声明在 System.Delegate（经它派生的委托类型）上。用户类自己的同名字段不是
        // （AnyRPG UnitController.ClearTarget 把 `this.target` 交给 `OnClearTarget(target)`，它被当成委托的 target 槽，整次 Invoke 没折）。
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(field_receiver),
            ..
        } = &current.kind
            && Self::is_delegate_slot_owner(&key.declaring_type)
            && let Some(named) = Self::try_delegate_field_name(key.name.as_ref(), layout)
        {
            return Some((named, (**field_receiver).clone()));
        }

        // 16 字节复合读被拆成两半：`ldp x2,x3,[d,#base]` 一次读相邻两格，lowering 拆成
        // `load.compound_part(load.compound(d, base), k)`。基偏移可能写在令牌第二个实参上，
        // 也可能已经提前折进地址指针（`load.compound(recv + base)`）。槽位 = base + k*8。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() >= 2
            && let Some(part_index) = Self::small_constant(&arguments[1])
        {
            let compound = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name: compound_name,
                arguments: compound_args,
                ..
            } = &compound.kind
                && compound_name.as_ref() == "load.compound"
                && !compound_args.is_empty()
                && let Some((base, compound_receiver)) =
                    Self::try_compound_base(compound_args, definitions)
                && let recovered = base + part_index * 8
                && (layout.invoke_impl_this == Some(recovered)
                    || recovered == layout.method
                    || recovered == layout.invoke_impl
                    || layout.method_ptr == Some(recovered))
            {
                return Some((recovered, compound_receiver));
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.unknown"
            && !arguments.is_empty()
            && let Some((base, receiver)) = Self::try_compound_base(arguments, definitions)
            && (layout.invoke_impl_this == Some(base)
                || base == layout.method
                || base == layout.invoke_impl
                || layout.method_ptr == Some(base))
        {
            return Some((base, receiver));
        }

        None
    }

    fn try_compound_base(
        compound_arguments: &[SemanticExpression],
        definitions: &Definitions,
    ) -> Option<(i64, SemanticExpression)> {
        if compound_arguments.len() >= 2
            && let Some(explicit_base) = Self::small_constant(&compound_arguments[1])
        {
            return Some((explicit_base, compound_arguments[0].clone()));
        }

        let deref = SemanticDefinitions::deref(&Arc::new(compound_arguments[0].clone()), definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &deref.kind
            && operator.as_ref() == "+"
            && let Some(folded_base) = Self::small_constant(right)
        {
            return Some((folded_base, (**left).clone()));
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &deref.kind
            && name.as_ref() == "ptr.add"
            && arguments.len() == 2
            && let Some(folded_base) = Self::small_constant(&arguments[1])
        {
            return Some((folded_base, arguments[0].clone()));
        }

        None
    }

    fn describe_shape(expression: &SemanticExpression, definitions: &Definitions) -> String {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => format!("local:{id}"),
            SemanticExpressionKind::Field { key, .. } => format!("field:{}", key.name),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => format!(
                "binary:{}({},{})",
                operator,
                Self::describe_shape(left, definitions),
                Self::describe_shape(right, definitions)
            ),
            SemanticExpressionKind::Constant { value, .. } => format!("const:{value:?}"),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound" && !arguments.is_empty() => {
                let deref =
                    SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
                format!("load.compound[{}]", Self::describe_shape(&deref, definitions))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                let mut text = format!("intrinsic:{}({}", name, arguments.len());
                if arguments.len() >= 2
                    && let Some(nested) = Self::small_constant(&arguments[1])
                {
                    text.push_str(&format!(" c1={nested}"));
                }
                text.push(')');
                text
            }
            _ => "other".to_string(),
        }
    }

    fn is_delegate_slot_owner(owner: &TypeKey) -> bool {
        (owner.namespace.as_ref() == "System"
            && matches!(owner.name.as_ref(), "Delegate" | "MulticastDelegate"))
            || DelegateTypes::is_delegate(owner, None)
    }

    /// 字段折完之后，委托槽不再是偏移，而是 Il2CppDelegate / System.Delegate 的字段名。
    /// `method_code` 是 il2cpp 托管侧对 `method_ptr` 的常见名字，不是某个游戏的符号。
    fn try_delegate_field_name(name: &str, layout: DelegateInvokeFacts) -> Option<i64> {
        match name {
            "invoke_impl" => Some(layout.invoke_impl),
            "method" => Some(layout.method),
            "invoke_impl_this" => layout.invoke_impl_this,
            "method_ptr" => layout.method_ptr.or(layout.invoke_impl_this),
            "method_code" => layout.method_ptr.or(layout.invoke_impl_this),
            "target" | "Target" | "m_target" | "_target" => layout.target,
            _ => None,
        }
    }

    /// 实参按定义式代进来（看穿寄存器拷贝、按 lane 配 HFA），可其中的访存是在定义处读的：到这次调用之间同一处可能已经写过。
    /// 配好之后把这些读换回装着它的局部（HFA 构造逐个 lane 换），代不代回由只代紧邻定义的那一趟决定。
    fn relocalize_reads(
        arguments: Vec<ExprRef>,
        holders: &[(ExprRef, SemanticExpression)],
    ) -> Vec<ExprRef> {
        if holders.is_empty() {
            return arguments;
        }

        arguments
            .into_iter()
            .map(|argument| Self::relocalize(&argument, holders))
            .collect()
    }

    fn relocalize(
        argument: &ExprRef,
        holders: &[(ExprRef, SemanticExpression)],
    ) -> ExprRef {
        if let Some((_, holder)) = holders
            .iter()
            .find(|(existing, _)| Arc::ptr_eq(existing, argument))
        {
            return Arc::new(holder.clone());
        }

        if let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } = &argument.kind
            && matches!(&argument.ty, TypeConstraint::ManagedValue { .. })
        {
            let lanes: Vec<ExprRef> = arguments
                .iter()
                .map(|lane| Self::relocalize(&Arc::new(lane.clone()), holders))
                .collect();
            let all_same = lanes
                .iter()
                .enumerate()
                .all(|(index, lane)| **lane == arguments[index]);
            if all_same {
                return argument.clone();
            }

            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Arc::from(
                        lanes
                            .into_iter()
                            .map(|lane| (*lane).clone())
                            .collect::<Vec<_>>(),
                    ),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: argument.ty.clone(),
                evidence: argument.evidence.clone(),
            });
        }

        argument.clone()
    }

    /// 定义式本身就是 `reached` 一路解下去的终点的那个局部。
    fn holding_local(
        argument: &ExprRef,
        reached: &ExprRef,
        definitions: &Definitions,
    ) -> Option<SemanticExpression> {
        let mut holder = if !Arc::ptr_eq(reached, argument)
            && matches!(&argument.kind, SemanticExpressionKind::Local { .. })
        {
            Some((**argument).clone())
        } else {
            None
        };
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current = reached.clone();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if !visited.insert(*id) {
                break;
            }
            let Some(definition) = definitions.get(id) else {
                break;
            };
            holder = Some((*current).clone());
            current = definition.clone();
        }
        holder
    }

    fn references_multi_assigned_local(
        expression: &ExprRef,
        all_definitions: &IndexMap<i32, Vec<ExprRef>>,
        register_definitions: &IndexMap<i32, Vec<ExprRef>>,
    ) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|inner| {
                if let SemanticExpressionKind::Local { id, .. } = &inner.kind {
                    all_definitions.get(id).is_some_and(|defs| defs.len() > 1)
                        || register_definitions
                            .get(id)
                            .is_some_and(|defs| defs.len() > 1)
                } else {
                    false
                }
            })
    }

    fn trim_to_delegate_arity(
        arguments: Vec<ExprRef>,
        receiver: &SemanticExpression,
        definitions: &Definitions,
        resolved_delegate_type: Option<&TypeKey>,
    ) -> Vec<ExprRef> {
        let type_key = resolved_delegate_type.cloned().or_else(|| {
            Self::type_key_of(&SemanticDefinitions::deref(
                &Arc::new(receiver.clone()),
                definitions,
            ))
            .or_else(|| Self::type_key_of(receiver))
        });
        let Some(type_key) = type_key else {
            return arguments;
        };

        let arity = Self::user_argument_count(&type_key, None);
        match arity {
            Some(count) if count >= 0 && arguments.len() > count as usize => {
                arguments[..count as usize].to_vec()
            }
            _ => arguments,
        }
    }

    fn resolve_delegate_receiver_type(
        receiver: &SemanticExpression,
        definitions: &Definitions,
        by_parameter: &IndexMap<i32, TypeKey>,
    ) -> Option<TypeKey> {
        let deref = SemanticDefinitions::deref(&Arc::new(receiver.clone()), definitions);
        let direct = Self::type_key_of(&deref).or_else(|| Self::type_key_of(receiver));
        let from_param = Self::parameter_delegate_type(&deref, by_parameter)
            .or_else(|| Self::parameter_delegate_type(receiver, by_parameter));
        if let Some(direct) = direct {
            if direct.arity() > 0
                && !direct.is_constructed()
                && let Some(refined) = &from_param
                && refined.is_constructed()
                && TypeKey::same_definition(&direct, refined)
            {
                return Some(refined.clone());
            }
            return Some(direct);
        }
        from_param
    }

    /// 没有 `invoke_impl` 那一格时，接收者必须已经是委托类型，避免把普通
    /// 对象上碰巧等于画像偏移的字段收成 Invoke。
    fn looks_like_delegate_receiver(
        receiver: &SemanticExpression,
        definitions: &Definitions,
    ) -> bool {
        let type_key = Self::type_key_of(&SemanticDefinitions::deref(
            &Arc::new(receiver.clone()),
            definitions,
        ))
        .or_else(|| Self::type_key_of(receiver));
        let Some(type_key) = type_key else {
            return false;
        };

        DelegateTypes::is_delegate(&type_key, None)
    }

    /// C# `TryRefineDelegateCall`：补 Delegate 调用缺的方法键 / 返回类型 /
    /// 参数类型，并收敛 FGS 隐藏返回、尾随占位实参与接收者转型。
    #[allow(clippy::too_many_arguments)]
    pub fn try_refine_delegate_call(
        invoke: &SemanticExpression,
        method: &SemanticMethod,
        block: &SemanticBlock,
        statement_index: usize,
        reachable: &indexmap::IndexSet<i32>,
        definitions: &Definitions,
        signatures: Option<&dyn IDelegateSignatureLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
        by_parameter: &IndexMap<i32, TypeKey>,
    ) -> Option<ExprRef> {
        let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            method: invoke_method,
            display_name,
            arguments,
            parameter_types,
            structure_return,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
            ..
        } = &invoke.kind
        else {
            return None;
        };
        if invoke_method
            .as_ref()
            .is_some_and(|method| method.name.as_ref() != "Invoke")
            || (invoke_method.is_none()
                && matches!(display_name.as_ref(), "BeginInvoke" | "EndInvoke"))
        {
            return None;
        }

        let reached_receiver = SemanticDefinitions::reaching(
            receiver,
            method,
            block,
            statement_index,
            Some(reachable),
        );
        let receiver_changed = !std::ptr::eq(reached_receiver.as_ref(), receiver.as_ref());
        let mut typed = Self::resolve_delegate_receiver_type(receiver, definitions, by_parameter)
            .or_else(|| {
                if receiver_changed {
                    Self::resolve_delegate_receiver_type(
                        &reached_receiver,
                        definitions,
                        by_parameter,
                    )
                } else {
                    None
                }
            });
        if let Some(current) = &typed
            && current.namespace.as_ref() == "System"
            && matches!(current.name.as_ref(), "Delegate" | "MulticastDelegate")
            && receiver_changed
            && let Some(refined) = Self::resolve_delegate_receiver_type(
                &reached_receiver,
                definitions,
                by_parameter,
            )
            && !(refined.namespace.as_ref() == "System"
                && matches!(refined.name.as_ref(), "Delegate" | "MulticastDelegate"))
        {
            typed = Some(refined);
        }
        let Some(delegate_type) = typed else {
            return None;
        };

        let core_lib = SemanticLayoutHelper::core_lib_assembly(method, fields);
        let declared_return =
            Self::well_known_delegate_return(&delegate_type, fields, &core_lib, &invoke.evidence)
                .or_else(|| signatures.and_then(|s| s.invoke_return_type(&delegate_type)));
        let needs_return = declared_return
            .as_ref()
            .is_some_and(|declared| Self::should_adopt_declared_return(&invoke.ty, declared));
        let is_concrete_delegate = !(delegate_type.namespace.as_ref() == "System"
            && matches!(
                delegate_type.name.as_ref(),
                "Delegate" | "MulticastDelegate"
            ));
        let needs_method = invoke_method.is_none()
            || (is_concrete_delegate
                && invoke_method.as_ref().is_some_and(|method| {
                    method.declaring_type.namespace.as_ref() == "System"
                        && matches!(
                            method.declaring_type.name.as_ref(),
                            "Delegate" | "MulticastDelegate"
                        )
                }));
        let mut resolved_parameters: Vec<TypeConstraint> = signatures
            .map(|s| s.invoke_parameter_types(&delegate_type).to_vec())
            .unwrap_or_default();
        if resolved_parameters.is_empty() {
            resolved_parameters =
                Self::well_known_delegate_parameters(&delegate_type, fields, &invoke.evidence);
        }

        let mut arguments_vec: Vec<SemanticExpression> =
            arguments.iter().cloned().collect();
        let mut structure_return_value = structure_return.clone();
        let mut is_fully_shared = *is_fully_shared_callee;
        let mut fgs_pointer_param_mask = *shared_generic_pointer_param_mask;
        let mut extracted_fgs_return = false;
        if structure_return_value.is_none()
            && delegate_type.is_constructed()
            && !resolved_parameters.is_empty()
            && arguments_vec.len() == resolved_parameters.len() + 1
            && declared_return.as_ref().is_some_and(|declared| {
                !matches!(
                    declared,
                    TypeConstraint::ManagedValue { ty, .. }
                        if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void"
                ) && !matches!(declared, TypeConstraint::ManagedByRef { .. })
            })
            && let Some((open_param_mask, open_return_varies)) =
                Self::is_known_or_generic_delegate_open_layout(
                    &delegate_type,
                    resolved_parameters.len(),
                    fields,
                )
            && open_return_varies
            && Self::is_frame_address_candidate(
                arguments_vec.last().unwrap(),
                definitions,
            )
        {
            let return_buffer = arguments_vec.pop().unwrap();
            structure_return_value = Some(Arc::new(return_buffer));
            is_fully_shared = true;
            extracted_fgs_return = true;
            for (i, parameter) in resolved_parameters.iter().enumerate() {
                if i < 64
                    && (open_param_mask & (1u64 << i)) != 0
                    && Self::is_fgs_stack_buffered_value_type(parameter, fields)
                {
                    fgs_pointer_param_mask |= 1u64 << i;
                }
            }
        }

        let mut trimmed_trailing_placeholders = false;
        if is_concrete_delegate && !extracted_fgs_return {
            let expected_arity = Self::user_argument_count(&delegate_type, None)
                .or_else(|| signatures.and_then(|s| s.invoke_arity(&delegate_type)))
                .or_else(|| {
                    if !resolved_parameters.is_empty() {
                        Some(resolved_parameters.len() as i32)
                    } else {
                        None
                    }
                });
            if let Some(arity) = expected_arity
                && arity >= 0
                && arguments_vec.len() > arity as usize
                && arguments_vec[arity as usize..]
                    .iter()
                    .all(|argument| {
                        matches!(argument.kind, SemanticExpressionKind::Unknown { .. })
                    })
            {
                arguments_vec.truncate(arity as usize);
                trimmed_trailing_placeholders = true;
            }
        }

        let mut effective_receiver = receiver.clone();
        let mut upgraded_receiver_cast = false;
        if is_concrete_delegate
            && Self::type_key_of(receiver).is_some_and(|key| {
                key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Delegate" | "MulticastDelegate")
            })
        {
            effective_receiver = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: receiver.clone(),
                },
                ty: TypeConstraint::ManagedReference {
                    ty: Some(delegate_type.clone()),
                    evidence: invoke.evidence.clone(),
                },
                evidence: invoke.evidence.clone(),
            });
            upgraded_receiver_cast = true;
        }

        let needs_parameters = parameter_types.is_empty() && !arguments_vec.is_empty();
        if !needs_return
            && !needs_method
            && !needs_parameters
            && !extracted_fgs_return
            && !trimmed_trailing_placeholders
            && !upgraded_receiver_cast
        {
            return None;
        }

        let return_type = if needs_return {
            declared_return.clone().unwrap()
        } else {
            invoke.ty.clone()
        };
        let method_key = if needs_method {
            Some(MethodKey::new(delegate_type.clone(), "Invoke"))
        } else {
            invoke_method.clone()
        };
        let mut final_parameters = parameter_types.clone();
        if needs_parameters || extracted_fgs_return || trimmed_trailing_placeholders {
            if resolved_parameters.len() != arguments_vec.len() {
                resolved_parameters =
                    Self::well_known_delegate_parameters(&delegate_type, fields, &invoke.evidence);
            }
            if resolved_parameters.len() == arguments_vec.len() {
                final_parameters = Arc::from(resolved_parameters);
            }
        }

        if return_type == invoke.ty
            && method_key.as_ref() == invoke_method.as_ref()
            && final_parameters.as_ref() == parameter_types.as_ref()
            && !extracted_fgs_return
            && !trimmed_trailing_placeholders
            && !upgraded_receiver_cast
        {
            return None;
        }
        Some(Self::with_call_parts(
            invoke,
            method_key,
            Some(effective_receiver),
            return_type,
            Arc::from(arguments_vec),
            final_parameters,
            structure_return_value,
            is_fully_shared,
            fgs_pointer_param_mask,
        ))
    }

    /// C# `TryFoldDelegateInvokeHelper`（234–330）：`il2cpp_codegen_delegate_invoke_*`
    /// 改写成 `delegate.Invoke(...)` / 可调用语法调用。
    pub fn try_fold_delegate_invoke_helper(
        helper: &SemanticExpression,
        method: &SemanticMethod,
        block: &SemanticBlock,
        statement_index: usize,
        definitions: &Definitions,
        signatures: Option<&dyn IDelegateSignatureLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
        by_parameter: &IndexMap<i32, TypeKey>,
    ) -> Option<ExprRef> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            argument_registers,
            ..
        } = &helper.kind
        else {
            return None;
        };
        if arguments.len() < 4 {
            return None;
        }
        // (methodPtr, method, thisPtr, args, result?) —— 6000.6 五参形态。
        let register_index = |register: &str| -> Option<usize> {
            argument_registers
                .iter()
                .position(|name| name.as_ref() == register)
        };
        let gpr_args: Vec<&str> = if call_abi::is_arm32() {
            vec!["x0", "x1", "x2", "x3"]
        } else {
            vec!["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]
        };
        let registers_match =
            !argument_registers.is_empty() && argument_registers.len() == arguments.len();
        let (receiver, args_ptr, mut result_ptr) = if registers_match
            && gpr_args.len() >= 4
            && let (Some(r_idx), Some(a_idx)) =
                (register_index(gpr_args[2]), register_index(gpr_args[3]))
        {
            let result = if gpr_args.len() >= 5 {
                register_index(gpr_args[4]).map(|i| arguments[i].clone())
            } else {
                None
            };
            (arguments[r_idx].clone(), arguments[a_idx].clone(), result)
        } else if registers_match
            && let (Some(r_idx), Some(a_idx)) = (register_index("x2"), register_index("x3"))
        {
            let result = register_index("x4").map(|i| arguments[i].clone());
            (arguments[r_idx].clone(), arguments[a_idx].clone(), result)
        } else {
            (
                arguments[2].clone(),
                arguments[3].clone(),
                if arguments.len() >= 5 {
                    Some(arguments[4].clone())
                } else {
                    None
                },
            )
        };
        let receiver_arc = Arc::new(receiver.clone());
        let delegate_type =
            Self::resolve_delegate_receiver_type(&receiver, definitions, by_parameter)?;
        let mut resolved_params: Vec<TypeConstraint> = signatures
            .map(|s| s.invoke_parameter_types(&delegate_type).to_vec())
            .unwrap_or_default();
        if resolved_params.is_empty() {
            resolved_params =
                Self::well_known_delegate_parameters(&delegate_type, fields, &helper.evidence);
        }
        let expected_arity = signatures
            .and_then(|s| s.invoke_arity(&delegate_type))
            .or(Some(resolved_params.len() as i32));
        let pointer_size = SemanticLayoutHelper::resolve_pointer_size(method, fields);
        let mut user_args = Self::collect_delegate_helper_args(
            method,
            block,
            statement_index,
            &args_ptr,
            expected_arity,
            definitions,
            pointer_size,
        );
        if let Some(expected) = expected_arity
            && (user_args.len() as i32) != expected
        {
            if expected == 0 {
                user_args = Vec::new();
            } else if (user_args.len() as i32) > expected {
                user_args.truncate(expected as usize);
            } else {
                return None;
            }
        }
        let core_lib = SemanticLayoutHelper::core_lib_assembly(method, fields);
        let declared_return =
            Self::well_known_delegate_return(&delegate_type, fields, &core_lib, &helper.evidence)
                .or_else(|| signatures.and_then(|s| s.invoke_return_type(&delegate_type)));
        let return_type = declared_return.unwrap_or_else(|| helper.ty.clone());
        let param_types: Arc<[TypeConstraint]> =
            if !resolved_params.is_empty() && resolved_params.len() == user_args.len() {
                Arc::from(resolved_params)
            } else {
                Arc::from(Vec::<TypeConstraint>::new())
            };
        if let Some(result) = &result_ptr {
            let result_arc = Arc::new(result.clone());
            let derefed_result = SemanticDefinitions::deref(&result_arc, definitions);
            if super::semantic_constants::SemanticConstants::try_int64(&derefed_result) == Some(0) {
                result_ptr = None;
            }
        }
        let structure_return = result_ptr.map(Arc::new);
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(delegate_type, "Invoke")),
                display_name: Arc::from("Invoke"),
                receiver: Some(receiver_arc),
                arguments: Arc::from(user_args),
                dispatch: CallDispatch::Delegate,
                parameter_types: param_types,
                structure_return,
                inlined_accessor: Default::default(),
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
            ty: return_type,
            evidence: helper.evidence.clone(),
        }))
    }

    /// C# `CollectDelegateHelperArgs`（335–410）：从 `store.unknown` 里收集
    /// `args[i]` 槽位写的值；散列不连续时退回单参形态。
    fn collect_delegate_helper_args(
        method: &SemanticMethod,
        call_block: &SemanticBlock,
        call_statement_index: usize,
        args_ptr: &SemanticExpression,
        expected_arity: Option<i32>,
        definitions: &Definitions,
        pointer_size: i32,
    ) -> Vec<SemanticExpression> {
        let args_arc = Arc::new(args_ptr.clone());
        let deref = SemanticDefinitions::deref(&args_arc, definitions);
        if SemanticConstants::try_int64(&deref) == Some(0) {
            return Vec::new();
        }

        let stride = if pointer_size > 0 { pointer_size } else { 8 };
        let base_local_id = match &args_ptr.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => match &deref.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            },
        };
        if let Some(base_local_id) = base_local_id {
            let mut slots: HashMap<i32, SemanticExpression> = HashMap::new();
            let scan_statements = |statements: &[SemanticStatement],
                                   slots: &mut HashMap<i32, SemanticExpression>| {
                for statement in statements {
                    let SemanticStatementKind::StoreIntrinsic {
                        name, arguments, ..
                    } = &statement.kind
                    else {
                        continue;
                    };
                    if name.as_ref() != "store.unknown" || arguments.len() < 2 {
                        continue;
                    }
                    let value = &arguments[0];
                    let dest = &arguments[1];
                    let rest = &arguments[2..];
                    let mut offset: i64 = 0;
                    if rest.len() == 1 {
                        match SemanticConstants::try_int64(&rest[0]) {
                            Some(v) => offset = v,
                            None => continue,
                        }
                    } else if !rest.is_empty() {
                        continue;
                    }
                    let mut matches_base =
                        matches!(&dest.kind, SemanticExpressionKind::Local { id, .. } if *id == base_local_id);
                    if !matches_base
                        && let SemanticExpressionKind::Binary {
                            operator,
                            left,
                            right,
                        } = &dest.kind
                        && matches!(operator.as_ref(), "+" | "add")
                        && matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == base_local_id)
                        && let Some(add_const) = SemanticConstants::try_int64(right)
                    {
                        matches_base = true;
                        offset += add_const;
                    }
                    if matches_base && offset >= 0 && offset % i64::from(stride) == 0 {
                        slots.insert((offset / i64::from(stride)) as i32, value.clone());
                    }
                }
            };

            let before = &call_block.statements[..call_statement_index.min(call_block.statements.len())];
            scan_statements(before, &mut slots);
            if slots.is_empty() {
                let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
                for block in method.blocks.iter() {
                    for successor in SemanticReachability::statement_successors(block) {
                        let list = predecessors.entry(successor).or_default();
                        if !list.contains(&block.id) {
                            list.push(block.id);
                        }
                    }
                }
                let blocks_by_id: IndexMap<i32, &SemanticBlock> = method
                    .blocks
                    .iter()
                    .map(|block| (block.id, block))
                    .collect();
                let mut visited: HashSet<i32> = HashSet::new();
                visited.insert(call_block.id);
                let mut queue: VecDeque<i32> = VecDeque::new();
                if let Some(direct) = predecessors.get(&call_block.id) {
                    for predecessor in direct {
                        if visited.insert(*predecessor) {
                            queue.push_back(*predecessor);
                        }
                    }
                }
                let mut ordered_preds: Vec<&SemanticBlock> = Vec::new();
                while let Some(pid) = queue.pop_front() {
                    let Some(pred_block) = blocks_by_id.get(&pid) else {
                        continue;
                    };
                    ordered_preds.push(pred_block);
                    if let Some(upstream) = predecessors.get(&pid) {
                        for up in upstream {
                            if visited.insert(*up) {
                                queue.push_back(*up);
                            }
                        }
                    }
                }

                let mut writer_blocks: Vec<&SemanticBlock> = Vec::new();
                for pred_block in ordered_preds {
                    let mut probe: HashMap<i32, SemanticExpression> = HashMap::new();
                    scan_statements(&pred_block.statements, &mut probe);
                    if !probe.is_empty() {
                        writer_blocks.push(pred_block);
                    }
                }
                if writer_blocks.len() == 1 {
                    scan_statements(&writer_blocks[0].statements, &mut slots);
                }
            }

            if !slots.is_empty() {
                let max = *slots.keys().max().unwrap();
                let mut builder: Vec<SemanticExpression> = Vec::with_capacity(max as usize + 1);
                let mut contiguous = true;
                for i in 0..=max {
                    match slots.get(&i) {
                        Some(item) => builder.push(item.clone()),
                        None => {
                            contiguous = false;
                            break;
                        }
                    }
                }
                if contiguous {
                    return builder;
                }
            }
        }
        if expected_arity == Some(1) {
            vec![args_ptr.clone()]
        } else {
            Vec::new()
        }
    }

    /// C# 委托能否写成 `handler(args)`（`PreferCallableSyntax`）。
    pub fn prefer_callable_syntax(ty: &TypeKey, facts: Option<&dyn IDelegateTypeLookup>) -> bool {
        DelegateTypes::is_delegate(ty, facts)
    }

    /// C# `UserArgumentCount`：Invoke 的用户实参个数。
    pub fn user_argument_count(
        ty: &TypeKey,
        facts: Option<&dyn IDelegateTypeLookup>,
    ) -> Option<i32> {
        DelegateTypes::invoke_parameter_count(ty, facts)
    }

    /// C# `SimpleTypeName`（1666–1688）：去掉命名空间、泛型参数与 arity。
    pub fn simple_type_name(name: Option<&str>) -> Option<String> {
        let name = name.filter(|s| !s.is_empty())?;
        let after_dot = match name.rfind('.') {
            Some(dot) => &name[dot + 1..],
            None => name,
        };
        let before_generic = match after_dot.find('<') {
            Some(generic) => &after_dot[..generic],
            None => after_dot,
        };
        Some(match before_generic.find('`') {
            Some(tick) => before_generic[..tick].to_string(),
            None => before_generic.to_string(),
        })
    }

    /// C# `IsFrameAddressCandidate`：flatten 后根是栈/帧寄存器，或沿指针
    /// 减法链回溯到帧基址、负偏移 `Default()`/0 或 `runtime.shared_return`。
    pub fn is_frame_address_candidate(
        expression: &SemanticExpression,
        definitions: &Definitions,
    ) -> bool {
        let (root, offset) = FrameAddresses::try_flatten(expression, definitions, None, false);
        if Self::is_stack_or_frame_root(&root)
            || (matches!(
                &root.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default"
            ) && offset < 0)
            || (matches!(&root.kind, SemanticExpressionKind::Constant { .. })
                && offset < 0
                && SemanticConstants::try_int64(&root) == Some(0))
            || (matches!(&root.kind, SemanticExpressionKind::Local { .. })
                && match &root.kind {
                    SemanticExpressionKind::Local { id, .. } => definitions
                        .get(id)
                        .is_some_and(|defined| {
                            FramePointerAddressFolding::is_lost_stack_allocation(defined)
                        }),
                    _ => false,
                })
        {
            return true;
        }

        // FGS 动态 alloca 链（`sp' = sp - align16(sizeof(T))` / `Default() - N - ...` / `0 - N - ...`）或隐藏共享返回缓冲 `runtime.shared_return`：
        // 常规常量偏移展平无法穿透动态尺寸，需要沿指针减法/加法链回溯到帧基址、负偏移 Default()/0 或 shared_return。
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current = expression.clone();
        let mut saw_subtract = false;
        for _ in 0..24 {
            match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "runtime.shared_return" =>
                {
                    return true;
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "Default" && saw_subtract =>
                {
                    return true;
                }
                SemanticExpressionKind::Constant { value, .. }
                    if saw_subtract && SemanticConstants::try_int64_value(value) == Some(0) =>
                {
                    return true;
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "cast" | "zero_extend" | "sign_extend" | "bit_cast" | "address_of"
                    ) =>
                {
                    current = (**operand).clone();
                    continue;
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "-" | "ptr.add") => {
                    if operator.as_ref() == "-" {
                        saw_subtract = true;
                        current = (**left).clone();
                        continue;
                    }
                    if SemanticConstants::try_int64(right).is_some_and(|value| value < 0) {
                        saw_subtract = true;
                    } else if SemanticConstants::try_int64(left).is_some_and(|value| value < 0) {
                        saw_subtract = true;
                    }
                    if SemanticConstants::try_int64(left).is_none() {
                        current = (**left).clone();
                        continue;
                    }
                    current = (**right).clone();
                    continue;
                }
                SemanticExpressionKind::Local { id, .. } => {
                    if Self::is_stack_or_frame_root(&current) {
                        return true;
                    }
                    if visited.insert(*id)
                        && let Some(defined) = definitions.get(id)
                    {
                        current = (**defined).clone();
                        continue;
                    }
                    return false;
                }
                _ => return Self::is_stack_or_frame_root(&current),
            }
        }
        false
    }

    fn is_stack_or_frame_root(root: &SemanticExpression) -> bool {
        match &root.kind {
            SemanticExpressionKind::Local { preferred_name, .. } => preferred_name
                .as_ref()
                .is_some_and(|name| {
                    matches!(
                        name.as_ref(),
                        "sp" | "fp"
                            | "x29"
                            | "rsp"
                            | "rbp"
                            | "esp"
                            | "ebp"
                            | "r11"
                            | "r13"
                    ) || name.starts_with("sp#")
                        || name.starts_with("fp#")
                        || name.starts_with("rsp#")
                        || name.starts_with("rbp#")
                        || name.starts_with("esp#")
                        || name.starts_with("ebp#")
                }),
            SemanticExpressionKind::Unknown { reason, .. } => {
                reason.contains("sp#0")
                    || reason.contains("x29#0")
                    || reason.contains("rsp#0")
                    || reason.contains("rbp#0")
                    || reason.contains("esp#0")
                    || reason.contains("ebp#0")
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.as_ref() == "runtime.shared_return"
            }
            _ => false,
        }
    }

    /// C# `IsLargeNonHfaStruct`（953–956）。
    pub fn is_large_non_hfa_struct(
        ty: &TypeConstraint,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        if !matches!(ty, TypeConstraint::ManagedValue { .. }) {
            return false;
        }
        let Some(fields) = fields else { return false };
        let layout = fields.classify_parameter(ty);
        layout.kind == khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Aggregate
            && !layout.is_homogeneous_aggregate()
            && layout.size > 16
    }

    /// C# `ShouldAdoptDeclaredReturn`（982–984）。
    pub fn should_adopt_declared_return(
        current: &TypeConstraint,
        declared: &TypeConstraint,
    ) -> bool {
        Self::is_register_width_guess(current)
            || (matches!(current, TypeConstraint::Integer { .. })
                && matches!(
                    declared,
                    TypeConstraint::Float { .. }
                        | TypeConstraint::ManagedValue { .. }
                        | TypeConstraint::ManagedReference { .. }
                        | TypeConstraint::Enum { .. }
                ))
    }

    /// C# `IsRegisterWidthGuess`（992–1012）。
    pub fn is_register_width_guess(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Unknown { .. }
                | TypeConstraint::Integer {
                    signedness: Signedness::Unknown,
                    ..
                }
        )
    }

    /// C# `SameDelegate`（1690–1710）。
    pub fn same_delegate(
        left: &SemanticExpression,
        right: &SemanticExpression,
        definitions: &Definitions,
    ) -> bool {
        let left = SemanticDefinitions::deref(&Arc::new(left.clone()), definitions);
        let right = SemanticDefinitions::deref(&Arc::new(right.clone()), definitions);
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
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    ..
                },
            ) => {
                ka == kb
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_delegate(a, b, definitions),
                        _ => false,
                    }
            }
            _ => SemanticDefinitions::structurally_equal(&left, &right),
        }
    }

    /// C# `TypeKeyOf`（1712–1717）。
    pub fn type_key_of(expression: &SemanticExpression) -> Option<TypeKey> {
        match &expression.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            _ => None,
        }
    }

    /// C# `SmallConstant`（1719–）：常量整数（InvariantCulture 转换）。
    pub fn small_constant(expression: &SemanticExpression) -> Option<i64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        match value {
            ConstValue::I64(v) => Some(*v),
            ConstValue::I32(v) => Some(*v as i64),
            ConstValue::U64(v) => Some(*v as i64),
            ConstValue::U32(v) => Some(*v as i64),
            ConstValue::F64(v) => Some(*v as i64),
            ConstValue::F32(v) => Some(*v as i64),
            _ => None,
        }
    }

    /// C# `AllDefinitions`（1335–1350）。
    pub fn all_definitions(method: &SemanticMethod) -> IndexMap<i32, Vec<ExprRef>> {
        let mut all: IndexMap<i32, Vec<ExprRef>> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                all.entry(*id).or_default().push(value.clone());
            }
        }
        all
    }

    /// C# `DelegateTypesByParameter`：声明参数类型、字段赋值、局部拷贝与已闭合
    /// Delegate.Invoke 调用点共同证出的委托类型表。
    pub fn delegate_types_by_parameter(method: &SemanticMethod) -> IndexMap<i32, TypeKey> {
        let mut found: IndexMap<i32, TypeKey> = IndexMap::new();
        let mut ambiguous: HashSet<i32> = HashSet::new();
        for declared_param in method.parameters.iter() {
            if let TypeConstraint::ManagedReference {
                ty: Some(declared_key),
                ..
            } = &declared_param.ty
                && DelegateTypes::is_delegate(declared_key, None)
                && (declared_key.arity() == 0 || declared_key.is_constructed())
                && let SemanticExpressionKind::Parameter { index, .. } = &declared_param.kind
            {
                found.insert(*index, declared_key.clone());
            }
        }

        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Field { .. } = &target.kind else {
                continue;
            };
            let TypeConstraint::ManagedReference {
                ty: Some(key), ..
            } = &target.ty
            else {
                continue;
            };
            let SemanticExpressionKind::Parameter { index, .. } = &value.kind else {
                continue;
            };
            if let Some(existing) = found.get(index)
                && existing != key
            {
                if TypeKey::same_definition(existing, key) {
                    if !existing.is_constructed() && key.is_constructed() {
                        found.insert(*index, key.clone());
                    }
                    continue;
                }
                ambiguous.insert(*index);
                continue;
            }
            found.insert(*index, key.clone());
        }

        // 同时将局部拷贝或方法内其它已闭合 Delegate.Invoke 调用证出的委托实参编码到负键 (-1 - localId)，
        // 确保内联进来的 C++ 异常 catch/cleanup 外联小函数（funclet）中携带未构造定义（如 Action`1）的同一委托接收者收敛到闭合实例。
        let mut local_ambiguous: HashSet<i32> = HashSet::new();
        let mut observe_local = |local_id: i32,
                                 candidate: TypeKey,
                                 found: &mut IndexMap<i32, TypeKey>,
                                 local_ambiguous: &mut HashSet<i32>| {
            let key_slot = -1 - local_id;
            if local_ambiguous.contains(&key_slot) {
                return;
            }
            if let Some(current) = found.get(&key_slot)
                && *current != candidate
            {
                if TypeKey::same_definition(current, &candidate) {
                    if !current.is_constructed() && candidate.is_constructed() {
                        found.insert(key_slot, candidate);
                    }
                    return;
                }
                local_ambiguous.insert(key_slot);
                return;
            }
            found.insert(key_slot, candidate);
        };
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && let SemanticExpressionKind::Parameter {
                    index: src_index, ..
                } = &value.kind
                && !ambiguous.contains(src_index)
            {
                let param_delegate = found.get(src_index).cloned();
                if let Some(param_delegate) = param_delegate {
                    observe_local(
                        *target_id,
                        param_delegate,
                        &mut found,
                        &mut local_ambiguous,
                    );
                }
            }

            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Call {
                    dispatch: CallDispatch::Delegate,
                    method: Some(method_key),
                    receiver: Some(call_recv),
                    ..
                } = &expression.kind
                    && method_key.declaring_type.is_constructed()
                {
                    let constructed_del = method_key.declaring_type.clone();
                    match &call_recv.kind {
                        SemanticExpressionKind::Local { id: recv_loc, .. } => {
                            observe_local(
                                *recv_loc,
                                constructed_del,
                                &mut found,
                                &mut local_ambiguous,
                            );
                        }
                        SemanticExpressionKind::Parameter {
                            index: recv_param,
                            ..
                        } => {
                            let should_replace = found
                                .get(recv_param)
                                .is_none_or(|current| {
                                    !current.is_constructed()
                                        && TypeKey::same_definition(
                                            current,
                                            &constructed_del,
                                        )
                                });
                            if should_replace {
                                found.insert(*recv_param, constructed_del);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        for index in &ambiguous {
            found.shift_remove(index);
        }
        for local_key in &local_ambiguous {
            found.shift_remove(local_key);
        }
        found
    }

    fn parameter_delegate_type(
        receiver: &SemanticExpression,
        by_parameter: &IndexMap<i32, TypeKey>,
    ) -> Option<TypeKey> {
        match &receiver.kind {
            SemanticExpressionKind::Parameter { index, .. } => by_parameter.get(index).cloned(),
            SemanticExpressionKind::Local { id, .. } => {
                by_parameter.get(&(-1 - *id)).cloned()
            }
            _ => None,
        }
    }

    /// C# `WellKnownDelegateReturn`（1187–1215）。
    pub fn well_known_delegate_return(
        delegate_type: &TypeKey,
        fields: Option<&dyn IInstanceFieldLookup>,
        core_lib: &str,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        let arguments = &delegate_type.generic_arguments;
        let stem = stem_of(&delegate_type.name);
        if delegate_type.namespace.as_ref() == "System" && stem == "Action" {
            return Some(TypeConstraint::ManagedValue {
                ty: TypeKey::new(core_lib, "System", "Void"),
                evidence: evidence.clone(),
            });
        }
        if arguments.is_empty() {
            return None;
        }
        match (delegate_type.namespace.as_ref(), stem.as_str()) {
            ("System", "Func") => Some(Self::constraint_of(
                arguments.last().unwrap(),
                fields,
                evidence,
            )),
            ("System", "Predicate") => Some(TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }),
            ("System", "Comparison") => Some(TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }),
            ("System", "Converter") if arguments.len() == 2 => {
                Some(Self::constraint_of(&arguments[1], fields, evidence))
            }
            _ => None,
        }
    }

    /// C# `WellKnownDelegateParameters`（1272–1310）。
    pub fn well_known_delegate_parameters(
        delegate_type: &TypeKey,
        fields: Option<&dyn IInstanceFieldLookup>,
        evidence: &EvidenceSet,
    ) -> Vec<TypeConstraint> {
        let arguments = &delegate_type.generic_arguments;
        if arguments.is_empty() {
            return Vec::new();
        }
        let simple = stem_of(&delegate_type.name);
        let parameters: Vec<TypeKey> = match (delegate_type.namespace.as_ref(), simple.as_str()) {
            ("System", "Action") | ("UnityEngine.Events", "UnityAction") => arguments.to_vec(),
            ("System", "Func") => arguments[..arguments.len() - 1].to_vec(),
            ("System", "Predicate") => arguments.to_vec(),
            ("System", "Comparison") => vec![arguments[0].clone(), arguments[0].clone()],
            ("System", "Converter") => vec![arguments[0].clone()],
            ("System", "EventHandler") => vec![
                TypeKey::new(delegate_type.assembly.as_ref(), "System", "Object"),
                arguments[0].clone(),
            ],
            _ => return Vec::new(),
        };
        parameters
            .iter()
            .map(|argument| Self::constraint_of(argument, fields, evidence))
            .collect()
    }

    /// C# `ConstraintOf`（1315–1331）。
    pub fn constraint_of(
        ty: &TypeKey,
        fields: Option<&dyn IInstanceFieldLookup>,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        let int_ty =
            |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                width,
                signedness,
                evidence: evidence.clone(),
                is_character,
                is_zero_literal: false,
            };
        let full_name = format!("{}.{}", ty.namespace, ty.name);
        match full_name.as_str() {
            "System.Boolean" => int_ty(1, Signedness::Unsigned, false),
            "System.Byte" => int_ty(8, Signedness::Unsigned, false),
            "System.SByte" => int_ty(8, Signedness::Signed, false),
            "System.Char" => int_ty(16, Signedness::Unsigned, true),
            "System.UInt16" => int_ty(16, Signedness::Unsigned, false),
            "System.Int16" => int_ty(16, Signedness::Signed, false),
            "System.UInt32" => int_ty(32, Signedness::Unsigned, false),
            "System.Int32" => int_ty(32, Signedness::Signed, false),
            "System.UInt64" => int_ty(64, Signedness::Unsigned, false),
            "System.Int64" => int_ty(64, Signedness::Signed, false),
            "System.Single" => TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            "System.Double" => TypeConstraint::Float {
                width: 64,
                evidence: evidence.clone(),
            },
            _ => {
                if fields.is_some_and(|f| f.is_value_type(ty, None) == Some(true)) {
                    TypeConstraint::ManagedValue {
                        ty: ty.clone(),
                        evidence: evidence.clone(),
                    }
                } else {
                    TypeConstraint::ManagedReference {
                        ty: Some(ty.clone()),
                        evidence: evidence.clone(),
                    }
                }
            }
        }
    }

    /// C# `HasSideEffects`（1602）：表达式树里有调用 / new。
    pub fn has_side_effects(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("call."))
            })
    }

    /// C# `ReadsMemory`（1598）。
    pub fn reads_memory(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("load."))
                    || matches!(
                        node.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    )
            })
    }

    /// 尾部合并之后的形状：成功 / 失败两条路各自读了一遍委托槽，在汇合点一起
    /// `call.indirect`。给每个不同接收者的前驱克隆一份间接调用块，避免把两次
    /// 不同委托的调用折成同一次。
    fn split_tail_merged_delegate_indirect_blocks(
        method: SemanticMethod,
        layout: DelegateInvokeFacts,
    ) -> SemanticMethod {
        if method.blocks.len() < 3 {
            return method;
        }
        let blocks_by_id: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut preds_by_block: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in method.blocks.iter() {
            for successor in SemanticReachability::statement_successors(block) {
                let list = preds_by_block.entry(successor).or_default();
                if !list.contains(&block.id) {
                    list.push(block.id);
                }
            }
        }
        let single_defs = SemanticDefinitions::collect(&method);
        let mut next_block_id = method
            .blocks
            .iter()
            .map(|block| block.id)
            .max()
            .unwrap_or(0)
            + 1;
        let mut added_blocks: Vec<SemanticBlock> = Vec::new();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();

        for block in method.blocks.iter() {
            let Some(preds) = preds_by_block.get(&block.id).cloned() else {
                continue;
            };
            if !(2..=16).contains(&preds.len())
                || block.statements.is_empty()
                || block.statements.len() > 4
            {
                continue;
            }

            // Block must consist of a single `call.indirect` followed by `return` or `goto` (no loops/other calls).
            let mut indirect: Option<ExprRef> = None;
            let mut valid = true;
            for (index, statement) in block.statements.iter().enumerate() {
                match &statement.kind {
                    SemanticStatementKind::Expression { value }
                        if matches!(
                            &value.kind,
                            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                                if name.as_ref() == "call.indirect"
                        ) && indirect.is_none() =>
                    {
                        indirect = Some(value.clone());
                    }
                    SemanticStatementKind::Assign { value, .. }
                        if matches!(
                            &value.kind,
                            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                                if name.as_ref() == "call.indirect"
                        ) && indirect.is_none() =>
                    {
                        indirect = Some(value.clone());
                    }
                    SemanticStatementKind::Return { .. }
                    | SemanticStatementKind::Branch { .. }
                        if index == block.statements.len() - 1 => {}
                    _ => {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid {
                continue;
            }
            let Some(indirect_expr) = indirect else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &indirect_expr.kind
            else {
                continue;
            };
            if arguments.len() < 2 {
                continue;
            }

            // Check if at least two predecessors reach distinct delegate receivers or distinct receiver locals
            // (including across SSA phi-transfer edge blocks).
            let arg_locals: Vec<SemanticExpression> = arguments
                .iter()
                .filter(|argument| {
                    matches!(argument.kind, SemanticExpressionKind::Local { .. })
                })
                .cloned()
                .collect();
            if arg_locals.is_empty() {
                continue;
            }
            let arg_local_ids: HashSet<i32> = arg_locals
                .iter()
                .filter_map(|argument| match &argument.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .collect();

            let mut distinct_receivers: HashSet<String> = HashSet::new();
            let mut preds_with_delegate = 0;
            let mut all_preds_simple = true;
            for pred_id in &preds {
                let Some(pred_block) = rewritten
                    .get(pred_id)
                    .or_else(|| blocks_by_id.get(pred_id))
                else {
                    continue;
                };
                if !pred_block.exception_successors.is_empty()
                    && pred_block.exception_successors.contains(&block.id)
                {
                    all_preds_simple = false;
                    break;
                }

                let mut matched_pred = false;
                for pred_statement in pred_block.statements.iter() {
                    if let SemanticStatementKind::Assign { target, value } =
                        &pred_statement.kind
                        && let SemanticExpressionKind::Local { id: target_id, .. } =
                            &target.kind
                        && arg_local_ids.contains(target_id)
                        && let Some((_, pred_receiver)) =
                            Self::try_delegate_field_offset(value, layout, None, &single_defs)
                    {
                        let reached_receiver = SemanticDefinitions::reaching(
                            &Arc::new(pred_receiver),
                            &method,
                            pred_block,
                            pred_block.statements.len(),
                            None,
                        );
                        let derefed = SemanticDefinitions::deref(
                            &reached_receiver,
                            &single_defs,
                        );
                        distinct_receivers.insert(format!("{:?}", derefed.kind));
                        matched_pred = true;
                    }
                }

                if !matched_pred {
                    for arg_local in &arg_locals {
                        let arg_arc = Arc::new(arg_local.clone());
                        let reached_in_pred = SemanticDefinitions::reaching(
                            &arg_arc,
                            &method,
                            pred_block,
                            pred_block.statements.len(),
                            None,
                        );
                        if !Arc::ptr_eq(&reached_in_pred, &arg_arc)
                            && let Some((_, pred_receiver)) = Self::try_delegate_field_offset(
                                &reached_in_pred,
                                layout,
                                None,
                                &single_defs,
                            )
                        {
                            let reached_receiver = SemanticDefinitions::reaching(
                                &Arc::new(pred_receiver),
                                &method,
                                pred_block,
                                pred_block.statements.len(),
                                None,
                            );
                            let derefed = SemanticDefinitions::deref(
                                &reached_receiver,
                                &single_defs,
                            );
                            distinct_receivers.insert(format!("{:?}", derefed.kind));
                            matched_pred = true;
                        }
                    }
                }

                if matched_pred {
                    preds_with_delegate += 1;
                }
            }
            if !all_preds_simple || preds_with_delegate < 2 || distinct_receivers.len() < 2 {
                continue;
            }

            // Clone `block` for preds[1..], keeping original `block` for preds[0].
            for pred_id in preds.iter().skip(1) {
                let Some(pred_block) = rewritten
                    .get(pred_id)
                    .cloned()
                    .or_else(|| blocks_by_id.get(pred_id).cloned())
                else {
                    continue;
                };
                if pred_block.statements.is_empty() {
                    continue;
                }
                let clone_id = next_block_id;
                next_block_id += 1;
                let last = pred_block.statements.last().unwrap();
                let redirected = match &last.kind {
                    SemanticStatementKind::Branch { target_block }
                        if *target_block == block.id =>
                    {
                        Some(SemanticStatementKind::Branch {
                            target_block: clone_id,
                        })
                    }
                    SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } if *true_block == block.id || *false_block == block.id => {
                        Some(SemanticStatementKind::ConditionalBranch {
                            condition: condition.clone(),
                            true_block: if *true_block == block.id {
                                clone_id
                            } else {
                                *true_block
                            },
                            false_block: if *false_block == block.id {
                                clone_id
                            } else {
                                *false_block
                            },
                        })
                    }
                    _ => None,
                };
                let Some(kind) = redirected else {
                    continue;
                };
                added_blocks.push(SemanticBlock {
                    id: clone_id,
                    statements: block.statements.clone(),
                    exception_successors: block.exception_successors.clone(),
                });
                let mut statements: Vec<SemanticStatement> =
                    pred_block.statements.iter().cloned().collect();
                let last_index = statements.len() - 1;
                statements[last_index] = SemanticStatement {
                    kind,
                    evidence: last.evidence.clone(),
                };
                rewritten.insert(
                    *pred_id,
                    SemanticBlock {
                        id: pred_block.id,
                        statements: Arc::from(statements),
                        exception_successors: pred_block.exception_successors.clone(),
                    },
                );
            }
        }

        if added_blocks.is_empty() {
            return method;
        }
        let final_blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone())
            })
            .chain(added_blocks)
            .collect();
        let mut updated = method;
        updated.blocks = final_blocks;
        updated
    }

    #[allow(clippy::too_many_arguments)]
    fn with_call_parts(
        invoke: &SemanticExpression,
        method: Option<MethodKey>,
        receiver: Option<ExprRef>,
        return_type: TypeConstraint,
        arguments: Arc<[SemanticExpression]>,
        parameter_types: Arc<[TypeConstraint]>,
        structure_return: Option<ExprRef>,
        is_fully_shared_callee: bool,
        shared_generic_pointer_param_mask: u64,
    ) -> ExprRef {
        let SemanticExpressionKind::Call {
            display_name,
            dispatch,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            ..
        } = &invoke.kind
        else {
            return Arc::new(invoke.clone());
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method,
                display_name: display_name.clone(),
                receiver,
                arguments,
                dispatch: *dispatch,
                parameter_types,
                structure_return,
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
            },
            ty: return_type,
            evidence: invoke.evidence.clone(),
        })
    }

}

fn stem_of(name: &str) -> String {
    match name.find('`') {
        Some(tick) => name[..tick].to_string(),
        None => name.to_string(),
    }
}
