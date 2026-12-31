//! Port of `Khymics.Decompiler/Semantics/ConcurrencyAndPInvokeFolding.cs`.
//! NOTE(port): C# `Apply(method, out folded, lookup, methodLookup)` — the
//! `out int` is folded into the returned tuple, and `IMethodDeclarationLookup`
//! is provided by `FactDbSemanticAdapters::declares_method` (F8 inherent, see
//! `fact_db_semantic_adapters_operators.rs`); callers adapt via a closure-free
//! `Option<&dyn Fn(&TypeKey, &str, bool, &[Option<TypeConstraint>]) -> bool>`
//! shim is NOT used — instead the `And`/`Or` gate below consults the optional
//! `method_lookup` callback parameter documented at `apply_with_lookup`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::AccessPathFolding;
use super::linear_address::AddressEvaluator;
use super::semantic_cfg::SemanticCfg;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::semantic_substitution::SemanticSubstitution;

fn interlocked_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System.Threading", "Interlocked")
}

fn volatile_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System.Threading", "Volatile")
}

type MethodLookup = dyn Fn(&TypeKey, &str, bool, &[Option<TypeConstraint>]) -> bool + Send + Sync;

/// 维度 7 并发原语、异步异常重抛与 P/Invoke 封送包装识别。
pub struct ConcurrencyAndPInvokeFolding;

impl ConcurrencyAndPInvokeFolding {
    /// C# `Apply(method, out int folded, lookup, methodLookup)` 的折叠签名。
    pub fn apply_with_lookup(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        method_lookup: Option<&MethodLookup>,
    ) -> (SemanticMethod, i32) {
        apply_inner(method, lookup, method_lookup)
    }

    pub fn apply(
        method: SemanticMethod,
        _lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> (SemanticMethod, i32) {
        apply_inner(method, _lookup, None)
    }

    /// 判断该方法体是否纯粹是 IL2CPP 为 `[DllImport]` 生成的 P/Invoke 封送包装桩。
    pub fn is_p_invoke_marshaling_wrapper(method: &SemanticMethod) -> bool {
        let mut saw_marshal = false;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                // 纯封送桩不会直接写用户托管字段/数组元素。
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && matches!(
                        target.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    )
                {
                    return false;
                }
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    match &expr.kind {
                        SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                        | SemanticExpressionKind::Await { .. }
                        | SemanticExpressionKind::Lambda { .. } => return false,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                            let lower = name.to_ascii_lowercase();
                            if lower.contains("marshal")
                                || lower.contains("pinvoke")
                                || lower.contains("il2cpp_codegen_get_marshal")
                            {
                                saw_marshal = true;
                            }
                        }
                        SemanticExpressionKind::Call {
                            method,
                            display_name,
                            ..
                        } => {
                            let lower = display_name.to_ascii_lowercase();
                            let declaring = method.as_ref().map(|m| &m.declaring_type);
                            let is_marshal_type = matches!(declaring,
                                Some(d) if d.namespace.as_ref() == "System.Runtime.InteropServices"
                                    && matches!(d.name.as_ref(), "Marshal" | "SafeHandle" | "GCHandle"));
                            if lower.contains("il2cpp_codegen_marshal")
                                || lower.contains("il2cpp_codegen_pinvoke")
                                || is_marshal_type
                            {
                                saw_marshal = true;
                            } else {
                                return false;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        saw_marshal
    }
}

fn apply_inner(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
    method_lookup: Option<&MethodLookup>,
) -> (SemanticMethod, i32) {
    let mut folded = 0i32;
    // 0. 先折 ARMv8.0 LL/SC 独占重试循环。
    let method = fold_exclusive_ll_sc_loops(method, &mut folded);
    let has_arm64 = method.blocks.iter().any(|b| {
        b.statements.iter().any(|s| {
            SemanticExpressionWalk::all_statement(s).iter().any(|e| {
                matches!(&e.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("arm64."))
            })
        })
    });
    let mut evaluator: Option<AddressEvaluator> = None;
    if lookup.is_some() && has_arm64 {
        let facts = AccessPathFacts::new(&method, None);
        evaluator = Some(AddressEvaluator::new(Arc::new(facts)));
    }
    let mut next_local = method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(|s| SemanticExpressionWalk::all_statement(s))
        .filter_map(|e| match &e.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .max()
        .unwrap_or(0)
        + 1;

    let mut rewritten: Vec<SemanticBlock> = Vec::new();
    for block in &method.blocks {
        let mut out_stmts: Option<Vec<SemanticStatement>> = None;
        for (i, stmt) in block.statements.iter().enumerate() {
            if let Some(evaluator) = evaluator.as_mut() {
                evaluator.use_site = Some((block.id, i as i32));
                evaluator.statement = Some(stmt.clone());
            }
            // 1. 内联 ARM64 LSE 原子指令 -> Interlocked.*（结果丢弃时直接发调用）。
            if let SemanticStatementKind::Expression { value } = &stmt.kind
                && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
            {
                let mut hoisted_sink: Vec<SemanticStatement> = Vec::new();
                if let Some(lowered) = try_lower_atomic_intrinsic(
                    value,
                    true,
                    evaluator.as_mut(),
                    method_lookup,
                    Some(&mut hoisted_sink),
                    &mut next_local,
                ) {
                    let list = out_stmts.get_or_insert_with(|| block.statements[..i].to_vec());
                    list.push(SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: lowered },
                        evidence: stmt.evidence.clone(),
                    });
                    folded += 1;
                    continue;
                }
            }
            let hoisted = std::cell::RefCell::new(Vec::<SemanticStatement>::new());
            let next_local_cell = std::cell::RefCell::new(next_local);
            let local_count = std::cell::Cell::new(0i32);
            let mapped =
                SemanticExpressionMap::map_statement(stmt, &|expr: Arc<SemanticExpression>| {
                    if matches!(expr.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }) {
                        // NOTE: evaluator borrow across closure is avoided by
                        // lowering without the evaluator here; the
                        // evaluator/resolver address refinement in
                        // `MakeByRefLocation` is the only casualty (see below).
                        if let Some(lowered) = try_lower_atomic_intrinsic(
                            &expr,
                            false,
                            None,
                            method_lookup,
                            Some(&mut *hoisted.borrow_mut()),
                            &mut *next_local_cell.borrow_mut(),
                        ) {
                            local_count.set(local_count.get() + 1);
                            return lowered;
                        }
                    }
                    expr
                });
            next_local = *next_local_cell.borrow();
            let local_count = local_count.get();
            if local_count > 0 {
                let list = out_stmts.get_or_insert_with(|| block.statements[..i].to_vec());
                list.extend(hoisted.take());
                list.push(mapped);
                folded += local_count;
            } else if let Some(list) = out_stmts.as_mut() {
                list.push(stmt.clone());
            }
        }
        rewritten.push(match out_stmts {
            Some(list) => SemanticBlock::with_exception_successors(
                block.id,
                list,
                block.exception_successors.clone(),
            ),
            None => block.clone(),
        });
    }
    if folded == 0 {
        return (method, 0);
    }
    let result = AccessPathFolding::with_blocks(&method, rewritten);
    (simplify_ldadd_plus_delta(result), folded)
}

fn byref_param_type(ty: &TypeConstraint, ev: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::ManagedByRef {
        ty: ManagedArrayType::key_of(ty),
        evidence: ev.clone(),
        direction: khymics_core::ir::ByRefDirection::Ref,
        erased_reference: false,
    }
}

fn interlocked_call(
    name: &str,
    arguments: Vec<SemanticExpression>,
    return_type: TypeConstraint,
    parameter_types: Vec<TypeConstraint>,
    ev: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Call {
            method: Some(MethodKey::new(interlocked_type(), name)),
            display_name: Arc::from(format!("Interlocked.{name}")),
            receiver: None,
            arguments: Arc::from(arguments),
            dispatch: CallDispatch::Direct,
            parameter_types: Arc::from(parameter_types),
            structure_return: None,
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
        return_type,
        ev.clone(),
    ))
}

fn try_lower_atomic_intrinsic(
    intrinsic: &SemanticExpression,
    result_discarded: bool,
    evaluator: Option<&mut AddressEvaluator>,
    method_lookup: Option<&MethodLookup>,
    mut hoisted: Option<&mut Vec<SemanticStatement>>,
    next_local: &mut i32,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &intrinsic.kind
    else {
        return None;
    };
    let stem = name.strip_prefix("arm64.")?;
    let ev = intrinsic.evidence.clone();
    let ty = intrinsic.ty.clone();
    // cas*: (comparand, newValue, address) -> Interlocked.CompareExchange(ref location, newValue, comparand)
    if is_word_atomic_stem(stem, "cas")
        && arguments.len() == 3
        && is_net_standard_interlocked_type(&ty, true)
    {
        let location = make_byref_location(&Arc::new(arguments[2].clone()), &ty, &ev, evaluator);
        return Some(interlocked_call(
            "CompareExchange",
            vec![
                (*location).clone(),
                arguments[1].clone(),
                arguments[0].clone(),
            ],
            ty.clone(),
            vec![byref_param_type(&ty, &ev), ty.clone(), ty],
            &ev,
        ));
    }
    // ldadd*/stadd*: old+delta semantics (see C# comment).
    if (is_word_atomic_stem(stem, "ldadd") || is_word_atomic_stem(stem, "stadd"))
        && arguments.len() == 2
        && is_net_standard_interlocked_type(&ty, false)
    {
        let is_store_only = stem.starts_with("stadd");
        let mut delta_expr = Arc::new(arguments[0].clone());
        if !result_discarded && !is_store_only && !is_pure_atomic_operand(&arguments[0]) {
            let Some(hoisted_list) = hoisted.as_deref_mut() else {
                return None;
            };
            let temp_ty = if matches!(arguments[0].ty, TypeConstraint::Unknown { .. }) {
                ty.clone()
            } else {
                arguments[0].ty.clone()
            };
            let temp = Arc::new(SemanticExpression::local(
                *next_local,
                None,
                temp_ty,
                ev.clone(),
            ));
            *next_local += 1;
            hoisted_list.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: temp.clone(),
                    value: Arc::new(arguments[0].clone()),
                },
                evidence: ev.clone(),
            });
            delta_expr = temp;
        }
        let _ = &mut hoisted;
        let location = make_byref_location(&Arc::new(arguments[1].clone()), &ty, &ev, evaluator);
        let add_call = interlocked_call(
            "Add",
            vec![(*location).clone(), (*delta_expr).clone()],
            ty.clone(),
            vec![byref_param_type(&ty, &ev), ty.clone()],
            &ev,
        );
        if result_discarded || is_store_only {
            return Some(add_call);
        }
        return Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("-"),
                left: add_call,
                right: delta_expr,
            },
            ty,
            ev,
        )));
    }
    // swp*: (newValue, address) -> Interlocked.Exchange
    if is_word_atomic_stem(stem, "swp")
        && arguments.len() == 2
        && is_net_standard_interlocked_type(&ty, true)
    {
        let location = make_byref_location(&Arc::new(arguments[1].clone()), &ty, &ev, evaluator);
        return Some(interlocked_call(
            "Exchange",
            vec![(*location).clone(), arguments[0].clone()],
            ty.clone(),
            vec![byref_param_type(&ty, &ev), ty.clone()],
            &ev,
        ));
    }
    // ldclr/stclr -> And(~mask); ldset/stset -> Or(mask); only when metadata declares And/Or.
    if (is_word_atomic_stem(stem, "ldclr")
        || is_word_atomic_stem(stem, "stclr")
        || is_word_atomic_stem(stem, "ldset")
        || is_word_atomic_stem(stem, "stset"))
        && arguments.len() == 2
        && is_net_standard_interlocked_type(&ty, false)
        && let Some(lookup) = method_lookup
    {
        let is_clear = stem.contains("clr");
        let method_name = if is_clear { "And" } else { "Or" };
        let params = [byref_param_type(&ty, &ev), ty.clone()];
        if lookup(
            &interlocked_type(),
            method_name,
            true,
            &[Some(params[0].clone()), Some(params[1].clone())],
        ) {
            let location =
                make_byref_location(&Arc::new(arguments[1].clone()), &ty, &ev, evaluator);
            let rhs = if is_clear {
                Arc::new(arguments[0].clone())
            } else {
                Arc::new(arguments[0].clone())
            };
            let rhs_expr = if is_clear {
                SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("~"),
                        operand: rhs,
                    },
                    ty.clone(),
                    ev.clone(),
                )
            } else {
                (*rhs).clone()
            };
            return Some(interlocked_call(
                method_name,
                vec![(*location).clone(), rhs_expr],
                ty.clone(),
                vec![params[0].clone(), ty],
                &ev,
            ));
        }
    }
    // ldar/ldapr -> Volatile.Read; stlr -> Volatile.Write.
    if matches!(
        stem,
        "ldar" | "ldarb" | "ldarh" | "ldapr" | "ldaprb" | "ldaprh"
    ) && arguments.len() == 1
        && is_supported_volatile_type(&ty)
    {
        let location = make_byref_location(&Arc::new(arguments[0].clone()), &ty, &ev, evaluator);
        return Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(MethodKey::new(volatile_type(), "Read")),
                display_name: Arc::from("Volatile.Read"),
                receiver: None,
                arguments: Arc::from(vec![(*location).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(vec![byref_param_type(&ty, &ev)]),
                structure_return: None,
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
            ty,
            ev,
        )));
    }
    if matches!(stem, "stlr" | "stlrb" | "stlrh") && arguments.len() == 2 {
        let val_type = if matches!(arguments[0].ty, TypeConstraint::Unknown { .. }) {
            ty.clone()
        } else {
            arguments[0].ty.clone()
        };
        if !is_supported_volatile_type(&val_type) {
            return None;
        }
        let location =
            make_byref_location(&Arc::new(arguments[1].clone()), &val_type, &ev, evaluator);
        return Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(MethodKey::new(volatile_type(), "Write")),
                display_name: Arc::from("Volatile.Write"),
                receiver: None,
                arguments: Arc::from(vec![(*location).clone(), arguments[0].clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(vec![byref_param_type(&val_type, &ev), val_type]),
                structure_return: None,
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
            TypeConstraint::ManagedValue {
                ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                evidence: ev.clone(),
            },
            ev,
        )));
    }
    None
}

fn is_pure_atomic_operand(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Unary { operand, .. } => is_pure_atomic_operand(operand),
        SemanticExpressionKind::Binary { left, right, .. } => {
            is_pure_atomic_operand(left) && is_pure_atomic_operand(right)
        }
        _ => false,
    }
}

fn is_supported_volatile_type(ty: &TypeConstraint) -> bool {
    match ty {
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => true,
        TypeConstraint::Integer { width, .. } => matches!(width, 1 | 8 | 16 | 32 | 64),
        TypeConstraint::Float { width, .. } => matches!(width, 32 | 64),
        _ => false,
    }
}

fn is_net_standard_interlocked_type(ty: &TypeConstraint, allow_float_and_ref: bool) -> bool {
    match ty {
        TypeConstraint::Integer {
            width, signedness, ..
        } => matches!(width, 32 | 64) && *signedness != Signedness::Unsigned,
        TypeConstraint::Float { width, .. } => matches!(width, 32 | 64) && allow_float_and_ref,
        TypeConstraint::ManagedReference { .. } => allow_float_and_ref,
        TypeConstraint::Unknown { .. } => true,
        _ => false,
    }
}

/// .NET Interlocked 仅支持 32/64 位整型（不含 8/16 位后缀）。
fn is_word_atomic_stem(stem: &str, prefix: &str) -> bool {
    stem.starts_with(prefix) && matches!(&stem[prefix.len()..], "" | "a" | "l" | "al")
}

/// NOTE(port): the evaluator/`AccessPathResolver` refinement of raw pointer
/// addresses into fields (C# `MakeByRefLocation` second branch) needs an
/// `Arc<dyn IInstanceFieldLookup>`; the borrowed lookup in `apply` cannot be
/// upgraded, so that branch is skipped (raw pointers fall through to
/// `Dereference`, exactly like the C# fallback).
fn make_byref_location(
    address: &Arc<SemanticExpression>,
    value_type: &TypeConstraint,
    ev: &EvidenceSet,
    _evaluator: Option<&mut AddressEvaluator>,
) -> Arc<SemanticExpression> {
    match &address.kind {
        SemanticExpressionKind::AddressOf { target } => target.clone(),
        SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. } => {
            address.clone()
        }
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
            address.clone()
        }
        _ => Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Dereference {
                pointer: address.clone(),
            },
            value_type.clone(),
            ev.clone(),
        )),
    }
}

// ===== LL/SC 独占重试循环折叠 =====

fn fold_exclusive_ll_sc_loops(method: SemanticMethod, folded: &mut i32) -> SemanticMethod {
    let blocks_by_id: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let cfg = SemanticCfg::build(&method, None);
    let mut replacements: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut eliminated: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        if eliminated.contains(&block.id) || replacements.contains_key(&block.id) {
            continue;
        }
        if let Some((store_block_id, cas_block)) =
            try_match_two_block_cas_loop(block, &blocks_by_id, &cfg)
        {
            replacements.insert(block.id, cas_block);
            eliminated.insert(store_block_id);
            *folded += 1;
            continue;
        }
        if let Some(rmw_block) = try_match_single_block_rmw_loop(block) {
            replacements.insert(block.id, rmw_block);
            *folded += 1;
        }
    }
    if replacements.is_empty() {
        return method;
    }
    let next_blocks: Vec<SemanticBlock> = method
        .blocks
        .iter()
        .filter(|b| !eliminated.contains(&b.id))
        .map(|b| {
            replacements
                .get(&b.id)
                .cloned()
                .unwrap_or_else(|| b.clone())
        })
        .collect();
    AccessPathFolding::with_blocks(&method, next_blocks)
}

fn try_match_two_block_cas_loop(
    header: &SemanticBlock,
    blocks_by_id: &IndexMap<i32, SemanticBlock>,
    cfg: &SemanticCfg,
) -> Option<(i32, SemanticBlock)> {
    if header.statements.len() < 2 {
        return None;
    }
    let SemanticStatementKind::ConditionalBranch {
        condition: _header_cond,
        ..
    } = &header.statements.last()?.kind
    else {
        return None;
    };
    let branch_stmt = header.statements.last().expect("last");
    let SemanticStatementKind::ConditionalBranch {
        true_block: _t,
        false_block: _f,
        ..
    } = &branch_stmt.kind
    else {
        unreachable!()
    };
    // 最后一条对内存的加载 old = load(addr)
    let mut load_idx: Option<usize> = None;
    let mut old_local: Option<Arc<SemanticExpression>> = None;
    let mut load_addr: Option<Arc<SemanticExpression>> = None;
    for i in (0..header.statements.len() - 1).rev() {
        if let Some((loaded, addr)) = try_extract_exclusive_load(&header.statements[i]) {
            load_idx = Some(i);
            old_local = Some(loaded);
            load_addr = Some(addr);
            break;
        }
    }
    let load_idx = load_idx?;
    let old_local = old_local?;
    let load_addr = load_addr?;
    let old_id = match &old_local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return None,
    };
    let (comparand, equal_block_id, exit_block_id) =
        try_extract_equality_branch(branch_stmt, old_id)?;
    if equal_block_id == header.id {
        return None;
    }
    let store_block = blocks_by_id.get(&equal_block_id)?;
    if cfg.entry_block_id() == store_block.id {
        return None;
    }
    let preds = cfg.predecessors_of(store_block.id, true);
    if preds.len() != 1 || preds[0] != header.id {
        return None;
    }
    let (new_value, ev) =
        try_extract_exclusive_store_block(store_block, header.id, exit_block_id, &load_addr)?;
    // loadIdx 之前的前缀只允许无副作用纯计算。
    for pre in &header.statements[..load_idx] {
        let SemanticStatementKind::Assign { target, value } = &pre.kind else {
            return None;
        };
        let pre_id = match &target.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };
        if pre_id == old_id
            || SemanticSubstitution::writes(value, false)
            || SemanticExpressionWalk::all(Some(value)).iter().any(
                |n| matches!(&n.kind, SemanticExpressionKind::Local { id, .. } if *id == old_id),
            )
        {
            return None;
        }
    }
    // loadIdx 与分支之间的中间语句只允许纯计算赋值，并保留在 casCall 之前。
    let mut middle: Vec<SemanticStatement> = Vec::new();
    for mid in &header.statements[load_idx + 1..header.statements.len() - 1] {
        let SemanticStatementKind::Assign { target, value } = &mid.kind else {
            return None;
        };
        let mid_id = match &target.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };
        if mid_id == old_id {
            return None;
        }
        if SemanticExpressionWalk::all(Some(value)).iter().any(|n| {
            matches!(&n.kind, SemanticExpressionKind::Local { id, .. } if *id == old_id)
                || matches!(&n.kind, SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. } | SemanticExpressionKind::NewArray { .. } | SemanticExpressionKind::Await { .. })
                || matches!(&n.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("call."))
        }) {
            return None;
        }
        middle.push(mid.clone());
    }
    let value_type = if matches!(old_local.ty, TypeConstraint::Unknown { .. }) {
        new_value.ty.clone()
    } else {
        old_local.ty.clone()
    };
    if !is_net_standard_interlocked_type(&value_type, true) {
        return None;
    }
    let location = make_byref_location(&load_addr, &value_type, &ev, None);
    let cas_call = interlocked_call(
        "CompareExchange",
        vec![
            (*location).clone(),
            (*new_value).clone(),
            (*comparand).clone(),
        ],
        value_type.clone(),
        vec![
            byref_param_type(&value_type, &ev),
            value_type.clone(),
            value_type,
        ],
        &ev,
    );
    let mut prefix: Vec<SemanticStatement> = header.statements[..load_idx].to_vec();
    prefix.extend(middle);
    prefix.push(SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: old_local.clone(),
            value: cas_call,
        },
        evidence: ev,
    });
    prefix.push(SemanticStatement {
        kind: SemanticStatementKind::Branch {
            target_block: exit_block_id,
        },
        evidence: branch_stmt.evidence.clone(),
    });
    Some((
        store_block.id,
        SemanticBlock::with_exception_successors(
            header.id,
            prefix,
            header.exception_successors.clone(),
        ),
    ))
}

fn try_match_single_block_rmw_loop(block: &SemanticBlock) -> Option<SemanticBlock> {
    if block.statements.len() < 2 {
        return None;
    }
    let branch_stmt = block.statements.last()?;
    if !matches!(
        branch_stmt.kind,
        SemanticStatementKind::ConditionalBranch { .. }
    ) {
        return None;
    }
    let mut stxr_idx: Option<usize> = None;
    let mut status_local: Option<Arc<SemanticExpression>> = None;
    let mut store_val: Option<Arc<SemanticExpression>> = None;
    let mut store_addr: Option<Arc<SemanticExpression>> = None;
    let mut store_ev = EvidenceSet::empty();
    for i in (0..block.statements.len() - 1).rev() {
        if let Some((status, val, addr, ev)) = try_extract_exclusive_store(&block.statements[i]) {
            stxr_idx = Some(i);
            status_local = Some(status);
            store_val = Some(val);
            store_addr = Some(addr);
            store_ev = ev;
            break;
        }
    }
    let stxr_idx = stxr_idx?;
    let status_local = status_local?;
    let store_val = store_val?;
    let store_addr = store_addr?;
    let status_id = match &status_local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return None,
    };
    let exit_block_id = try_extract_retry_branch(branch_stmt, status_id, block.id)?;
    let mut load_idx: Option<usize> = None;
    let mut old_local: Option<Arc<SemanticExpression>> = None;
    for i in (0..stxr_idx).rev() {
        if let Some((loaded, addr)) = try_extract_exclusive_load(&block.statements[i])
            && same_address(&addr, &store_addr)
        {
            load_idx = Some(i);
            old_local = Some(loaded);
            break;
        }
    }
    let load_idx = load_idx?;
    let old_local = old_local?;
    let old_id = match &old_local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return None,
    };
    let mut local_defs: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    for i in load_idx + 1..stxr_idx {
        let SemanticStatementKind::Assign { target, value } = &block.statements[i].kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id: mid_id, .. } = &target.kind else {
            return None;
        };
        let expanded =
            SemanticExpressionMap::map(value.clone(), &|node: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && let Some(d) = local_defs.get(id)
                {
                    d.clone()
                } else {
                    node
                }
            });
        local_defs.insert(*mid_id, expanded);
    }
    let computed =
        SemanticExpressionMap::map(store_val.clone(), &|node: Arc<SemanticExpression>| {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && let Some(d) = local_defs.get(id)
            {
                d.clone()
            } else {
                node
            }
        });
    let value_type = if matches!(old_local.ty, TypeConstraint::Unknown { .. }) {
        computed.ty.clone()
    } else {
        old_local.ty.clone()
    };
    let location = make_byref_location(&store_addr, &value_type, &store_ev, None);
    let byref_param = byref_param_type(&value_type, &store_ev);
    let lowered: Option<Arc<SemanticExpression>> = if !mentions_local(&computed, old_id) {
        Some(interlocked_call(
            "Exchange",
            vec![(*location).clone(), (*computed).clone()],
            value_type.clone(),
            vec![byref_param.clone(), value_type.clone()],
            &store_ev,
        ))
    } else if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &computed.kind
        && matches!(operator.as_ref(), "+" | "add")
    {
        let delta = if matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == old_id)
            && !mentions_local(right, old_id)
        {
            Some(right.clone())
        } else if matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if *id == old_id)
            && !mentions_local(left, old_id)
        {
            Some(left.clone())
        } else {
            None
        };
        delta.map(|delta| {
            let add_call = interlocked_call(
                "Add",
                vec![(*location).clone(), (*delta).clone()],
                value_type.clone(),
                vec![byref_param.clone(), value_type.clone()],
                &store_ev,
            );
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("-"),
                    left: add_call,
                    right: delta,
                },
                value_type.clone(),
                store_ev.clone(),
            ))
        })
    } else if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &computed.kind
        && matches!(operator.as_ref(), "-" | "sub")
        && matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == old_id)
        && !mentions_local(right, old_id)
    {
        let neg_delta = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("-"),
                operand: right.clone(),
            },
            value_type.clone(),
            store_ev.clone(),
        ));
        let add_call = interlocked_call(
            "Add",
            vec![(*location).clone(), (*neg_delta).clone()],
            value_type.clone(),
            vec![byref_param.clone(), value_type.clone()],
            &store_ev,
        );
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: add_call,
                right: right.clone(),
            },
            value_type.clone(),
            store_ev.clone(),
        )))
    } else {
        None
    };
    let lowered = lowered?;
    let mut stmts: Vec<SemanticStatement> = block.statements[..load_idx].to_vec();
    stmts.push(SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: old_local,
            value: lowered,
        },
        evidence: store_ev,
    });
    for i in load_idx + 1..stxr_idx {
        stmts.push(block.statements[i].clone());
    }
    stmts.push(SemanticStatement {
        kind: SemanticStatementKind::Branch {
            target_block: exit_block_id,
        },
        evidence: branch_stmt.evidence.clone(),
    });
    Some(SemanticBlock::with_exception_successors(
        block.id,
        stmts,
        block.exception_successors.clone(),
    ))
}

fn try_extract_exclusive_load(
    statement: &SemanticStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
        return None;
    }
    match &value.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if (name.as_ref().starts_with("arm64.ldaxr")
            || name.as_ref().starts_with("arm64.ldxr"))
            && arguments.len() == 1 =>
        {
            Some((target.clone(), Arc::new(arguments[0].clone())))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "load.unknown" && arguments.len() == 1 => {
            Some((target.clone(), Arc::new(arguments[0].clone())))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "load.unknown"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(0) =>
        {
            Some((target.clone(), Arc::new(arguments[0].clone())))
        }
        SemanticExpressionKind::Dereference { pointer } => Some((target.clone(), pointer.clone())),
        SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. } => {
            Some((target.clone(), value.clone()))
        }
        _ => None,
    }
}

fn try_extract_exclusive_store(
    statement: &SemanticStatement,
) -> Option<(
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
    EvidenceSet,
)> {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
        return None;
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
    else {
        return None;
    };
    if !matches!(
        name.as_ref(),
        "arm64.stlxr"
            | "arm64.stxr"
            | "arm64.stlxrb"
            | "arm64.stxrb"
            | "arm64.stlxrh"
            | "arm64.stxrh"
    ) || arguments.len() != 2
    {
        return None;
    }
    Some((
        target.clone(),
        Arc::new(arguments[0].clone()),
        Arc::new(arguments[1].clone()),
        value.evidence.clone(),
    ))
}

fn try_extract_exclusive_store_block(
    store_block: &SemanticBlock,
    retry_target_id: i32,
    exit_block_id: i32,
    expected_addr: &Arc<SemanticExpression>,
) -> Option<(Arc<SemanticExpression>, EvidenceSet)> {
    if store_block.statements.len() != 2 {
        return None;
    }
    let (status, val, addr, ev) = try_extract_exclusive_store(&store_block.statements[0])?;
    if !same_address(&addr, expected_addr) {
        return None;
    }
    let status_id = match &status.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return None,
    };
    let SemanticStatementKind::ConditionalBranch { .. } = &store_block.statements[1].kind else {
        return None;
    };
    let actual_exit =
        try_extract_retry_branch(&store_block.statements[1], status_id, retry_target_id)?;
    if actual_exit != exit_block_id {
        return None;
    }
    Some((val, ev))
}

fn try_extract_retry_branch(
    branch: &SemanticStatement,
    status_local_id: i32,
    retry_block_id: i32,
) -> Option<i32> {
    let SemanticStatementKind::ConditionalBranch {
        condition,
        true_block,
        false_block,
    } = &branch.kind
    else {
        return None;
    };
    if let SemanticExpressionKind::Local { id, .. } = &condition.kind
        && *id == status_local_id
        && *true_block == retry_block_id
    {
        return Some(*false_block);
    }
    if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind
        && operator.as_ref() == "!"
        && matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if *id == status_local_id)
        && *false_block == retry_block_id
    {
        return Some(*true_block);
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
        && matches!(operator.as_ref(), "!=" | "==")
    {
        let is_status_zero = (matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == status_local_id)
            && SemanticConstants::try_int64(right) == Some(0))
            || (matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if *id == status_local_id)
                && SemanticConstants::try_int64(left) == Some(0));
        if !is_status_zero {
            return None;
        }
        if operator.as_ref() == "!=" && *true_block == retry_block_id {
            return Some(*false_block);
        }
        if operator.as_ref() == "==" && *false_block == retry_block_id {
            return Some(*true_block);
        }
    }
    None
}

fn try_extract_equality_branch(
    branch: &SemanticStatement,
    old_local_id: i32,
) -> Option<(Arc<SemanticExpression>, i32, i32)> {
    let SemanticStatementKind::ConditionalBranch {
        condition,
        true_block,
        false_block,
    } = &branch.kind
    else {
        return None;
    };
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "==" | "!=") {
        return None;
    }
    let other = if matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == old_local_id)
    {
        right.clone()
    } else if matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if *id == old_local_id)
    {
        left.clone()
    } else {
        return None;
    };
    if mentions_local(&other, old_local_id) {
        return None;
    }
    let (equal, not_equal) = if operator.as_ref() == "==" {
        (*true_block, *false_block)
    } else {
        (*false_block, *true_block)
    };
    Some((other, equal, not_equal))
}

fn same_address(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
    let unwrap = |e: &Arc<SemanticExpression>| -> Arc<SemanticExpression> {
        match &e.kind {
            SemanticExpressionKind::AddressOf { target } => target.clone(),
            _ => e.clone(),
        }
    };
    SemanticDefinitions::structurally_equal(&unwrap(left), &unwrap(right))
}

fn mentions_local(expr: &SemanticExpression, local_id: i32) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expr.clone())))
        .iter()
        .any(|n| matches!(&n.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
}

// ===== SimplifyLdAddPlusDelta =====

fn simplify_ldadd_plus_delta(method: SemanticMethod) -> SemanticMethod {
    let mut read_counts: IndexMap<i32, i32> = IndexMap::new();
    let mut def_counts: IndexMap<i32, i32> = IndexMap::new();
    for block in &method.blocks {
        for stmt in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *def_counts.entry(*id).or_insert(0) += 1;
            }
            for expr in SemanticExpressionWalk::all_statement(stmt) {
                if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                    let is_target = matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. }
                        if std::ptr::eq(target.as_ref(), expr.as_ref()));
                    if !is_target {
                        *read_counts.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    // 单定义单读的 old = Interlocked.Add(ref loc, d) - d
    let mut old_add_defs: IndexMap<i32, (Arc<SemanticExpression>, Arc<SemanticExpression>)> =
        IndexMap::new();
    for block in &method.blocks {
        for stmt in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && def_counts.get(target_id).copied().unwrap_or(0) == 1
                && read_counts.get(target_id).copied().unwrap_or(0) == 1
                && let SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } = &value.kind
                && operator.as_ref() == "-"
                && is_interlocked_add(left)
                && let Some((_, add_delta)) = call_args(left)
                && same_simple_operand(&add_delta, right)
                && is_unmodified_delta(right, &def_counts)
            {
                old_add_defs.insert(*target_id, (left.clone(), right.clone()));
            }
        }
    }
    let simplified_ids_cell = std::cell::RefCell::new(IndexSet::<i32>::new());
    let changed_cell = std::cell::RefCell::new(false);
    let mut pass1: Vec<SemanticBlock> = Vec::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        for stmt in block.statements.iter() {
            let rewritten =
                SemanticExpressionMap::map_statement(stmt, &|expr: Arc<SemanticExpression>| {
                    simplify_plus_delta(
                        expr,
                        &old_add_defs,
                        &mut *simplified_ids_cell.borrow_mut(),
                        &mut *changed_cell.borrow_mut(),
                    )
                });
            statements.push(rewritten);
        }
        pass1.push(SemanticBlock::with_exception_successors(
            block.id,
            statements,
            block.exception_successors.clone(),
        ));
    }
    let simplified_ids = simplified_ids_cell.take();
    if !*changed_cell.borrow() {
        return method;
    }
    if !simplified_ids.is_empty() {
        for block in pass1.iter_mut() {
            let mut new_stmts: Vec<SemanticStatement> = block.statements.to_vec();
            for stmt in new_stmts.iter_mut() {
                if let SemanticStatementKind::Assign { target, value } = &mut stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && simplified_ids.contains(id)
                    && let Some((add_call, _)) = old_add_defs.get(id)
                {
                    *value = add_call.clone();
                }
            }
            *block = SemanticBlock::with_exception_successors(
                block.id,
                new_stmts,
                block.exception_successors.clone(),
            );
        }
    }
    AccessPathFolding::with_blocks(&method, pass1)
}

fn is_interlocked_add(expr: &SemanticExpression) -> bool {
    matches!(&expr.kind, SemanticExpressionKind::Call { method: Some(m), .. }
        if m.declaring_type.name.as_ref() == "Interlocked" && m.name.as_ref() == "Add")
}

fn call_args(expr: &SemanticExpression) -> Option<((), Arc<SemanticExpression>)> {
    let SemanticExpressionKind::Call { arguments, .. } = &expr.kind else {
        return None;
    };
    if arguments.len() != 2 {
        return None;
    }
    Some(((), Arc::new(arguments[1].clone())))
}

fn simplify_plus_delta(
    expr: Arc<SemanticExpression>,
    old_add_defs: &IndexMap<i32, (Arc<SemanticExpression>, Arc<SemanticExpression>)>,
    simplified_ids: &mut IndexSet<i32>,
    changed: &mut bool,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expr.kind
    else {
        return expr;
    };
    if !matches!(operator.as_ref(), "+" | "add") {
        return expr;
    }
    // (Add - d) + d -> Add
    if let SemanticExpressionKind::Binary {
        operator: inner_op,
        left: inner_left,
        right: inner_right,
    } = &left.kind
        && inner_op.as_ref() == "-"
        && is_interlocked_add(inner_left)
        && let Some((_, ld)) = call_args(inner_left)
        && same_simple_operand(&ld, inner_right)
        && same_simple_operand(inner_right, right)
    {
        *changed = true;
        return inner_left.clone();
    }
    if let SemanticExpressionKind::Binary {
        operator: inner_op,
        left: inner_left,
        right: inner_right,
    } = &right.kind
        && inner_op.as_ref() == "-"
        && is_interlocked_add(inner_left)
        && let Some((_, rd)) = call_args(inner_left)
        && same_simple_operand(&rd, inner_right)
        && same_simple_operand(inner_right, left)
    {
        *changed = true;
        return inner_left.clone();
    }
    if let SemanticExpressionKind::Local { id, .. } = &left.kind
        && let Some((_, delta)) = old_add_defs.get(id)
        && same_simple_operand(delta, right)
    {
        simplified_ids.insert(*id);
        *changed = true;
        return expr_left(expr.clone());
    }
    if let SemanticExpressionKind::Local { id, .. } = &right.kind
        && let Some((_, delta)) = old_add_defs.get(id)
        && same_simple_operand(delta, left)
    {
        simplified_ids.insert(*id);
        *changed = true;
        return right.clone();
    }
    expr
}

fn expr_left(expr: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    match &expr.kind {
        SemanticExpressionKind::Binary { left, .. } => left.clone(),
        _ => expr,
    }
}

fn is_unmodified_delta(delta: &SemanticExpression, def_counts: &IndexMap<i32, i32>) -> bool {
    matches!(
        delta.kind,
        SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Parameter { .. }
    ) || matches!(&delta.kind, SemanticExpressionKind::Local { id, .. } if def_counts.get(id).copied().unwrap_or(0) <= 1)
}

fn same_simple_operand(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        _ => {
            SemanticConstants::try_int64(left) == SemanticConstants::try_int64(right)
                && SemanticConstants::try_int64(left).is_some()
        }
    }
}

// ===== ExceptionDispatchInfo 捕获（C# 保留原样，此处仅 port 判定供上层使用） =====

pub fn collect_exception_dispatch_captures(
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> IndexMap<i32, Arc<SemanticExpression>> {
    let mut captures = IndexMap::new();
    for (id, value) in definitions {
        if let Some(captured) = is_exception_dispatch_capture(value) {
            captures.insert(*id, captured);
        }
    }
    captures
}

pub fn is_exception_dispatch_capture(expr: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        arguments,
        ..
    } = &expr.kind
    else {
        return None;
    };
    if !matches!(
        display_name.as_ref(),
        "Capture" | "ExceptionDispatchInfo.Capture"
    ) || arguments.len() != 1
    {
        return None;
    }
    let is_edi = method
        .as_ref()
        .is_some_and(|m| m.declaring_type.name.as_ref() == "ExceptionDispatchInfo")
        || display_name.as_ref().contains("ExceptionDispatchInfo");
    is_edi.then(|| Arc::new(arguments[0].clone()))
}

pub fn try_rewrite_exception_dispatch_throw(
    statement: &SemanticStatement,
    captures: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<SemanticStatement> {
    let SemanticStatementKind::Expression { value } = &statement.kind else {
        return None;
    };
    let SemanticExpressionKind::Call {
        method,
        display_name,
        receiver: Some(receiver),
        arguments,
        ..
    } = &value.kind
    else {
        return None;
    };
    if display_name.as_ref() != "Throw" || !arguments.is_empty() {
        return None;
    }
    let is_edi = method
        .as_ref()
        .is_some_and(|m| m.declaring_type.name.as_ref() == "ExceptionDispatchInfo")
        || matches!(&receiver.ty, TypeConstraint::ManagedReference { ty: Some(ty), .. } if ty.name.as_ref() == "ExceptionDispatchInfo");
    if !is_edi {
        return None;
    }
    if let Some(inline_ex) = is_exception_dispatch_capture(receiver) {
        return Some(SemanticStatement {
            kind: SemanticStatementKind::Throw {
                value: inline_ex,
                runtime_raised: false,
                is_rethrow: true,
            },
            evidence: statement.evidence.clone(),
        });
    }
    if let SemanticExpressionKind::Local { id, .. } = &receiver.kind
        && let Some(captured_ex) = captures.get(id)
    {
        return Some(SemanticStatement {
            kind: SemanticStatementKind::Throw {
                value: captured_ex.clone(),
                runtime_raised: false,
                is_rethrow: true,
            },
            evidence: statement.evidence.clone(),
        });
    }
    None
}
