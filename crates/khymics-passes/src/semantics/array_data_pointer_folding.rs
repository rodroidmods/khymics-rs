//! Port of `Khymics.Decompiler/Semantics/ArrayDataPointerFolding.cs` (2475 lines).
//!
//! ECMA-335 / Roslyn 非托管指针数据入口与裸指针内存访问的统一语义模型：
//! 1. `fixed (T* p = arr)`（`arr + 32`，`kIl2CppSizeOfArray = 32`）→
//!    `(byte*)Unsafe.AsPointer<T>(ref arr[0])`；
//! 2. `fixed (char* p = str)`（`str + RuntimeHelpers.OffsetToStringData`）→
//!    `(byte*)Unsafe.AsPointer<char>(ref MemoryMarshal.GetReference<char>(MemoryExtensions.AsSpan(str)))`；
//! 3. 在全部托管字段/数组/帧变量恢复完成之后，对明确源自非托管指针（`void*` / `T*` /
//!    `IntPtr` / `UIntPtr` / `GCHandle.AddrOfPinnedObject()` / `Unsafe.AsPointer`）
//!    的剩余裸访存（`load.unknown`、`store.unknown`、`arm64.store_writeback`、
//!    32/16 字节 `load.compound`+`store.compound`），按 ECMA-335 `ldind.*` / `stind.*` /
//!    `cpblk` 精确降为 `*(T*)addr` / `Unsafe.CopyBlockUnaligned` 与指针加法。
//!
//! Port complete: `apply` (C# `Apply`, lines 28–75), `lower_unmanaged_memory_accesses`
//! (lines 82–325), `lower_dynamic_block_memory_calls` (lines 1229–1272) and
//! `lower_loc_alloc` (lines 1804–1922) plus every private helper, in C# order.
//! Remaining NOTE(port): only the two trait-object downcasts inside
//! `resolve_new_object_param_types` (see its note) — `&dyn IInstanceFieldLookup`
//! cannot be downcast to `IConstructorSignatureLookup` / `IValueTypePartLookup`
//! in Rust, so those two branches are the documented empty (C# `default`) stubs.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, CallDispatch, ConstValue, ManagedArrayType, MemoryRegion, SemanticBlock,
    SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
    TypeConstraintShape,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::array_addressing::ArrayAddressing;
use super::evaluation_effects::EvaluationEffects;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::fully_shared_value_folding::FullySharedValueFolding;
use super::register_lanes::INSERT as REGISTER_LANES_INSERT;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_lowering_session::SemanticLoweringSession;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::unmanaged_pointer_typing::UnmanagedPointerTyping;

const ARRAY_HEADER_BYTES: i64 = 32;

fn unsafe_type_key() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System.Runtime.CompilerServices", "Unsafe")
}

fn memory_marshal_type_key() -> TypeKey {
    TypeKey::new(
        "mscorlib.dll",
        "System.Runtime.InteropServices",
        "MemoryMarshal",
    )
}

fn memory_extensions_type_key() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "MemoryExtensions")
}

fn char_key() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Char")
}

fn read_only_span_char_key() -> TypeKey {
    TypeKey::with_generic_arguments(
        "mscorlib.dll",
        "System",
        "ReadOnlySpan`1",
        Arc::from(vec![char_key()]),
    )
}

// ---------------------------------------------------------------------------
// Small construction helpers (Rust-side equivalents of the C# record ctors).
// ---------------------------------------------------------------------------

fn int_ty(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn byte_pointer_type(evidence: &EvidenceSet, region: MemoryRegion) -> TypeConstraint {
    TypeConstraint::NativePointer {
        pointee: Some(Box::new(int_ty(8, Signedness::Unsigned, evidence))),
        address_space: region,
        evidence: evidence.clone(),
    }
}

fn managed_by_ref(key: TypeKey, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::ManagedByRef {
        ty: Some(key),
        evidence: evidence.clone(),
        direction: ByRefDirection::Ref,
        erased_reference: false,
    }
}

fn unary_expr(
    operator: &str,
    operand: SemanticExpression,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Unary {
            operator: Arc::from(operator),
            operand: Arc::new(operand),
        },
        ty,
        evidence.clone(),
    )
}

fn binary_expr(
    operator: &str,
    left: SemanticExpression,
    right: SemanticExpression,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left: Arc::new(left),
            right: Arc::new(right),
        },
        ty,
        evidence.clone(),
    )
}

fn array_element_expr(
    array: SemanticExpression,
    index: SemanticExpression,
    elem_ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::ArrayElement {
            array: Arc::new(array),
            index: Arc::new(index),
            second: None,
            extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
        },
        elem_ty,
        evidence.clone(),
    )
}

fn call_expr(
    method: MethodKey,
    display_name: &str,
    arguments: Vec<SemanticExpression>,
    return_ty: TypeConstraint,
    parameter_types: Vec<TypeConstraint>,
    evidence: &EvidenceSet,
    generic_arguments_proven: bool,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Call {
            method: Some(method),
            display_name: Arc::from(display_name),
            receiver: None,
            arguments: Arc::from(arguments),
            dispatch: CallDispatch::Direct,
            parameter_types: Arc::from(parameter_types),
            structure_return: None,
            inlined_accessor: Default::default(),
            inlined_field: None,
            hidden_method_info: None,
            runtime_method_stack_offset: None,
            generic_arguments_proven,
            instance_value_return: None,
            usage_instance: None,
            receiver_read: None,
            limited_argument: None,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
        },
        return_ty,
        evidence.clone(),
    )
}

fn method_key(
    declaring: TypeKey,
    name: &str,
    generic_arity: i32,
    generic_arguments: Vec<TypeKey>,
) -> MethodKey {
    MethodKey::new(declaring, name)
        .with_generic_arity(generic_arity)
        .with_generic_arguments(Arc::from(generic_arguments))
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn with_kind(
    original: &SemanticExpression,
    kind: SemanticExpressionKind,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind,
        ty: original.ty.clone(),
        evidence: original.evidence.clone(),
    })
}

fn owner_arc(owned: SemanticExpression) -> Arc<SemanticExpression> {
    Arc::new(owned)
}

fn option_arc_ptr_eq(
    left: &Option<Arc<SemanticExpression>>,
    right: &Option<Arc<SemanticExpression>>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

/// `(BasePtr, Offset, AccessWidth)` of an in-block `load.compound` (C# tuple).
#[derive(Clone)]
#[allow(dead_code)]
struct CompoundLoad {
    base_ptr: SemanticExpression,
    offset: Option<SemanticExpression>,
    access_width: i32,
}

type CompoundLoads = HashMap<i32, CompoundLoad>;

pub struct ArrayDataPointerFolding;

impl ArrayDataPointerFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let used_as_managed_array = collect_managed_array_locals(&method);
        let offset_to_string_data_locals = collect_offset_to_string_data_locals(&method);
        let array_root_status = collect_array_root_status(&method);
        let unmanaged_consumers = collect_unmanaged_consumer_locals(&method);
        let context = method.method.declaring_type.clone();
        let mut changed = false;
        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut block_changed = false;
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for statement in block.statements.iter() {
                let blocked_target = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if used_as_managed_array.contains(id)));
                let contains_span_insert = SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|expr| match &expr.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.as_ref() == REGISTER_LANES_INSERT =>
                        {
                            matches!(&expr.ty, TypeConstraint::ManagedValue { ty: span_type, .. }
                                if SemanticLoweringSession::is_span_like(span_type))
                        }
                        _ => false,
                    });
                let target_is_unmanaged_consumer = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if unmanaged_consumers.contains(id)));
                let stmt_is_unmanaged_consumer =
                    target_is_unmanaged_consumer || statement_consumes_unmanaged_pointer(statement);
                let rewritten = if blocked_target || contains_span_insert {
                    statement.clone()
                } else {
                    SemanticExpressionRewrite::statement(
                        statement,
                        &|expr: Arc<SemanticExpression>| {
                            rewrite_expression(
                                expr,
                                &offset_to_string_data_locals,
                                &array_root_status,
                                stmt_is_unmanaged_consumer,
                                lookup,
                                &context,
                            )
                        },
                        false,
                    )
                };
                if rewritten != *statement {
                    block_changed = true;
                }
                statements.push(rewritten);
            }

            if block_changed {
                changed = true;
                blocks.push(SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ));
            } else {
                blocks.push(block.clone());
            }
        }

        if changed {
            AccessPathFolding::with_blocks(&method, blocks)
        } else {
            method
        }
    }

    /// 在 `UnmanagedPointerTyping::apply` 之后运行：对明确源自非托管指针（`void*`/`T*`/`IntPtr`/`UIntPtr`/固定对象地址）
    /// 的指针局部和表达式，把剩余的 `arm64.store_writeback`、`load.unknown`、`store.unknown` 与 32/16 字节块拷贝
    /// 还原为标准 C# 指针运算 / 解引用 / `Unsafe.CopyBlockUnaligned`。
    pub fn lower_unmanaged_memory_accesses(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let pointer_locals = collect_unmanaged_pointer_locals(&method);
        let null_arm_pointers = collect_null_arm_pointer_blocks(&method, &pointer_locals);
        let expected_use_types = collect_expected_use_types(&method, lookup);
        let context = method.method.declaring_type.clone();
        let mut changed = false;
        let mut retyped_locals: HashMap<i32, TypeConstraint> = HashMap::new();
        let lowered_compound_sources: RefCell<HashSet<i32>> = RefCell::new(HashSet::new());
        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());

        for block in &method.blocks {
            let stmts: &[SemanticStatement] = &block.statements;
            let mut block_changed = false;
            let has_null_arm_pointer = null_arm_pointers.contains(&block.id);
            let mut compound_loads: CompoundLoads = HashMap::new();

            // 第 1 步：识别非托管指针上的 32 字节（一对 load.compound 0/16 + store.compound）或 16 字节块拷贝 → Unsafe.CopyBlockUnaligned。
            let mut consumed: HashSet<usize> = HashSet::new();
            let mut replacements: HashMap<usize, SemanticStatement> = HashMap::new();
            let local_use_counts = count_local_uses(&method);

            for i in 0..stmts.len() {
                if let SemanticStatementKind::Assign { target, value } = &stmts[i].kind
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if name.as_ref() == "load.compound" && (arguments.len() == 1 || arguments.len() == 2))
                {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments,
                        access_width,
                        ..
                    } = &value.kind
                    else {
                        unreachable!()
                    };
                    let lr_id = local_id(target);
                    if let Some(lr_id) = lr_id {
                        if is_unmanaged_pointer_expr(&arguments[0], &pointer_locals) {
                            compound_loads.insert(
                                lr_id,
                                CompoundLoad {
                                    base_ptr: arguments[0].clone(),
                                    offset: if arguments.len() == 2 {
                                        Some(arguments[1].clone())
                                    } else {
                                        None
                                    },
                                    access_width: *access_width,
                                },
                            );
                        }
                    }
                }

                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &stmts[i].kind
                    && name.as_ref() == "store.compound"
                    && arguments.len() == 3
                    && matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. })
                    && matches!(&arguments[1].kind, SemanticExpressionKind::Local { .. })
                {
                    let v0_id = local_id(&arguments[0]).unwrap();
                    let v1_id = local_id(&arguments[1]).unwrap();
                    let dst = arguments[2].clone();
                    let store_evidence = stmts[i].evidence.clone();
                    if is_unmanaged_pointer_expr(&dst, &pointer_locals)
                        && local_use_counts.get(&v0_id).copied().unwrap_or(0) == 1
                        && local_use_counts.get(&v1_id).copied().unwrap_or(0) == 1
                        && let Some((idx0, src0, off0)) =
                            find_compound_load_in_block(stmts, i, v0_id, &pointer_locals)
                        && let Some((idx1, src1, off1)) =
                            find_compound_load_in_block(stmts, i, v1_id, &pointer_locals)
                        && SemanticDefinitions::structurally_equal(
                            &owner_arc(src0.clone()),
                            &owner_arc(src1.clone()),
                        )
                        && off0 == 0
                        && off1 == 16
                        && is_range_free_of_aliasing_writes(
                            stmts,
                            idx0.min(idx1),
                            i,
                            idx0,
                            idx1,
                            &src0,
                        )
                    {
                        consumed.insert(idx0);
                        consumed.insert(idx1);
                        replacements
                            .insert(i, make_copy_block_unaligned(dst, src0, 32, &store_evidence));
                        block_changed = true;
                    }
                }
            }

            // 统计同块中成对 load.unknown -> store.unknown 的宽度互相推断（如 ldrb / strb 其中一侧没带 AccessWidth）。
            let mut inferred_load_width: HashMap<i32, i32> = HashMap::new();
            for stmt in stmts.iter() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &stmt.kind
                    && name.as_ref() == "store.unknown"
                    && matches!(access_width, 1 | 2 | 4 | 8)
                    && arguments.len() >= 2
                    && is_unmanaged_pointer_expr(&arguments[1], &pointer_locals)
                    && let Some(val_loc_id) = local_id(&arguments[0])
                {
                    inferred_load_width.insert(val_loc_id, *access_width);
                }
            }

            let mut out_stmts: Vec<SemanticStatement> = Vec::with_capacity(stmts.len());
            for i in 0..stmts.len() {
                if consumed.contains(&i) {
                    continue;
                }

                if let Some(replaced_stmt) = replacements.get(&i) {
                    out_stmts.push(replaced_stmt.clone());
                    continue;
                }

                let mut current = stmts[i].clone();

                // 1) store.unknown(val, ptr [, off]) on unmanaged pointer → *(T*)addr = val
                //    以及 fixed (T* p = arr) 空分支上 clang 把 (0 + idx) 折叠成裸整数地址 [idx] 的写：还原为 *((T*)((byte*)0 + idx)) = val。
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &current.kind
                    && name.as_ref() == "store.unknown"
                    && (arguments.len() == 2 || arguments.len() == 3)
                {
                    let store_args: Vec<SemanticExpression> = arguments.to_vec();
                    let store_width = *access_width;
                    let store_evidence = current.evidence.clone();
                    let is_unmanaged = is_unmanaged_pointer_expr(&store_args[1], &pointer_locals);
                    let is_null_base_offset = !is_unmanaged
                        && has_null_arm_pointer
                        && is_null_base_offset_address(
                            &store_args[1],
                            if store_args.len() == 3 {
                                Some(&store_args[2])
                            } else {
                                None
                            },
                        );
                    if is_unmanaged || is_null_base_offset {
                        let val_arc = rewrite_unmanaged_expr(
                            owner_arc(store_args[0].clone()),
                            &pointer_locals,
                            0,
                            None,
                            Some(&compound_loads),
                            Some(&lowered_compound_sources),
                            lookup,
                            &context,
                        );
                        let val_expr = (*val_arc.clone()).clone();
                        let elem_type = resolve_unmanaged_store_element_type(
                            store_width,
                            &val_expr,
                            stmts,
                            i,
                            &store_args[1],
                            &store_evidence,
                            lookup,
                            &context,
                        );
                        if let Some(elem_type) = elem_type {
                            let addr = if is_unmanaged {
                                build_pointer_address(
                                    unwrap_pointer_cast(store_args[1].clone(), &pointer_locals),
                                    if store_args.len() == 3 {
                                        Some(store_args[2].clone())
                                    } else {
                                        None
                                    },
                                    elem_type.clone(),
                                    &store_evidence,
                                )
                            } else {
                                let byte_ptr_type =
                                    byte_pointer_type(&store_evidence, MemoryRegion::UnknownHeap);
                                let null_byte_ptr = unary_expr(
                                    "cast",
                                    SemanticExpression::constant(
                                        ConstValue::I64(0),
                                        int_ty(64, Signedness::Signed, &store_evidence),
                                        store_evidence.clone(),
                                    ),
                                    byte_ptr_type,
                                    &store_evidence,
                                );
                                let offset_expr = if store_args.len() == 3 {
                                    binary_expr(
                                        "+",
                                        store_args[1].clone(),
                                        store_args[2].clone(),
                                        int_ty(64, Signedness::Signed, &store_evidence),
                                        &store_evidence,
                                    )
                                } else {
                                    store_args[1].clone()
                                };
                                build_pointer_address(
                                    null_byte_ptr,
                                    Some(offset_expr),
                                    elem_type.clone(),
                                    &store_evidence,
                                )
                            };

                            let deref = array_element_expr(
                                addr,
                                SemanticExpression::constant(
                                    ConstValue::I32(0),
                                    int_ty(32, Signedness::Signed, &store_evidence),
                                    store_evidence.clone(),
                                ),
                                elem_type,
                                &store_evidence,
                            );
                            current = SemanticStatement::new(
                                SemanticStatementKind::Assign {
                                    target: owner_arc(deref),
                                    value: val_arc,
                                },
                                store_evidence,
                            );
                            block_changed = true;
                            out_stmts.push(current.clone());
                            continue;
                        }
                    }
                }

                // 1b) store.compound(w0, w1, ptr [, off]) on unmanaged pointer → 两次 4/8 字节指针写（stp s0, s1 / stp w0, w1 / stp x0, x1）
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &current.kind
                    && name.as_ref() == "store.compound"
                    && (arguments.len() == 3 || arguments.len() == 4)
                    && is_unmanaged_pointer_expr(&arguments[2], &pointer_locals)
                {
                    let pair_args: Vec<SemanticExpression> = arguments.to_vec();
                    let lowered_pair = try_lower_unmanaged_pair_store(
                        &current,
                        &pair_args,
                        &pointer_locals,
                        lookup,
                        &context,
                    );
                    if !lowered_pair.is_empty() {
                        block_changed = true;
                        for lowered_stmt in lowered_pair {
                            out_stmts.push(lowered_stmt);
                        }
                        continue;
                    }
                }

                // 2) 语句内的 arm64.store_writeback(ptr, delta)、load.unknown(ptr [, off]) 与 load.compound_part(load.compound(ptr [, off]), lane)
                let mut hint_width: i32 = match &current.kind {
                    SemanticStatementKind::Assign { target, .. } => match local_id(target) {
                        Some(target_id) => {
                            inferred_load_width.get(&target_id).copied().unwrap_or(0)
                        }
                        None => 0,
                    },
                    _ => 0,
                };
                let mut expected_type: Option<TypeConstraint> = None;
                if let SemanticStatementKind::Assign { target, .. } = &current.kind {
                    expected_type = if !matches!(target.ty, TypeConstraint::Unknown { .. }) {
                        Some(target.ty.clone())
                    } else if let Some(target_id) = local_id(target) {
                        expected_use_types.get(&target_id).cloned()
                    } else {
                        None
                    };
                } else if matches!(current.kind, SemanticStatementKind::Return { .. })
                    && !matches!(method.return_type, TypeConstraint::Unknown { .. })
                {
                    expected_type = Some(method.return_type.clone());
                }

                if hint_width == 0
                    && let SemanticStatementKind::Assign { value, .. } = &current.kind
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if name.as_ref() == "load.unknown" && !arguments.is_empty())
                {
                    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind
                    else {
                        unreachable!()
                    };
                    hint_width = infer_stride_width(stmts, i, &arguments[0]);
                }

                let mut rewritten = rewrite_unmanaged_statement(
                    current.clone(),
                    &pointer_locals,
                    hint_width,
                    expected_type,
                    &compound_loads,
                    &lowered_compound_sources,
                    lookup,
                    &context,
                );
                if rewritten != current {
                    if let SemanticStatementKind::Assign { target, value } = &rewritten.kind
                        && matches!(target.ty, TypeConstraint::Unknown { .. })
                        && let Some(target_id) = local_id(target)
                        && matches!(&value.kind, SemanticExpressionKind::ArrayElement { .. })
                        && !matches!(value.ty, TypeConstraint::Unknown { .. })
                    {
                        let lowered_type = value.ty.clone();
                        let untyped_target = (**target).clone();
                        let retyped_target = SemanticExpression {
                            ty: lowered_type.clone(),
                            ..untyped_target
                        };
                        let re_evidence = rewritten.evidence.clone();
                        rewritten = SemanticStatement::new(
                            SemanticStatementKind::Assign {
                                target: owner_arc(retyped_target),
                                value: value.clone(),
                            },
                            re_evidence,
                        );
                        retyped_locals.insert(target_id, lowered_type);
                    }

                    block_changed = true;
                }

                out_stmts.push(rewritten);
            }

            if block_changed {
                changed = true;
                blocks.push(SemanticBlock::with_exception_successors(
                    block.id,
                    out_stmts,
                    block.exception_successors.clone(),
                ));
            } else {
                blocks.push(block.clone());
            }
        }

        if !changed {
            return method;
        }

        let mut updated = AccessPathFolding::with_blocks(&method, blocks);
        let lowered_ids: HashSet<i32> = lowered_compound_sources.borrow().clone();
        if !lowered_ids.is_empty() {
            let remaining_uses = count_local_uses(&updated);
            let dead_sources: HashSet<i32> = lowered_ids
                .iter()
                .copied()
                .filter(|id| remaining_uses.get(id).copied().unwrap_or(0) == 0)
                .collect();
            if !dead_sources.is_empty() {
                let new_blocks: Vec<SemanticBlock> = updated
                    .blocks
                    .iter()
                    .map(|b| {
                        let kept: Vec<SemanticStatement> = b
                            .statements
                            .iter()
                            .filter(|s| {
                                !(matches!(&s.kind, SemanticStatementKind::Assign { target, .. }
                                    if matches!(local_id(target), Some(id) if dead_sources.contains(&id))))
                            })
                            .cloned()
                            .collect();
                        SemanticBlock::with_exception_successors(
                            b.id,
                            kept,
                            b.exception_successors.clone(),
                        )
                    })
                    .collect();
                updated = AccessPathFolding::with_blocks(&updated, new_blocks);
            }
        }

        if !retyped_locals.is_empty() {
            let new_blocks: Vec<SemanticBlock> = updated
                .blocks
                .iter()
                .map(|b| {
                    let rewritten_stmts: Vec<SemanticStatement> = b
                        .statements
                        .iter()
                        .map(|s| {
                            SemanticExpressionRewrite::statement(
                                s,
                                &|expr: Arc<SemanticExpression>| {
                                    if matches!(expr.ty, TypeConstraint::Unknown { .. })
                                        && let Some(id) = local_id(&expr)
                                        && let Some(resolved) = retyped_locals.get(&id)
                                    {
                                        let mut cloned = (*expr).clone();
                                        cloned.ty = resolved.clone();
                                        owner_arc(cloned)
                                    } else {
                                        expr
                                    }
                                },
                                false,
                            )
                        })
                        .collect();
                    SemanticBlock::with_exception_successors(
                        b.id,
                        rewritten_stmts,
                        b.exception_successors.clone(),
                    )
                })
                .collect();
            updated = AccessPathFolding::with_blocks(&updated, new_blocks);
        }

        updated
    }

    /// 末尾降层：将尚未被上层结构体赋值或 `.locals init` 折叠消化的 `call.memcpy` / `call.memmove` / `call.memset`
    /// （尤其是动态长度的块拷贝/块初始化）降为标准 `System.Runtime.CompilerServices.Unsafe.CopyBlockUnaligned` 与
    /// `Unsafe.InitBlockUnaligned`，消除非托管缓冲区残留的 `Il2CppIntrinsics.Call`。
    pub fn lower_dynamic_block_memory_calls(method: SemanticMethod) -> (SemanticMethod, i32) {
        let mut folded: i32 = 0;
        let mut rewritten: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut builder: Option<Vec<SemanticStatement>> = None;
            for i in 0..block.statements.len() {
                let stmt = &block.statements[i];
                let replacement: Option<SemanticStatement> = match (&stmt.kind, &stmt.kind) {
                    (SemanticStatementKind::Expression { value }, _) => match &value.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if matches!(name.as_ref(), "call.memcpy" | "call.memmove")
                            && arguments.len() == 3 =>
                        {
                            Some(make_copy_block_unaligned_expr(
                                arguments[0].clone(),
                                arguments[1].clone(),
                                arguments[2].clone(),
                                &value.evidence,
                            ))
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref() == "call.memset" && arguments.len() == 3 => {
                            Some(make_init_block_unaligned_expr(
                                arguments[0].clone(),
                                arguments[1].clone(),
                                arguments[2].clone(),
                                &value.evidence,
                            ))
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(replacement) = replacement {
                    let builder = builder.get_or_insert_with(|| block.statements.to_vec());
                    builder[i] = replacement;
                    folded += 1;
                }
            }

            rewritten.push(match builder {
                None => block.clone(),
                Some(stmts) => SemanticBlock::with_exception_successors(
                    block.id,
                    stmts,
                    block.exception_successors.clone(),
                ),
            });
        }

        if folded == 0 {
            (method, folded)
        } else {
            (AccessPathFolding::with_blocks(&method, rewritten), folded)
        }
    }

    /// 将 IL2CPP 展开的 ECMA-335 `localloc`（`byte* p = stackalloc byte[n]`）连同 `.locals init` 零初始化折回 C# `stackalloc`：
    /// 菱形分支、条件选择、紧随其后的 `.locals init` `call.memset(p, 0, n)`（见 C# 注释）。
    pub fn lower_loc_alloc(method: SemanticMethod) -> (SemanticMethod, i32) {
        let mut folded: i32 = 0;
        let definitions = SemanticDefinitions::collect(&method);
        let blocks_by_id: HashMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let mut predecessor_counts: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for succ in SemanticReachability::statement_successors(block) {
                *predecessor_counts.entry(succ).or_insert(0) += 1;
            }
        }

        // 记录 (localloc 结果局部 -> 分配字节数表达式)，用于随后消除对应的 .locals init memset。
        let mut stack_alloc_sizes: HashMap<i32, SemanticExpression> = HashMap::new();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();

        for block in &method.blocks {
            // 形态 1：CFG 菱形 `if (size == 0) goto zeroArm else allocArm`（或反转）。
            let diamond = (|| -> Option<()> {
                let last = block.statements.last()?;
                let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &last.kind
                else {
                    return None;
                };
                let (tested_size, zero_on_true) = try_zero_comparison(condition)?;
                let zero_block_id = if zero_on_true {
                    *true_block
                } else {
                    *false_block
                };
                let alloc_block_id = if zero_on_true {
                    *false_block
                } else {
                    *true_block
                };
                let zero_block = blocks_by_id.get(&zero_block_id)?;
                let alloc_block = blocks_by_id.get(&alloc_block_id)?;
                if predecessor_counts.get(&zero_block.id).copied().unwrap_or(0) != 1
                    || predecessor_counts
                        .get(&alloc_block.id)
                        .copied()
                        .unwrap_or(0)
                        != 1
                {
                    return None;
                }
                let (zero_target, zero_join) = try_zero_arm(zero_block)?;
                let (alloc_target, alloc_size, alloc_join) =
                    try_alloc_arm(alloc_block, &definitions)?;
                if local_id(&zero_target) != local_id(&alloc_target)
                    || zero_join != alloc_join
                    || !same_size_expr(&tested_size, &alloc_size, &definitions)
                {
                    return None;
                }
                let evidence = last.evidence.clone();
                let byte_ptr = byte_pointer_type(&evidence, MemoryRegion::Stack);
                let stack_alloc_expr = SemanticExpression::new(
                    SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("stackalloc"),
                        arguments: Arc::from(vec![alloc_size.clone()]),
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
                    byte_ptr.clone(),
                    evidence.clone(),
                );
                let alloc_target_id = local_id(&alloc_target).unwrap();
                let mut alloc_target_owned = (*alloc_target).clone();
                alloc_target_owned.ty = byte_ptr;
                let mut updated = block.statements.to_vec();
                let last_index = updated.len() - 1;
                updated[last_index] = SemanticStatement::new(
                    SemanticStatementKind::Assign {
                        target: owner_arc(alloc_target_owned),
                        value: owner_arc(stack_alloc_expr),
                    },
                    evidence.clone(),
                );
                updated.push(SemanticStatement::new(
                    SemanticStatementKind::Branch {
                        target_block: alloc_join,
                    },
                    evidence,
                ));
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        updated,
                        block.exception_successors.clone(),
                    ),
                );
                stack_alloc_sizes.insert(alloc_target_id, alloc_size);
                folded += 1;
                Some(())
            })();
            if diamond.is_some() {
                continue;
            }

            // 形态 2：块内条件选择 `p = (size != 0) ? (sp - ((size + 15) & ~15)) : 0`。
            let mut builder: Option<Vec<SemanticStatement>> = None;
            for i in 0..block.statements.len() {
                let (target_id, _cond_size, selected_size, assign_evidence, select_evidence) = {
                    let stmt = &block.statements[i];
                    let SemanticStatementKind::Assign { target, value } = &stmt.kind else {
                        continue;
                    };
                    let Some(target_id) = local_id(target) else {
                        continue;
                    };
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &value.kind
                    else {
                        continue;
                    };
                    if !matches!(name.as_ref(), "cselect" | "ssa.select") || arguments.len() != 3 {
                        continue;
                    }
                    let (cond, when_true, when_false) =
                        (&arguments[0], &arguments[1], &arguments[2]);
                    let Some((cond_size, zero_on_select_true)) = try_zero_comparison(cond) else {
                        continue;
                    };
                    let (zero_arm_expr, alloc_arm_expr) = if zero_on_select_true {
                        (when_true, when_false)
                    } else {
                        (when_false, when_true)
                    };
                    if SemanticConstants::try_int64(zero_arm_expr) != Some(0) {
                        continue;
                    }
                    let Some(selected_size) =
                        try_dynamic_stack_decrement_size(alloc_arm_expr, &definitions)
                    else {
                        continue;
                    };
                    if !same_size_expr(&cond_size, &selected_size, &definitions) {
                        continue;
                    }
                    (
                        target_id,
                        cond_size,
                        selected_size,
                        stmt.evidence.clone(),
                        value.evidence.clone(),
                    )
                };
                let byte_ptr = byte_pointer_type(&assign_evidence, MemoryRegion::Stack);
                let stack_alloc_expr = SemanticExpression::new(
                    SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("stackalloc"),
                        arguments: Arc::from(vec![selected_size.clone()]),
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
                    byte_ptr.clone(),
                    select_evidence,
                );
                let target_owned = {
                    let SemanticStatementKind::Assign { target, .. } = &block.statements[i].kind
                    else {
                        unreachable!()
                    };
                    let mut cloned = (**target).clone();
                    cloned.ty = byte_ptr;
                    cloned
                };
                let builder = builder.get_or_insert_with(|| block.statements.to_vec());
                builder[i] = SemanticStatement::new(
                    SemanticStatementKind::Assign {
                        target: owner_arc(target_owned),
                        value: owner_arc(stack_alloc_expr),
                    },
                    assign_evidence,
                );
                stack_alloc_sizes.insert(target_id, selected_size);
                folded += 1;
            }

            if let Some(stmts) = builder {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        stmts,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if folded == 0 {
            return (method, folded);
        }

        let current = SemanticReachability::keep_reachable(&method, &rewritten);

        // 第 2 步：移除 stackalloc 之后的 `.locals init` `call.memset(p, 0, size)`（C# stackalloc 已零初始化），
        // 并同步把引用该局部处的类型更新为 `byte*`。
        let mut retyped_blocks: Vec<SemanticBlock> = Vec::with_capacity(current.blocks.len());
        for block in &current.blocks {
            let mut out_stmts: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut block_changed = false;
            for stmt in block.statements.iter() {
                let is_dead_memset = match &stmt.kind {
                    SemanticStatementKind::Expression { value }
                        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                            if name.as_ref() == "call.memset" && arguments.len() == 3) =>
                    {
                        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                            &value.kind
                        else {
                            unreachable!()
                        };
                        SemanticConstants::try_int64(&arguments[1]) == Some(0)
                            && match local_id(&peel_copy_cast(&arguments[0], &definitions)) {
                                Some(dst_id) => match stack_alloc_sizes.get(&dst_id) {
                                    Some(alloc_len) => {
                                        same_size_expr(&arguments[2], alloc_len, &definitions)
                                    }
                                    None => false,
                                },
                                None => false,
                            }
                    }
                    _ => false,
                };
                if is_dead_memset {
                    block_changed = true;
                    folded += 1;
                    continue;
                }

                let typed = SemanticExpressionRewrite::statement(
                    stmt,
                    &|expr: Arc<SemanticExpression>| {
                        if let Some(id) = local_id(&expr)
                            && stack_alloc_sizes.contains_key(&id)
                            && !matches!(expr.ty, TypeConstraint::NativePointer { .. })
                        {
                            let mut cloned = (*expr).clone();
                            cloned.ty = byte_pointer_type(&expr.evidence, MemoryRegion::Stack);
                            owner_arc(cloned)
                        } else {
                            expr
                        }
                    },
                    false,
                );
                if typed != *stmt {
                    block_changed = true;
                }
                out_stmts.push(typed);
            }

            retyped_blocks.push(if block_changed {
                SemanticBlock::with_exception_successors(
                    block.id,
                    out_stmts,
                    block.exception_successors.clone(),
                )
            } else {
                block.clone()
            });
        }

        (
            AccessPathFolding::with_blocks(&current, retyped_blocks),
            folded,
        )
    }
}

fn is_range_free_of_aliasing_writes(
    statements: &[SemanticStatement],
    start_index: usize,
    end_index: usize,
    load_idx0: usize,
    load_idx1: usize,
    src_pointer: &SemanticExpression,
) -> bool {
    let src_arc = owner_arc(src_pointer.clone());
    let src_walk = SemanticExpressionWalk::all(Some(&src_arc));
    let src_locals: HashSet<i32> = src_walk
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    let src_params: HashSet<i32> = src_walk
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Parameter { index, .. } => Some(*index),
            _ => None,
        })
        .collect();
    if end_index <= start_index + 1 {
        return true;
    }
    for j in (start_index + 1)..end_index {
        if j == load_idx0 || j == load_idx1 {
            continue;
        }

        let between = &statements[j];
        if matches!(
            &between.kind,
            SemanticStatementKind::StoreIntrinsic { .. }
                | SemanticStatementKind::MemoryFence { .. }
                | SemanticStatementKind::Throw { .. }
        ) {
            return false;
        }

        if let SemanticStatementKind::Assign { target, .. } = &between.kind {
            match &target.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if src_locals.contains(id) {
                        return false;
                    }
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    if src_params.contains(index) {
                        return false;
                    }
                }
                _ => {
                    // 字段 / 数组元素 / 解引用写可能与源缓冲区别名。
                    return false;
                }
            }
        }

        if SemanticExpressionWalk::roots(between)
            .iter()
            .any(|root| EvaluationEffects::writes_memory(root))
        {
            return false;
        }
    }

    true
}

#[allow(clippy::too_many_arguments)]
fn rewrite_unmanaged_statement(
    statement: SemanticStatement,
    pointer_locals: &HashSet<i32>,
    hint_width: i32,
    expected_type: Option<TypeConstraint>,
    compound_loads: &CompoundLoads,
    lowered_compound_sources: &RefCell<HashSet<i32>>,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> SemanticStatement {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            let t = rewrite_unmanaged_tree(
                target.clone(),
                pointer_locals,
                0,
                None,
                compound_loads,
                Some(lowered_compound_sources),
                lookup,
                context,
            );
            let v = rewrite_unmanaged_tree(
                value.clone(),
                pointer_locals,
                hint_width,
                expected_type.clone(),
                compound_loads,
                Some(lowered_compound_sources),
                lookup,
                context,
            );
            if Arc::ptr_eq(&t, target) && Arc::ptr_eq(&v, value) {
                statement
            } else {
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: t,
                        value: v,
                    },
                    evidence: statement.evidence.clone(),
                }
            }
        }
        SemanticStatementKind::Return {
            value: Some(returned),
        } => {
            let v = rewrite_unmanaged_tree(
                returned.clone(),
                pointer_locals,
                hint_width,
                expected_type.clone(),
                compound_loads,
                Some(lowered_compound_sources),
                lookup,
                context,
            );
            if Arc::ptr_eq(&v, returned) {
                statement
            } else {
                SemanticStatement {
                    kind: SemanticStatementKind::Return { value: Some(v) },
                    evidence: statement.evidence.clone(),
                }
            }
        }
        SemanticStatementKind::Expression { value } => {
            let v = rewrite_unmanaged_tree(
                value.clone(),
                pointer_locals,
                hint_width,
                None,
                compound_loads,
                Some(lowered_compound_sources),
                lookup,
                context,
            );
            if Arc::ptr_eq(&v, value) {
                statement
            } else {
                SemanticStatement {
                    kind: SemanticStatementKind::Expression { value: v },
                    evidence: statement.evidence.clone(),
                }
            }
        }
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => {
            let c = rewrite_unmanaged_tree(
                condition.clone(),
                pointer_locals,
                0,
                None,
                compound_loads,
                Some(lowered_compound_sources),
                lookup,
                context,
            );
            if Arc::ptr_eq(&c, condition) {
                statement
            } else {
                SemanticStatement {
                    kind: SemanticStatementKind::ConditionalBranch {
                        condition: c,
                        true_block: *true_block,
                        false_block: *false_block,
                    },
                    evidence: statement.evidence.clone(),
                }
            }
        }
        SemanticStatementKind::Throw {
            value,
            runtime_raised,
            is_rethrow,
        } => {
            let v = rewrite_unmanaged_tree(
                value.clone(),
                pointer_locals,
                0,
                None,
                compound_loads,
                Some(lowered_compound_sources),
                lookup,
                context,
            );
            if Arc::ptr_eq(&v, value) {
                statement
            } else {
                SemanticStatement {
                    kind: SemanticStatementKind::Throw {
                        value: v,
                        runtime_raised: *runtime_raised,
                        is_rethrow: *is_rethrow,
                    },
                    evidence: statement.evidence.clone(),
                }
            }
        }
        _ => SemanticExpressionRewrite::statement(
            &statement,
            &|expr: Arc<SemanticExpression>| {
                rewrite_unmanaged_expr(
                    expr,
                    pointer_locals,
                    hint_width,
                    expected_type.clone(),
                    Some(compound_loads),
                    Some(lowered_compound_sources),
                    lookup,
                    context,
                )
            },
            false,
        ),
    }
}

/// 自顶向下传递 `NewObject` / `Call` 形参期望类型后再改写子表达式，确保内嵌在
/// `return new Vector3(load.compound_part(lr, 0), …)` 里的非托管指针读看到精确的 `float` 消费类型而非外层的 `Vector3`。
#[allow(clippy::too_many_arguments)]
fn rewrite_unmanaged_tree(
    expression: Arc<SemanticExpression>,
    pointer_locals: &HashSet<i32>,
    hint_width: i32,
    expected_type: Option<TypeConstraint>,
    compound_loads: &CompoundLoads,
    lowered_compound_sources: Option<&RefCell<HashSet<i32>>>,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Arc<SemanticExpression> {
    match &expression.kind {
        SemanticExpressionKind::NewObject { arguments, .. } if !arguments.is_empty() => {
            let param_types = resolve_new_object_param_types(&expression, lookup, context);
            let mut builder: Option<Vec<SemanticExpression>> = None;
            for idx in 0..arguments.len() {
                let arg_arc = owner_arc(arguments[idx].clone());
                let arg_expected = if !param_types.is_empty() && idx < param_types.len() {
                    Some(param_types[idx].clone())
                } else {
                    None
                };
                let rewritten_arg = rewrite_unmanaged_tree(
                    arg_arc.clone(),
                    pointer_locals,
                    0,
                    arg_expected,
                    compound_loads,
                    lowered_compound_sources,
                    lookup,
                    context,
                );
                if !Arc::ptr_eq(&rewritten_arg, &arg_arc) {
                    let builder = builder.get_or_insert_with(|| arguments.to_vec());
                    builder[idx] = (*rewritten_arg).clone();
                }
            }

            match builder {
                None => expression,
                Some(args) => {
                    let SemanticExpressionKind::NewObject {
                        object_type,
                        parameter_types,
                        members,
                        collection_items,
                        ..
                    } = &expression.kind
                    else {
                        unreachable!()
                    };
                    with_kind(
                        &expression,
                        SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: Arc::from(args),
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                    )
                }
            }
        }
        SemanticExpressionKind::Call {
            receiver,
            structure_return,
            hidden_method_info,
            arguments,
            parameter_types,
            ..
        } => {
            let receiver_new = receiver.as_ref().map(|r| {
                rewrite_unmanaged_tree(
                    r.clone(),
                    pointer_locals,
                    0,
                    None,
                    compound_loads,
                    lowered_compound_sources,
                    lookup,
                    context,
                )
            });
            let sret_new = structure_return.as_ref().map(|r| {
                rewrite_unmanaged_tree(
                    r.clone(),
                    pointer_locals,
                    0,
                    None,
                    compound_loads,
                    lowered_compound_sources,
                    lookup,
                    context,
                )
            });
            let hidden_new = hidden_method_info.as_ref().map(|r| {
                rewrite_unmanaged_tree(
                    r.clone(),
                    pointer_locals,
                    0,
                    None,
                    compound_loads,
                    lowered_compound_sources,
                    lookup,
                    context,
                )
            });
            let mut builder: Option<Vec<SemanticExpression>> = None;
            for idx in 0..arguments.len() {
                let arg_arc = owner_arc(arguments[idx].clone());
                let arg_expected = if !parameter_types.is_empty() && idx < parameter_types.len() {
                    Some(parameter_types[idx].clone())
                } else {
                    None
                };
                let rewritten_arg = rewrite_unmanaged_tree(
                    arg_arc.clone(),
                    pointer_locals,
                    0,
                    arg_expected,
                    compound_loads,
                    lowered_compound_sources,
                    lookup,
                    context,
                );
                if !Arc::ptr_eq(&rewritten_arg, &arg_arc) {
                    let builder = builder.get_or_insert_with(|| arguments.to_vec());
                    builder[idx] = (*rewritten_arg).clone();
                }
            }

            if builder.is_none()
                && option_arc_ptr_eq(&receiver_new, receiver)
                && option_arc_ptr_eq(&sret_new, structure_return)
                && option_arc_ptr_eq(&hidden_new, hidden_method_info)
            {
                expression
            } else {
                let SemanticExpressionKind::Call {
                    method,
                    display_name,
                    dispatch,
                    parameter_types: param_types,
                    inlined_accessor,
                    inlined_field,
                    runtime_method_stack_offset,
                    generic_arguments_proven,
                    instance_value_return,
                    usage_instance,
                    receiver_read,
                    limited_argument,
                    is_fully_shared_callee,
                    shared_generic_pointer_param_mask,
                    ..
                } = &expression.kind
                else {
                    unreachable!()
                };
                with_kind(
                    &expression,
                    SemanticExpressionKind::Call {
                        method: method.clone(),
                        display_name: display_name.clone(),
                        receiver: receiver_new,
                        arguments: match builder {
                            None => arguments.clone(),
                            Some(args) => Arc::from(args),
                        },
                        dispatch: *dispatch,
                        parameter_types: param_types.clone(),
                        structure_return: sret_new,
                        inlined_accessor: *inlined_accessor,
                        inlined_field: inlined_field.clone(),
                        hidden_method_info: hidden_new,
                        runtime_method_stack_offset: *runtime_method_stack_offset,
                        generic_arguments_proven: *generic_arguments_proven,
                        instance_value_return: instance_value_return.clone(),
                        usage_instance: usage_instance.clone(),
                        receiver_read: *receiver_read,
                        limited_argument: *limited_argument,
                        is_fully_shared_callee: *is_fully_shared_callee,
                        shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                    },
                )
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            let new_left = rewrite_unmanaged_tree(
                left.clone(),
                pointer_locals,
                0,
                None,
                compound_loads,
                lowered_compound_sources,
                lookup,
                context,
            );
            let new_right = rewrite_unmanaged_tree(
                right.clone(),
                pointer_locals,
                0,
                None,
                compound_loads,
                lowered_compound_sources,
                lookup,
                context,
            );
            if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                expression
            } else {
                with_kind(
                    &expression,
                    SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: new_left,
                        right: new_right,
                    },
                )
            }
        }
        SemanticExpressionKind::Unary { operator, operand } => {
            let inner_expected = if operator.as_ref() == "cast" {
                Some(expression.ty.clone())
            } else {
                None
            };
            let new_operand = rewrite_unmanaged_tree(
                operand.clone(),
                pointer_locals,
                0,
                inner_expected,
                compound_loads,
                lowered_compound_sources,
                lookup,
                context,
            );
            if Arc::ptr_eq(&new_operand, operand) {
                expression
            } else {
                with_kind(
                    &expression,
                    SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: new_operand,
                    },
                )
            }
        }
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static,
        } => {
            let new_receiver = rewrite_unmanaged_tree(
                receiver.clone(),
                pointer_locals,
                0,
                None,
                compound_loads,
                lowered_compound_sources,
                lookup,
                context,
            );
            if Arc::ptr_eq(&new_receiver, receiver) {
                expression
            } else {
                with_kind(
                    &expression,
                    SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: Some(new_receiver),
                        is_static: *is_static,
                    },
                )
            }
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } => {
            let new_array = rewrite_unmanaged_tree(
                array.clone(),
                pointer_locals,
                0,
                None,
                compound_loads,
                lowered_compound_sources,
                lookup,
                context,
            );
            let new_index = rewrite_unmanaged_tree(
                index.clone(),
                pointer_locals,
                0,
                None,
                compound_loads,
                lowered_compound_sources,
                lookup,
                context,
            );
            let new_second = second.as_ref().map(|sec| {
                rewrite_unmanaged_tree(
                    sec.clone(),
                    pointer_locals,
                    0,
                    None,
                    compound_loads,
                    lowered_compound_sources,
                    lookup,
                    context,
                )
            });
            if Arc::ptr_eq(&new_array, array)
                && Arc::ptr_eq(&new_index, index)
                && option_arc_ptr_eq(&new_second, second)
            {
                expression
            } else {
                with_kind(
                    &expression,
                    SemanticExpressionKind::ArrayElement {
                        array: new_array,
                        index: new_index,
                        second: new_second,
                        extra_indices: extra_indices.clone(),
                    },
                )
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic { .. } => {
            let direct = rewrite_unmanaged_expr(
                expression.clone(),
                pointer_locals,
                hint_width,
                expected_type.clone(),
                Some(compound_loads),
                lowered_compound_sources,
                lookup,
                context,
            );
            if !Arc::ptr_eq(&direct, &expression) {
                return direct;
            }

            let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name,
                arguments,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
            } = &expression.kind
            else {
                unreachable!()
            };
            let mut builder: Option<Vec<SemanticExpression>> = None;
            for idx in 0..arguments.len() {
                let arg_arc = owner_arc(arguments[idx].clone());
                let rewritten_arg = rewrite_unmanaged_tree(
                    arg_arc.clone(),
                    pointer_locals,
                    0,
                    None,
                    compound_loads,
                    lowered_compound_sources,
                    lookup,
                    context,
                );
                if !Arc::ptr_eq(&rewritten_arg, &arg_arc) {
                    let builder = builder.get_or_insert_with(|| arguments.to_vec());
                    builder[idx] = (*rewritten_arg).clone();
                }
            }

            let Some(args) = builder else {
                return expression;
            };
            let updated = with_kind(
                &expression,
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(args),
                    access: access.clone(),
                    is_slot_address: *is_slot_address,
                    access_width: *access_width,
                    structure_return: structure_return.clone(),
                    calls_resolved_method: *calls_resolved_method,
                    float_registers: float_registers.clone(),
                    argument_registers: argument_registers.clone(),
                    usage_method: usage_method.clone(),
                    usage_field: usage_field.clone(),
                },
            );
            rewrite_unmanaged_expr(
                updated,
                pointer_locals,
                hint_width,
                expected_type,
                Some(compound_loads),
                lowered_compound_sources,
                lookup,
                context,
            )
        }
        _ => expression,
    }
}

#[allow(clippy::too_many_arguments)]
fn rewrite_unmanaged_expr(
    expression: Arc<SemanticExpression>,
    pointer_locals: &HashSet<i32>,
    hint_width: i32,
    expected_type: Option<TypeConstraint>,
    compound_loads: Option<&CompoundLoads>,
    lowered_compound_sources: Option<&RefCell<HashSet<i32>>>,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::NewObject { arguments, .. } = &expression.kind
        && !arguments.is_empty()
    {
        let param_types = resolve_new_object_param_types(&expression, lookup, context);
        if !param_types.is_empty() {
            let mut builder: Option<Vec<SemanticExpression>> = None;
            for idx in 0..arguments.len().min(param_types.len()) {
                let arg_arc = owner_arc(arguments[idx].clone());
                let rewritten_arg = rewrite_unmanaged_expr(
                    arg_arc.clone(),
                    pointer_locals,
                    hint_width,
                    Some(param_types[idx].clone()),
                    compound_loads,
                    lowered_compound_sources,
                    lookup,
                    context,
                );
                if !Arc::ptr_eq(&rewritten_arg, &arg_arc) {
                    let builder = builder.get_or_insert_with(|| arguments.to_vec());
                    builder[idx] = (*rewritten_arg).clone();
                }
            }

            if let Some(args) = builder {
                let SemanticExpressionKind::NewObject {
                    object_type,
                    parameter_types,
                    members,
                    collection_items,
                    ..
                } = &expression.kind
                else {
                    unreachable!()
                };
                return with_kind(
                    &expression,
                    SemanticExpressionKind::NewObject {
                        object_type: object_type.clone(),
                        arguments: Arc::from(args),
                        parameter_types: parameter_types.clone(),
                        members: members.clone(),
                        collection_items: collection_items.clone(),
                    },
                );
            }
        }
    }

    if let SemanticExpressionKind::Call {
        arguments,
        parameter_types,
        ..
    } = &expression.kind
        && !arguments.is_empty()
        && !parameter_types.is_empty()
    {
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for idx in 0..arguments.len().min(parameter_types.len()) {
            let arg_arc = owner_arc(arguments[idx].clone());
            let rewritten_arg = rewrite_unmanaged_expr(
                arg_arc.clone(),
                pointer_locals,
                hint_width,
                Some(parameter_types[idx].clone()),
                compound_loads,
                lowered_compound_sources,
                lookup,
                context,
            );
            if !Arc::ptr_eq(&rewritten_arg, &arg_arc) {
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[idx] = (*rewritten_arg).clone();
            }
        }

        if let Some(args) = builder {
            let SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments: _,
                dispatch,
                parameter_types: param_types,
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
            } = &expression.kind
            else {
                unreachable!()
            };
            return with_kind(
                &expression,
                SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver.clone(),
                    arguments: Arc::from(args),
                    dispatch: *dispatch,
                    parameter_types: param_types.clone(),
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
            );
        }
    }

    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && matches!(
            name.as_ref(),
            "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
        )
        && arguments.len() == 2
        && is_unmanaged_pointer_expr(&arguments[0], pointer_locals)
    {
        return owner_arc(binary_expr(
            "+",
            arguments[0].clone(),
            arguments[1].clone(),
            expression.ty.clone(),
            &expression.evidence,
        ));
    }

    if let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &expression.kind
        && name.as_ref() == "load.compound_part"
        && arguments.len() == 2
        && matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. })
        && compound_loads.is_some()
    {
        let compound_local_id = local_id(&arguments[0]).unwrap();
        let lane_arg = arguments[1].clone();
        if let Some(c_load) = compound_loads.and_then(|loads| loads.get(&compound_local_id))
            && let Some(lane_index) = SemanticConstants::try_int64(&lane_arg)
            && lane_index >= 0
        {
            let c_load = c_load.clone();
            let effective_type = if !matches!(expression.ty, TypeConstraint::Unknown { .. }) {
                Some(expression.ty.clone())
            } else {
                expected_type.clone()
            };
            let tw = effective_type
                .as_ref()
                .map(|t| width_from_type(t, lookup, context))
                .unwrap_or(0);
            let lane_width = if matches!(access_width, 1 | 2 | 4 | 8) {
                *access_width
            } else if matches!(tw, 1 | 2 | 4 | 8) {
                tw
            } else {
                hint_width
            };
            if matches!(lane_width, 1 | 2 | 4 | 8) {
                let evidence = expression.evidence.clone();
                let elem_type = element_type_for_width(
                    lane_width,
                    effective_type.as_ref(),
                    &evidence,
                    lookup,
                    context,
                );
                let lane_delta = lane_index * lane_width as i64;
                let total_offset = add_byte_offset(c_load.offset.as_ref(), lane_delta, &evidence);
                let addr = build_pointer_address(
                    unwrap_pointer_cast(c_load.base_ptr.clone(), pointer_locals),
                    total_offset,
                    elem_type.clone(),
                    &evidence,
                );
                if let Some(lowered) = lowered_compound_sources {
                    lowered.borrow_mut().insert(compound_local_id);
                }
                return owner_arc(array_element_expr(
                    addr,
                    SemanticExpression::constant(
                        ConstValue::I32(0),
                        int_ty(32, Signedness::Signed, &evidence),
                        evidence.clone(),
                    ),
                    elem_type,
                    &evidence,
                ));
            }
        }
    }

    if let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &expression.kind
        && name.as_ref() == "load.unknown"
        && (arguments.len() == 1 || arguments.len() == 2)
        && is_unmanaged_pointer_expr(&arguments[0], pointer_locals)
    {
        let effective_type = if !matches!(expression.ty, TypeConstraint::Unknown { .. }) {
            Some(expression.ty.clone())
        } else {
            expected_type.clone()
        };
        let tw = effective_type
            .as_ref()
            .map(|t| width_from_type(t, lookup, context))
            .unwrap_or(0);
        let width = if matches!(access_width, 1 | 2 | 4 | 8) {
            *access_width
        } else if tw > 0 {
            tw
        } else {
            hint_width
        };
        if matches!(width, 1 | 2 | 4 | 8)
            || (width > 0
                && matches!(effective_type, Some(TypeConstraint::ManagedValue { .. }))
                && UnmanagedPointerTyping::is_element(
                    effective_type.as_ref(),
                    lookup,
                    Some(context),
                ))
        {
            let evidence = expression.evidence.clone();
            let elem_type =
                element_type_for_width(width, effective_type.as_ref(), &evidence, lookup, context);
            let addr = build_pointer_address(
                unwrap_pointer_cast(arguments[0].clone(), pointer_locals),
                if arguments.len() == 2 {
                    Some(arguments[1].clone())
                } else {
                    None
                },
                elem_type.clone(),
                &evidence,
            );
            return owner_arc(array_element_expr(
                addr,
                SemanticExpression::constant(
                    ConstValue::I32(0),
                    int_ty(32, Signedness::Signed, &evidence),
                    evidence.clone(),
                ),
                elem_type,
                &evidence,
            ));
        }
    }

    expression
}

fn resolve_new_object_param_types(
    created: &SemanticExpression,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Vec<TypeConstraint> {
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        parameter_types,
        members,
        ..
    } = &created.kind
    else {
        return Vec::new();
    };

    if !parameter_types.is_empty() {
        return parameter_types.to_vec();
    }

    let Some(lookup) = lookup else {
        return Vec::new();
    };
    if arguments.is_empty() {
        return Vec::new();
    }

    if !members.is_empty() {
        let mut members_types: Vec<TypeConstraint> = Vec::with_capacity(arguments.len());
        for (i, member) in members.iter().enumerate() {
            if i >= arguments.len() {
                break;
            }
            let Some(member_field) =
                lookup.find_instance_field_by_name(object_type, &member.name, Some(context))
            else {
                return Vec::new();
            };
            members_types.push(member_field.ty);
        }
        if members_types.len() != arguments.len() {
            // C# loop is over Arguments.Length and fails when i >= Members.Length.
            if members.len() < arguments.len() {
                return Vec::new();
            }
        }
        return members_types;
    }

    // C# `(lookup as IConstructorSignatureLookup)?.ConstructorParameterTypes(...)`.
    if let Some(ctors) = lookup.constructor_signatures_lookup()
        && let Some(ctor_params) =
            ctors.constructor_parameter_types(object_type, arguments.len() as i32)
        && !ctor_params.is_empty()
    {
        return ctor_params.to_vec();
    }

    // C# `lookup is not IValueTypePartLookup parts || parts.FindInstanceFieldByLayoutIndex(
    // created.ObjectType, created.Arguments.Length, context) is not null` → default.
    if let Some(parts) = lookup.value_type_parts_lookup()
        && parts
            .find_instance_field_by_layout_index(object_type, arguments.len() as i32, Some(context))
            .is_none()
    {
        let mut layout_types = Vec::with_capacity(arguments.len());
        for i in 0..arguments.len() {
            let Some(field) =
                parts.find_instance_field_by_layout_index(object_type, i as i32, Some(context))
            else {
                return Vec::new();
            };
            layout_types.push(field.ty);
        }
        return layout_types;
    }
    Vec::new()
}

fn add_byte_offset(
    base_offset: Option<&SemanticExpression>,
    delta: i64,
    evidence: &EvidenceSet,
) -> Option<SemanticExpression> {
    if delta == 0 {
        return base_offset.cloned();
    }

    let Some(base_offset) = base_offset else {
        return Some(SemanticExpression::constant(
            ConstValue::I64(delta),
            int_ty(64, Signedness::Signed, evidence),
            evidence.clone(),
        ));
    };

    if let Some(known) = SemanticConstants::try_int64(base_offset) {
        let sum = known + delta;
        return if sum == 0 {
            None
        } else {
            Some(SemanticExpression::constant(
                ConstValue::I64(sum),
                int_ty(64, Signedness::Signed, evidence),
                evidence.clone(),
            ))
        };
    }

    Some(binary_expr(
        "+",
        base_offset.clone(),
        SemanticExpression::constant(
            ConstValue::I64(delta),
            int_ty(64, Signedness::Signed, evidence),
            evidence.clone(),
        ),
        int_ty(64, Signedness::Signed, evidence),
        evidence,
    ))
}

#[allow(clippy::too_many_arguments)]
fn resolve_unmanaged_store_element_type(
    store_width: i32,
    val_expr: &SemanticExpression,
    statements: &[SemanticStatement],
    store_index: usize,
    store_base: &SemanticExpression,
    evidence: &EvidenceSet,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Option<TypeConstraint> {
    // 非托管结构体值（如 RpcHeader / NetworkId / Vector3）直接按 *(T*)addr = val 写入。
    if let TypeConstraint::ManagedValue { ty: value_type, .. } = &val_expr.ty
        && UnmanagedPointerTyping::is_element(Some(&val_expr.ty), lookup, Some(context))
        && let Some(lk) = lookup
        && let Some(value_size) = lk.unboxed_instance_size(value_type, Some(context))
        && value_size > 0
        && (store_width <= 0 || store_width == value_size)
    {
        return Some(val_expr.ty.clone());
    }

    let width = infer_access_width(store_width, val_expr, statements, store_index, store_base);
    if matches!(width, 1 | 2 | 4 | 8) {
        Some(element_type_for_width(
            width,
            Some(&val_expr.ty),
            evidence,
            lookup,
            context,
        ))
    } else {
        None
    }
}

fn collect_expected_use_types(
    method: &SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> HashMap<i32, TypeConstraint> {
    let context = method.method.declaring_type.clone();
    // NOTE(port): C# declares `var parts = lookup as IValueTypePartLookup;` here
    // and never uses it in the body; the downcast has no Rust equivalent.
    let mut candidates: HashMap<i32, Option<TypeConstraint>> = HashMap::new();

    fn record(
        candidates: &mut HashMap<i32, Option<TypeConstraint>>,
        expr: &SemanticExpression,
        expected: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) {
        let SemanticExpressionKind::Local { id, .. } = &expr.kind else {
            return;
        };
        if !matches!(expr.ty, TypeConstraint::Unknown { .. }) {
            return;
        }
        if matches!(expected, TypeConstraint::Unknown { .. }) {
            return;
        }
        if !matches!(
            expected,
            TypeConstraint::Float { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::ManagedValue { .. }
        ) {
            return;
        }
        if matches!(expected, TypeConstraint::ManagedValue { .. })
            && !UnmanagedPointerTyping::is_element(Some(expected), lookup, Some(context))
        {
            return;
        }

        let should_clear = match candidates.get(id) {
            Some(Some(existing)) => !TypeConstraintShape::same(Some(existing), Some(expected)),
            _ => false,
        };
        if !candidates.contains_key(id) {
            candidates.insert(*id, Some(expected.clone()));
        } else if should_clear {
            candidates.insert(*id, None);
        }
    }

    for stmt in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Return {
            value: Some(returned),
        } = &stmt.kind
            && !matches!(method.return_type, TypeConstraint::Unknown { .. })
        {
            record(
                &mut candidates,
                returned,
                &method.return_type,
                lookup,
                &context,
            );
        }

        if let SemanticStatementKind::Assign { target, value } = &stmt.kind
            && !matches!(target.ty, TypeConstraint::Unknown { .. })
        {
            let target_ty = target.ty.clone();
            record(&mut candidates, value, &target_ty, lookup, &context);
        }

        for expr in SemanticExpressionWalk::all_statement(stmt) {
            match &expr.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } if !parameter_types.is_empty() => {
                    for i in 0..arguments.len().min(parameter_types.len()) {
                        let expected = parameter_types[i].clone();
                        record(&mut candidates, &arguments[i], &expected, lookup, &context);
                    }
                }
                SemanticExpressionKind::NewObject { arguments, .. } if !arguments.is_empty() => {
                    let new_obj_params = resolve_new_object_param_types(&expr, lookup, &context);
                    if !new_obj_params.is_empty() {
                        for i in 0..arguments.len().min(new_obj_params.len()) {
                            let expected = new_obj_params[i].clone();
                            record(&mut candidates, &arguments[i], &expected, lookup, &context);
                        }
                    }
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if operator.as_ref() == "cast" =>
                {
                    let cast_type = expr.ty.clone();
                    record(&mut candidates, operand, &cast_type, lookup, &context);
                }
                _ => {}
            }
        }
    }

    let mut result: HashMap<i32, TypeConstraint> = HashMap::new();
    for (id, ty) in candidates {
        if let Some(ty) = ty {
            result.insert(id, ty);
        }
    }

    result
}

/// 识别 `fixed (T* p = arr)` 编译出的零分支块：本块给某非托管指针局部 `p` 赋 `0/null` 并直接跳往汇合块 `J`，
/// 而 `J` 的另一前驱块经 `p` 做非托管访存（如 `*(T*)(p + idx) = val`）。
/// clang 在零分支上把 `0 + idx` 代数化简为裸位移 `[idx]`，据此安全还原回 `(byte*)0 + idx`。
fn collect_null_arm_pointer_blocks(
    method: &SemanticMethod,
    pointer_locals: &HashSet<i32>,
) -> HashSet<i32> {
    let mut result: HashSet<i32> = HashSet::new();
    if pointer_locals.is_empty() {
        return result;
    }

    let mut preds: HashMap<i32, Vec<SemanticBlock>> = HashMap::new();
    for block in &method.blocks {
        if let Some(SemanticStatementKind::Branch { target_block }) =
            block.statements.last().map(|s| &s.kind)
        {
            preds.entry(*target_block).or_default().push(block.clone());
        }
    }

    // 若某块把非托管指针局部置 0/null 并跳往汇合块 J（直接或经单前驱 φ 边块 B -> Edge(p=0) -> J），
    // 且 J 的另一前驱块经该指针做非托管访存，则 B（以及置零块本身）均属于该 fixed 指针的空分支。
    let sibling_groups: Vec<Vec<SemanticBlock>> = preds.values().cloned().collect();
    for siblings in sibling_groups {
        if siblings.len() < 2 {
            continue;
        }

        for edge in &siblings {
            let mut zeroed: HashSet<i32> = HashSet::new();
            for stmt in edge.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                    && let Some(target_id) = local_id(target)
                    && pointer_locals.contains(&target_id)
                    && (matches!(
                        &value.kind,
                        SemanticExpressionKind::Constant {
                            value: ConstValue::Null,
                            ..
                        }
                    ) || SemanticConstants::try_int64(value) == Some(0))
                {
                    zeroed.insert(target_id);
                }
            }

            if zeroed.is_empty() {
                continue;
            }

            let sibling_uses_pointer = siblings.iter().any(|other| {
                other.id != edge.id
                    && other.statements.iter().any(|stmt| {
                        (matches!(&stmt.kind, SemanticStatementKind::StoreIntrinsic { name, .. }
                            if matches!(name.as_ref(), "store.unknown" | "store.compound"))
                            || matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. }
                                if matches!(target.kind, SemanticExpressionKind::ArrayElement { .. })))
                            && SemanticExpressionWalk::all_statement(stmt)
                                .iter()
                                .any(|loc| matches!(local_id(loc), Some(id) if zeroed.contains(&id)))
                    })
            });
            if !sibling_uses_pointer {
                continue;
            }

            result.insert(edge.id);
            // 若 edge 是纯 SSA φ 拷贝边块（只含局部赋值与结尾无条件跳转）且有唯一前驱 block，一并标记该前驱块。
            if let Some(edge_preds) = preds.get(&edge.id)
                && edge_preds.len() == 1
                && !edge.statements.is_empty()
                && edge.statements[..edge.statements.len() - 1]
                    .iter()
                    .all(|s| matches!(&s.kind, SemanticStatementKind::Assign { target, .. } if matches!(target.kind, SemanticExpressionKind::Local { .. })))
            {
                result.insert(edge_preds[0].id);
            }
        }
    }

    result
}

fn is_null_base_offset_address(
    address: &SemanticExpression,
    extra_offset: Option<&SemanticExpression>,
) -> bool {
    if let Some(extra_offset) = extra_offset
        && SemanticConstants::try_int64(extra_offset).is_none()
    {
        return false;
    }

    // 地址表达式本身必须是整数（如 `this.bufferIndex` 或 `(long)idx`；注意不能拒绝 `this.bufferIndex` 里的接收者 `this`），
    // 且不能含栈帧指针 `sp#`。
    matches!(address.ty, TypeConstraint::Integer { .. })
        && !SemanticExpressionWalk::all(Some(&owner_arc(address.clone())))
            .iter()
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Unknown { reason, .. } if reason.contains("sp#"))
            })
}

fn build_pointer_address(
    base_ptr: SemanticExpression,
    offset: Option<SemanticExpression>,
    elem_type: TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    let byte_ptr_type = byte_pointer_type(evidence, MemoryRegion::UnknownHeap);
    let typed_ptr_type = TypeConstraint::NativePointer {
        pointee: Some(Box::new(elem_type.clone())),
        address_space: MemoryRegion::UnknownHeap,
        evidence: evidence.clone(),
    };

    let byte_addr = if offset.is_none()
        || matches!(
            SemanticConstants::try_int64(offset.as_ref().unwrap()),
            Some(0)
        ) {
        base_ptr
    } else {
        let offset = offset.unwrap();
        let base_as_byte = if is_byte_pointer(&base_ptr.ty) {
            base_ptr
        } else {
            unary_expr("cast", base_ptr, byte_ptr_type.clone(), evidence)
        };
        binary_expr("+", base_as_byte, offset, byte_ptr_type.clone(), evidence)
    };

    match &byte_addr.ty {
        TypeConstraint::NativePointer {
            pointee: Some(existing),
            ..
        } if TypeConstraintShape::same(Some(existing), Some(&elem_type)) => byte_addr,
        _ => unary_expr("cast", byte_addr, typed_ptr_type, evidence),
    }
}

fn is_byte_pointer(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::NativePointer { pointee: Some(pointee), .. }
        if matches!(&**pointee, TypeConstraint::Integer { width: 8, signedness: Signedness::Unsigned, .. }))
}

fn element_type_for_width(
    width: i32,
    hint_type: Option<&TypeConstraint>,
    evidence: &EvidenceSet,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> TypeConstraint {
    if let Some(TypeConstraint::ManagedValue { ty: vt, .. }) = hint_type
        && UnmanagedPointerTyping::is_element(hint_type, lookup, Some(context))
        && let Some(lk) = lookup
        && let Some(vt_size) = lk.unboxed_instance_size(vt, Some(context))
        && vt_size > 0
        && vt_size == width
    {
        return hint_type.unwrap().clone();
    }

    if let Some(TypeConstraint::Integer { width: bits, .. }) = hint_type
        && *bits == width * 8
    {
        return hint_type.unwrap().clone();
    }

    if let Some(TypeConstraint::Enum { underlying, .. }) = hint_type
        && matches!(&**underlying, TypeConstraint::Integer { width: enum_bits, .. } if *enum_bits == width * 8)
    {
        return hint_type.unwrap().clone();
    }

    match (width, hint_type) {
        (4, Some(TypeConstraint::Float { width: 32, .. })) => hint_type.unwrap().clone(),
        (8, Some(TypeConstraint::Float { width: 64, .. })) => hint_type.unwrap().clone(),
        (1, _) => int_ty(8, Signedness::Unsigned, evidence),
        (2, _) => int_ty(16, Signedness::Unsigned, evidence),
        (4, _) => int_ty(32, Signedness::Unsigned, evidence),
        _ => int_ty(64, Signedness::Unsigned, evidence),
    }
}

fn width_from_type(
    ty: &TypeConstraint,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> i32 {
    match ty {
        TypeConstraint::Integer { width: 8, .. } => 1,
        TypeConstraint::Integer { width: 16, .. } => 2,
        TypeConstraint::Integer { width: 32, .. } => 4,
        TypeConstraint::Integer { width: 64, .. } => 8,
        TypeConstraint::Enum { underlying, .. } => match &**underlying {
            TypeConstraint::Integer { width: bits, .. } if matches!(*bits, 8 | 16 | 32 | 64) => {
                *bits / 8
            }
            _ => 0,
        },
        TypeConstraint::Float { width: 32, .. } => 4,
        TypeConstraint::Float { width: 64, .. } => 8,
        TypeConstraint::ManagedValue { ty: vt, .. } => {
            if UnmanagedPointerTyping::is_element(Some(ty), lookup, Some(context))
                && let Some(lk) = lookup
                && let Some(size) = lk.unboxed_instance_size(vt, Some(context))
                && size > 0
            {
                size
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn infer_access_width(
    store_width: i32,
    stored_value: &SemanticExpression,
    statements: &[SemanticStatement],
    store_index: usize,
    store_base: &SemanticExpression,
) -> i32 {
    if matches!(store_width, 1 | 2 | 4 | 8) {
        return store_width;
    }

    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, access_width, ..
    } = &stored_value.kind
        && name.as_ref() == "load.unknown"
        && matches!(access_width, 1 | 2 | 4 | 8)
    {
        return *access_width;
    }

    let default_context = TypeKey::default();
    let tw = width_from_type(&stored_value.ty, None, &default_context);
    if matches!(tw, 1 | 2 | 4 | 8) {
        return tw;
    }

    infer_stride_width(statements, store_index, store_base)
}

/// 同块紧邻的写回步长（`arm64.store_writeback(ptr, 1/2/4/8)` 或 `ptr = ptr + 1/2/4/8`）直接反映该次逐元素访问的字节宽。
fn infer_stride_width(
    statements: &[SemanticStatement],
    index: usize,
    ptr: &SemanticExpression,
) -> i32 {
    let Some(local) = local_id(ptr) else {
        return 0;
    };
    if statements.is_empty() {
        return 0;
    }

    let start = index.saturating_sub(3);
    let end = (statements.len() - 1).min(index + 3);
    for j in start..=end {
        if let SemanticStatementKind::Assign { value: rhs, .. } = &statements[j].kind {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &rhs.kind
                && matches!(
                    name.as_ref(),
                    "arm64.store_writeback" | "arm64.load_writeback"
                )
                && arguments.len() == 2
                && local_id(&arguments[0]) == Some(local)
                && let Some(wb_delta) = SemanticConstants::try_int64(&arguments[1])
                && matches!(wb_delta, 1 | 2 | 4 | 8)
            {
                return wb_delta as i32;
            }

            if let SemanticExpressionKind::Binary {
                operator,
                left: l,
                right: r,
            } = &rhs.kind
                && operator.as_ref() == "+"
            {
                if local_id(l) == Some(local)
                    && let Some(rd) = SemanticConstants::try_int64(r)
                    && matches!(rd, 1 | 2 | 4 | 8)
                {
                    return rd as i32;
                }

                if local_id(r) == Some(local)
                    && let Some(ld) = SemanticConstants::try_int64(l)
                    && matches!(ld, 1 | 2 | 4 | 8)
                {
                    return ld as i32;
                }
            }
        }
    }

    0
}

fn find_compound_load_in_block(
    stmts: &[SemanticStatement],
    before_index: usize,
    local_id: i32,
    pointer_locals: &HashSet<i32>,
) -> Option<(usize, SemanticExpression, i64)> {
    let mut j = before_index;
    while j > 0 {
        j -= 1;
        if let SemanticStatementKind::Assign { target, value } = &stmts[j].kind
            && local_id_of(target) == Some(local_id)
            && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "load.compound" && arguments.len() == 2)
        {
            let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind else {
                unreachable!()
            };
            if is_unmanaged_pointer_expr(&arguments[0], pointer_locals)
                && let Some(offset) = SemanticConstants::try_int64(&arguments[1])
            {
                return Some((j, arguments[0].clone(), offset));
            }
        }
    }
    None
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    local_id(expression)
}

fn make_copy_block_unaligned(
    dst: SemanticExpression,
    src: SemanticExpression,
    byte_count: u32,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    make_copy_block_unaligned_expr(
        dst,
        src,
        SemanticExpression::constant(
            ConstValue::U32(byte_count),
            int_ty(32, Signedness::Unsigned, evidence),
            evidence.clone(),
        ),
        evidence,
    )
}

fn make_copy_block_unaligned_expr(
    dst: SemanticExpression,
    src: SemanticExpression,
    byte_count: SemanticExpression,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    let void_key = TypeKey::new("mscorlib.dll", "System", "Void");
    // CSharpTypeRenderer 把 NativePointer(Void) 写成 nint（不能隐式传给 Unsafe.CopyBlockUnaligned(void*, void*, uint)），
    // 而 byte* 在 C# 中可隐式转为 void* 且表达字节块语义更直接。
    let byte_ptr = byte_pointer_type(evidence, MemoryRegion::UnknownHeap);
    let u32_ty = int_ty(32, Signedness::Unsigned, evidence);
    let dst_cast = if is_byte_pointer(&dst.ty) {
        dst
    } else {
        unary_expr("cast", dst, byte_ptr.clone(), evidence)
    };
    let src_cast = if is_byte_pointer(&src.ty) {
        src
    } else {
        unary_expr("cast", src, byte_ptr.clone(), evidence)
    };
    let count_cast = if matches!(
        byte_count.ty,
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Unsigned,
            ..
        }
    ) {
        byte_count
    } else {
        unary_expr("cast", byte_count, u32_ty.clone(), evidence)
    };
    let call = call_expr(
        method_key(unsafe_type_key(), "CopyBlockUnaligned", 0, Vec::new()),
        "Unsafe.CopyBlockUnaligned",
        vec![dst_cast, src_cast, count_cast],
        TypeConstraint::ManagedValue {
            ty: void_key,
            evidence: evidence.clone(),
        },
        vec![byte_ptr.clone(), byte_ptr.clone(), u32_ty],
        evidence,
        false,
    );
    SemanticStatement::new(
        SemanticStatementKind::Expression {
            value: owner_arc(call),
        },
        evidence.clone(),
    )
}

fn make_init_block_unaligned_expr(
    dst: SemanticExpression,
    fill_value: SemanticExpression,
    byte_count: SemanticExpression,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    let void_key = TypeKey::new("mscorlib.dll", "System", "Void");
    let byte_ptr = byte_pointer_type(evidence, MemoryRegion::UnknownHeap);
    let u8_ty = int_ty(8, Signedness::Unsigned, evidence);
    let u32_ty = int_ty(32, Signedness::Unsigned, evidence);
    let dst_cast = if is_byte_pointer(&dst.ty) {
        dst
    } else {
        unary_expr("cast", dst, byte_ptr.clone(), evidence)
    };
    let val_cast = if matches!(
        fill_value.ty,
        TypeConstraint::Integer {
            width: 8,
            signedness: Signedness::Unsigned,
            ..
        }
    ) {
        fill_value
    } else {
        unary_expr("cast", fill_value, u8_ty.clone(), evidence)
    };
    let count_cast = if matches!(
        byte_count.ty,
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Unsigned,
            ..
        }
    ) {
        byte_count
    } else {
        unary_expr("cast", byte_count, u32_ty.clone(), evidence)
    };
    let call = call_expr(
        method_key(unsafe_type_key(), "InitBlockUnaligned", 0, Vec::new()),
        "Unsafe.InitBlockUnaligned",
        vec![dst_cast, val_cast, count_cast],
        TypeConstraint::ManagedValue {
            ty: void_key,
            evidence: evidence.clone(),
        },
        vec![byte_ptr, u8_ty, u32_ty],
        evidence,
        false,
    );
    SemanticStatement::new(
        SemanticStatementKind::Expression {
            value: owner_arc(call),
        },
        evidence.clone(),
    )
}

fn collect_unmanaged_pointer_locals(method: &SemanticMethod) -> HashSet<i32> {
    let mut defs: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
    for stmt in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Assign { target, value } = &stmt.kind
            && let Some(target_id) = local_id(target)
        {
            defs.entry(target_id).or_default().push((**value).clone());
        }
    }

    let mut pointers: HashSet<i32> = HashSet::new();
    for stmt in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        for node in SemanticExpressionWalk::all_statement(stmt) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && is_unmanaged_pointer_type(&node.ty)
            {
                pointers.insert(*id);
            }
        }
    }

    let mut rejected: HashSet<i32> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        let ids: Vec<i32> = defs.keys().copied().collect();
        for id in ids {
            if rejected.contains(&id) || pointers.contains(&id) {
                continue;
            }

            let values = defs.get(&id).cloned().unwrap_or_default();
            let mut has_seed = false;
            let mut all_compatible = true;
            for v in &values {
                let k = classify_pointer_expr(v, &pointers, &defs, &rejected);
                if k == 0 {
                    all_compatible = false;
                    break;
                }

                if k == 2 {
                    has_seed = true;
                }
            }

            if !all_compatible {
                rejected.insert(id);
                changed = true;
            } else if has_seed {
                pointers.insert(id);
                changed = true;
            }
        }
    }

    pointers
}

// 0 = not pointer, 1 = pending/null, 2 = confirmed unmanaged pointer
fn classify_pointer_expr(
    expr: &SemanticExpression,
    pointers: &HashSet<i32>,
    defs: &HashMap<i32, Vec<SemanticExpression>>,
    rejected: &HashSet<i32>,
) -> i32 {
    if is_unmanaged_pointer_type(&expr.ty) {
        return 2;
    }

    match &expr.kind {
        SemanticExpressionKind::Constant { value, .. }
            if matches!(value, ConstValue::Null)
                || SemanticConstants::try_int64(expr) == Some(0) =>
        {
            1
        }
        SemanticExpressionKind::Local { id, .. } => {
            if pointers.contains(id) {
                2
            } else if rejected.contains(id) {
                0
            } else if defs.contains_key(id) {
                1
            } else {
                0
            }
        }
        SemanticExpressionKind::Call { method, .. } => {
            if matches!(method, Some(key) if matches!(key.name.as_ref(), "AddrOfPinnedObject" | "AsPointer" | "ToPointer"))
            {
                2
            } else {
                0
            }
        }
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "cast" | "zero_extend" | "sign_extend" | "copy"
            ) && matches!(
                expr.ty,
                TypeConstraint::Integer { width: 64, .. }
                    | TypeConstraint::NativePointer { .. }
                    | TypeConstraint::Unknown { .. }
            ) =>
        {
            classify_pointer_expr(operand, pointers, defs, rejected)
        }
        SemanticExpressionKind::Binary {
            operator,
            left: l,
            right: r,
        } if matches!(operator.as_ref(), "+" | "-") => {
            let lk = classify_pointer_expr(l, pointers, defs, rejected);
            let rk = classify_pointer_expr(r, pointers, defs, rejected);
            if lk > 0
                && rk == 0
                && matches!(
                    r.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Unknown { .. }
                        | TypeConstraint::Enum { .. }
                )
            {
                return lk;
            }

            if operator.as_ref() == "+"
                && rk > 0
                && lk == 0
                && matches!(
                    l.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Unknown { .. }
                        | TypeConstraint::Enum { .. }
                )
            {
                return rk;
            }

            0
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "ptr.add"
                | "arm64.add"
                | "ptr.subtract"
                | "arm64.sub"
                | "arm64.store_writeback"
                | "arm64.load_writeback"
                | "arm64.address_writeback"
        ) && arguments.len() == 2 =>
        {
            let (a, b) = (&arguments[0], &arguments[1]);
            let ak = classify_pointer_expr(a, pointers, defs, rejected);
            let bk = classify_pointer_expr(b, pointers, defs, rejected);
            if ak > 0
                && bk == 0
                && matches!(
                    b.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Unknown { .. }
                        | TypeConstraint::Enum { .. }
                )
            {
                return ak;
            }

            if !matches!(name.as_ref(), "ptr.subtract" | "arm64.sub")
                && bk > 0
                && ak == 0
                && matches!(
                    a.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Unknown { .. }
                        | TypeConstraint::Enum { .. }
                )
            {
                return bk;
            }

            0
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
            let tk = classify_pointer_expr(&arguments[1], pointers, defs, rejected);
            let fk = classify_pointer_expr(&arguments[2], pointers, defs, rejected);
            if tk == 0 || fk == 0 {
                return 0;
            }

            tk.max(fk)
        }
        _ => 0,
    }
}

fn is_unmanaged_pointer_expr(expr: &SemanticExpression, pointer_locals: &HashSet<i32>) -> bool {
    if is_unmanaged_pointer_type(&expr.ty) {
        return true;
    }
    match &expr.kind {
        SemanticExpressionKind::Local { id, .. } => pointer_locals.contains(id),
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "cast" | "zero_extend" | "sign_extend" | "copy"
            ) =>
        {
            is_unmanaged_pointer_expr(operand, pointer_locals)
        }
        SemanticExpressionKind::Binary {
            operator,
            left: l,
            right: r,
        } if matches!(operator.as_ref(), "+" | "-") => {
            is_unmanaged_pointer_expr(l, pointer_locals)
                || is_unmanaged_pointer_expr(r, pointer_locals)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
        ) && arguments.len() == 2 =>
        {
            is_unmanaged_pointer_expr(&arguments[0], pointer_locals)
                || is_unmanaged_pointer_expr(&arguments[1], pointer_locals)
        }
        _ => false,
    }
}

fn is_unmanaged_pointer_type(ty: &TypeConstraint) -> bool {
    match ty {
        TypeConstraint::NativePointer { .. } => true,
        TypeConstraint::ManagedValue { ty: key, .. } => {
            key.namespace.as_ref() == "System" && matches!(key.name.as_ref(), "IntPtr" | "UIntPtr")
        }
        _ => false,
    }
}

fn count_local_uses(method: &SemanticMethod) -> HashMap<i32, i32> {
    let mut counts: HashMap<i32, i32> = HashMap::new();
    for stmt in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        let target: Option<Arc<SemanticExpression>> = match &stmt.kind {
            SemanticStatementKind::Assign { target, .. }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Some(target.clone())
            }
            _ => None,
        };
        for loc in SemanticExpressionWalk::all_statement(stmt) {
            let is_target = target.as_ref().is_some_and(|t| Arc::ptr_eq(&loc, t));
            if !is_target && let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                *counts.entry(*id).or_insert(0) += 1;
            }
        }
    }

    counts
}

fn rewrite_expression(
    expression: Arc<SemanticExpression>,
    offset_to_string_data_locals: &HashSet<i32>,
    non_root_array_locals: &HashSet<i32>,
    allow_struct_array_pointer: bool,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Arc<SemanticExpression> {
    // 若外层残留了对刚生成的非托管指针的无效 ManagedReference 强转（如 (string)(byte*)Unsafe.AsPointer<char>(...)），直接剥掉，
    // 避免下游 UnmanagedPointerTyping 被外层 string 类型挡住。
    if let SemanticExpressionKind::Unary {
        operator,
        operand: cast_inner,
    } = &expression.kind
        && matches!(operator.as_ref(), "cast" | "copy")
        && matches!(expression.ty, TypeConstraint::ManagedReference { .. })
        && matches!(cast_inner.ty, TypeConstraint::NativePointer { .. })
    {
        return cast_inner.clone();
    }

    if let Some(str_expr) = try_string_data_base(&expression, offset_to_string_data_locals) {
        return owner_arc(make_string_data_byte_pointer(
            str_expr,
            &expression.evidence,
        ));
    }

    let Some((array, byte_offset)) = try_array_data_base(
        &expression,
        non_root_array_locals,
        allow_struct_array_pointer,
    ) else {
        return expression;
    };

    let Some((element_key, element_type, is_primitive)) =
        resolve_element_type(&array.ty, &expression.evidence, lookup, context)
    else {
        return expression;
    };

    // 多字段值类型数组（如 Vector4[] / Vector2[]）：仅在流向真正的非托管指针消费者（void*/T*/memcpy）时才改写为 byte*，
    // 否则保留托管数组地址给结构化层的 switch/phi 折叠还原成 knot[i].x/.y/.z/.w（避免截断 SplineHelpers / MUI_setup_SliceCorners）。
    if !is_primitive && !allow_struct_array_pointer {
        return expression;
    }

    let evidence = expression.evidence.clone();
    let zero = SemanticExpression::constant(
        ConstValue::I32(0),
        int_ty(32, Signedness::Signed, &evidence),
        evidence.clone(),
    );
    let first_element = array_element_expr(array, zero, element_type.clone(), &evidence);
    let raw_void_ptr = TypeConstraint::NativePointer {
        pointee: None,
        address_space: MemoryRegion::UnknownHeap,
        evidence: evidence.clone(),
    };
    let as_pointer = call_expr(
        method_key(unsafe_type_key(), "AsPointer", 1, vec![element_key.clone()]),
        "Unsafe.AsPointer",
        vec![first_element],
        raw_void_ptr,
        vec![managed_by_ref(element_key, &evidence)],
        &evidence,
        true,
    );

    let byte_ptr = byte_pointer_type(&evidence, MemoryRegion::UnknownHeap);
    let base_pointer = unary_expr("cast", as_pointer, byte_ptr.clone(), &evidence);
    owner_arc(match byte_offset {
        None => base_pointer,
        Some(byte_offset) => binary_expr("+", base_pointer, byte_offset, byte_ptr, &evidence),
    })
}

fn make_string_data_byte_pointer(
    str_expr: SemanticExpression,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    let span_type = TypeConstraint::ManagedValue {
        ty: read_only_span_char_key(),
        evidence: evidence.clone(),
    };
    let str_type = TypeConstraint::ManagedReference {
        ty: Some(TypeKey::new("mscorlib.dll", "System", "String")),
        evidence: evidence.clone(),
    };
    let as_span = call_expr(
        method_key(memory_extensions_type_key(), "AsSpan", 0, Vec::new()),
        "MemoryExtensions.AsSpan",
        vec![str_expr],
        span_type.clone(),
        vec![str_type],
        evidence,
        false,
    );
    let get_ref = call_expr(
        method_key(
            memory_marshal_type_key(),
            "GetReference",
            1,
            vec![char_key()],
        ),
        "MemoryMarshal.GetReference",
        vec![as_span],
        managed_by_ref(char_key(), evidence),
        vec![span_type.clone()],
        evidence,
        true,
    );
    let raw_void_ptr = TypeConstraint::NativePointer {
        pointee: None,
        address_space: MemoryRegion::UnknownHeap,
        evidence: evidence.clone(),
    };
    let as_pointer = call_expr(
        method_key(unsafe_type_key(), "AsPointer", 1, vec![char_key()]),
        "Unsafe.AsPointer",
        vec![get_ref],
        raw_void_ptr,
        vec![managed_by_ref(char_key(), evidence)],
        evidence,
        true,
    );
    let byte_ptr = byte_pointer_type(evidence, MemoryRegion::UnknownHeap);
    unary_expr("cast", as_pointer, byte_ptr, evidence)
}

fn try_string_data_base(
    expression: &SemanticExpression,
    offset_locals: &HashSet<i32>,
) -> Option<SemanticExpression> {
    let (left, right): (&SemanticExpression, &SemanticExpression) = match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
            (&arguments[0], &arguments[1])
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => (left, right),
        _ => return None,
    };

    if let Some(s_left) = is_string_expr(left)
        && is_offset_to_string_data(right, offset_locals)
    {
        return Some(s_left);
    }

    if let Some(s_right) = is_string_expr(right)
        && is_offset_to_string_data(left, offset_locals)
    {
        return Some(s_right);
    }

    None
}

fn is_string_expr(expr: &SemanticExpression) -> Option<SemanticExpression> {
    let mut cur = expr.clone();
    while let SemanticExpressionKind::Unary { operator, operand } = &cur.kind {
        if !matches!(
            operator.as_ref(),
            "cast" | "zero_extend" | "sign_extend" | "copy"
        ) {
            break;
        }
        cur = (**operand).clone();
    }

    if matches!(&cur.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
        if key.namespace.as_ref() == "System" && key.name.as_ref() == "String")
    {
        Some(cur)
    } else {
        None
    }
}

fn is_offset_to_string_data(expr: &SemanticExpression, offset_locals: &HashSet<i32>) -> bool {
    let mut cur = expr.clone();
    while let SemanticExpressionKind::Unary { operator, operand } = &cur.kind {
        if !matches!(
            operator.as_ref(),
            "cast" | "zero_extend" | "sign_extend" | "copy"
        ) {
            break;
        }
        cur = (**operand).clone();
    }

    matches!(&cur.kind, SemanticExpressionKind::Call { method: Some(key), .. }
        if key.declaring_type.namespace.as_ref() == "System.Runtime.CompilerServices"
            && key.declaring_type.name.as_ref() == "RuntimeHelpers"
            && key.name.as_ref() == "get_OffsetToStringData")
        || matches!(local_id(&cur), Some(id) if offset_locals.contains(&id))
}

fn collect_offset_to_string_data_locals(method: &SemanticMethod) -> HashSet<i32> {
    let mut counts: HashMap<i32, i32> = HashMap::new();
    let mut matched: HashSet<i32> = HashSet::new();
    let empty: HashSet<i32> = HashSet::new();
    for stmt in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Assign { target, value } = &stmt.kind
            && let Some(target_id) = local_id(target)
        {
            *counts.entry(target_id).or_insert(0) += 1;
            if is_offset_to_string_data(value, &empty) {
                matched.insert(target_id);
            }
        }
    }

    matched.retain(|id| counts.get(id).copied().unwrap_or(0) == 1);
    matched
}

fn try_array_data_base(
    expression: &SemanticExpression,
    non_root_array_locals: &HashSet<i32>,
    allow_indexed_offset: bool,
) -> Option<(SemanticExpression, Option<SemanticExpression>)> {
    let is_add = matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "+")
        || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2);
    if !is_add {
        return None;
    }

    // 先尝试直接两元 `arr + 32` / `32 + arr`；在明确流向非托管指针消费者（如 UnsafeUtility.MemCpy）时，
    // 再展开结合律加法链 `(arr + byteOffset) + 32` / `arr + (byteOffset + 32)`（ECMA-334 `fixed (T* p = &arr[idx])`）。
    let mut terms: Vec<SemanticExpression> = Vec::new();
    collect_add_terms(
        expression,
        &mut terms,
        if allow_indexed_offset { 4 } else { 1 },
    );
    let mut found_array: Option<SemanticExpression> = None;
    let mut saw_header = false;
    let mut extra_terms: Option<Vec<SemanticExpression>> = None;
    for term in terms {
        if let Some(constant) = SemanticConstants::try_int64(&term) {
            if !saw_header && constant == ARRAY_HEADER_BYTES {
                saw_header = true;
                continue;
            }

            if !allow_indexed_offset {
                return None;
            }

            extra_terms.get_or_insert_with(Vec::new).push(term);
            continue;
        }

        let peeled = peel_array_root_cast(&term);
        if found_array.is_none()
            && ManagedArrayType::is_single_dimensional(&peeled.ty)
            && is_managed_array_object_root(&peeled, non_root_array_locals)
        {
            found_array = Some(peeled);
            continue;
        }

        if !allow_indexed_offset {
            return None;
        }

        extra_terms.get_or_insert_with(Vec::new).push(term);
    }

    if !saw_header {
        return None;
    }
    let found_array = found_array?;

    let byte_offset = match extra_terms {
        Some(mut extras) if !extras.is_empty() => {
            let mut combined = extras.remove(0);
            for extra in extras {
                let combined_ty = combined.ty.clone();
                combined = binary_expr("+", combined, extra, combined_ty, &expression.evidence);
            }
            Some(combined)
        }
        _ => None,
    };

    Some((found_array, byte_offset))
}

fn collect_add_terms(
    expression: &SemanticExpression,
    terms: &mut Vec<SemanticExpression>,
    max_depth: i32,
) {
    if max_depth > 0 {
        let unwrapped = peel_add_wrapper(expression);
        match &unwrapped.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                collect_add_terms(left, terms, max_depth - 1);
                collect_add_terms(right, terms, max_depth - 1);
                return;
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                let (a, b) = (arguments[0].clone(), arguments[1].clone());
                collect_add_terms(&a, terms, max_depth - 1);
                collect_add_terms(&b, terms, max_depth - 1);
                return;
            }
            _ => {}
        }
    }

    terms.push(expression.clone());
}

fn peel_add_wrapper(expr: &SemanticExpression) -> SemanticExpression {
    let mut cur = expr.clone();
    loop {
        let SemanticExpressionKind::Unary { operator, operand } = &cur.kind else {
            break;
        };
        if !matches!(
            operator.as_ref(),
            "cast" | "copy" | "zero_extend" | "sign_extend"
        ) {
            break;
        }
        let inner_is_add = matches!(&operand.kind, SemanticExpressionKind::Binary { operator: op, .. } if op.as_ref() == "+")
            || matches!(&operand.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "ptr.add" | "arm64.add"));
        if !inner_is_add {
            break;
        }
        cur = (**operand).clone();
    }
    cur
}

fn peel_array_root_cast(expr: &SemanticExpression) -> SemanticExpression {
    let mut cur = expr.clone();
    for _depth in 0..4 {
        if let SemanticExpressionKind::Unary { operator, operand } = &cur.kind
            && matches!(
                operator.as_ref(),
                "cast" | "copy" | "zero_extend" | "sign_extend"
            )
            && !ManagedArrayType::is_single_dimensional(&cur.ty)
        {
            cur = (**operand).clone();
            continue;
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &cur.kind
            && name.as_ref() == "ptr.to_pointer"
            && arguments.len() == 1
        {
            cur = arguments[0].clone();
            continue;
        }

        break;
    }

    cur
}

fn try_zero_comparison(condition: &SemanticExpression) -> Option<(SemanticExpression, bool)> {
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
        && matches!(operator.as_ref(), "==" | "!=")
    {
        if SemanticConstants::try_int64(right) == Some(0) {
            return Some(((**left).clone(), operator.as_ref() == "=="));
        }

        if SemanticConstants::try_int64(left) == Some(0) {
            return Some(((**right).clone(), operator.as_ref() == "=="));
        }
    }

    None
}

fn try_zero_arm(block: &SemanticBlock) -> Option<(Arc<SemanticExpression>, i32)> {
    if block.statements.len() != 2 {
        return None;
    }
    let SemanticStatementKind::Assign { target, value } = &block.statements[0].kind else {
        return None;
    };
    let SemanticStatementKind::Branch { target_block } = &block.statements[1].kind else {
        return None;
    };
    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
        return None;
    }
    if SemanticConstants::try_int64(value) == Some(0) {
        Some((target.clone(), *target_block))
    } else {
        None
    }
}

fn try_alloc_arm(
    block: &SemanticBlock,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(Arc<SemanticExpression>, SemanticExpression, i32)> {
    if block.statements.len() < 2 {
        return None;
    }
    let SemanticStatementKind::Branch { target_block: jump } =
        &block.statements[block.statements.len() - 1].kind
    else {
        return None;
    };
    let join = *jump;

    let mut local_defs: IndexMap<i32, Arc<SemanticExpression>> = definitions.clone();
    let mut assigned: Option<Arc<SemanticExpression>> = None;
    let mut assigned_size: Option<SemanticExpression> = None;
    for stmt in &block.statements[..block.statements.len() - 1] {
        let SemanticStatementKind::Assign { target, value } = &stmt.kind else {
            return None;
        };
        let Some(loc_id) = local_id(target) else {
            return None;
        };

        if let Some(found_size) = try_dynamic_stack_decrement_size(value, &local_defs) {
            assigned = Some(target.clone());
            assigned_size = Some(found_size);
        } else if assigned.is_some()
            && matches!(peel_copy_cast(value, &local_defs).kind, SemanticExpressionKind::Local { id, .. } if Some(id) == assigned.as_ref().and_then(|a| local_id(a)))
        {
            assigned = Some(target.clone());
        } else {
            local_defs.insert(loc_id, value.clone());
        }
    }

    let assigned = assigned?;
    let assigned_size = assigned_size?;
    Some((assigned, assigned_size, join))
}

fn try_dynamic_stack_decrement_size(
    expr: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<SemanticExpression> {
    let cur = peel_copy_cast(expr, definitions);
    let SemanticExpressionKind::Binary {
        operator,
        left: stack_base,
        right: amount,
    } = &cur.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "-" | "sub")
        || !is_stack_pointer_expr(stack_base, definitions, 0)
    {
        return None;
    }

    let aligned = peel_copy_cast(amount, definitions);
    let SemanticExpressionKind::Binary {
        operator: mask_op,
        left: mask_left,
        right: mask_right,
    } = &aligned.kind
    else {
        return None;
    };
    if mask_op.as_ref() != "&" {
        return None;
    }

    let (bits, padded): (i64, SemanticExpression) =
        if let Some(right) = SemanticConstants::try_int64(mask_right) {
            (right, (**mask_left).clone())
        } else if let Some(left) = SemanticConstants::try_int64(mask_left) {
            (left, (**mask_right).clone())
        } else {
            return None;
        };
    if bits == 0 || (bits & 0xF) != 0 {
        return None;
    }

    let sum = peel_copy_cast(&padded, definitions);
    let SemanticExpressionKind::Binary {
        operator: add_op,
        left: add_left,
        right: add_right,
    } = &sum.kind
    else {
        return None;
    };
    if !matches!(add_op.as_ref(), "+" | "add") {
        return None;
    }

    if SemanticConstants::try_int64(add_right) == Some(15) {
        return Some((**add_left).clone());
    }

    if SemanticConstants::try_int64(add_left) == Some(15) {
        return Some((**add_right).clone());
    }

    None
}

fn is_stack_pointer_expr(
    expr: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    depth: i32,
) -> bool {
    if depth > 12 {
        return false;
    }

    if FramePointerAddressFolding::is_frame_address(expr)
        || FramePointerAddressFolding::is_lost_stack_allocation(expr)
    {
        return true;
    }

    match &expr.kind {
        SemanticExpressionKind::Local { id, .. } => definitions
            .get(id)
            .is_some_and(|def| is_stack_pointer_expr(def, definitions, depth + 1)),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "-" | "sub" | "+" | "add")
            && matches!(right.kind, SemanticExpressionKind::Constant { .. }) =>
        {
            is_stack_pointer_expr(left, definitions, depth + 1)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "-" | "sub")
            && FullySharedValueFolding::is_dynamic_stack_allocation_with(expr, definitions) =>
        {
            let _ = right;
            is_stack_pointer_expr(left, definitions, depth + 1)
        }
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "cast" | "copy" | "zero_extend" | "sign_extend"
            ) =>
        {
            is_stack_pointer_expr(operand, definitions, depth + 1)
        }
        _ => false,
    }
}

fn peel_copy_cast(
    expr: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> SemanticExpression {
    let mut cur = expr.clone();
    let mut seen: HashSet<i32> = HashSet::new();
    for _depth in 0..8 {
        if let SemanticExpressionKind::Unary { operator, operand } = &cur.kind
            && matches!(
                operator.as_ref(),
                "cast" | "copy" | "zero_extend" | "sign_extend"
            )
        {
            cur = (**operand).clone();
            continue;
        }

        if let SemanticExpressionKind::Local { id, .. } = &cur.kind
            && seen.insert(*id)
            && let Some(def) = definitions.get(id)
        {
            cur = (**def).clone();
            continue;
        }

        break;
    }

    cur
}

fn same_size_expr(
    left: &SemanticExpression,
    right: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    if SemanticDefinitions::structurally_equal(&owner_arc(left.clone()), &owner_arc(right.clone()))
    {
        return true;
    }

    let pl = peel_copy_cast(left, definitions);
    let pr = peel_copy_cast(right, definitions);
    SemanticDefinitions::structurally_equal(&owner_arc(pl), &owner_arc(pr))
}

fn is_managed_array_object_root(
    expr: &SemanticExpression,
    non_root_array_locals: &HashSet<i32>,
) -> bool {
    match &expr.kind {
        SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Field { .. }
        | SemanticExpressionKind::NewArray { .. }
        | SemanticExpressionKind::Call { .. } => true,
        SemanticExpressionKind::Local { id, .. } => !non_root_array_locals.contains(id),
        _ => false,
    }
}

/// 收集绝不是「托管数组对象首址」的局部（凡是定义里含指针加减、writeback、Unsafe.AsPointer、或依赖另一个非根局部的游标/循环指针，
/// 如 32 字节块拷贝循环里的 `ptr4 = ptr5 + 32L`）：绝不能把它的 `+ 32L` 误当成剥数组头，否则会吃掉循环步进 +32。
fn collect_array_root_status(method: &SemanticMethod) -> HashSet<i32> {
    let mut defs: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
    for stmt in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if let SemanticStatementKind::Assign { target, value: val } = &stmt.kind
            && let Some(target_id) = local_id(target)
        {
            defs.entry(target_id).or_default().push((**val).clone());
        }
    }

    let mut non_root: HashSet<i32> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        let ids: Vec<i32> = defs.keys().copied().collect();
        for id in ids {
            if non_root.contains(&id) {
                continue;
            }

            let values = defs.get(&id).cloned().unwrap_or_default();
            for v in &values {
                if is_derived_interior_pointer(v, &non_root) {
                    non_root.insert(id);
                    changed = true;
                    break;
                }
            }
        }
    }

    non_root
}

fn is_derived_interior_pointer(expr: &SemanticExpression, non_root: &HashSet<i32>) -> bool {
    match &expr.kind {
        SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "+" | "-") =>
        {
            true
        }
        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(
                name.as_ref(),
                "ptr.add"
                    | "arm64.add"
                    | "ptr.subtract"
                    | "arm64.sub"
                    | "arm64.store_writeback"
                    | "arm64.load_writeback"
                    | "arm64.address_writeback"
            ) =>
        {
            true
        }
        SemanticExpressionKind::Call { method, .. } => matches!(method, Some(key)
            if matches!(key.name.as_ref(), "AsPointer" | "AddrOfPinnedObject" | "ToPointer")),
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "cast" | "zero_extend" | "sign_extend" | "copy"
            ) =>
        {
            is_derived_interior_pointer(operand, non_root)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
            is_derived_interior_pointer(&arguments[1], non_root)
                || is_derived_interior_pointer(&arguments[2], non_root)
        }
        SemanticExpressionKind::Local { id, .. } => non_root.contains(id),
        _ => matches!(expr.ty, TypeConstraint::NativePointer { .. }),
    }
}

fn collect_unmanaged_consumer_locals(method: &SemanticMethod) -> HashSet<i32> {
    let mut consumers: HashSet<i32> = HashSet::new();
    for stmt in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        if statement_consumes_unmanaged_pointer(stmt) {
            for loc in SemanticExpressionWalk::all_statement(stmt) {
                if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                    consumers.insert(*id);
                }
            }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for stmt in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                && let Some(target_id) = local_id(target)
                && consumers.contains(&target_id)
            {
                for loc in SemanticExpressionWalk::all(Some(value)) {
                    if let SemanticExpressionKind::Local { id, .. } = &loc.kind
                        && consumers.insert(*id)
                    {
                        changed = true;
                    }
                }
            }
        }
    }

    consumers
}

fn statement_consumes_unmanaged_pointer(statement: &SemanticStatement) -> bool {
    for expr in SemanticExpressionWalk::all_statement(statement) {
        if matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "call.memcpy" | "call.memmove" | "call.memset"))
        {
            return true;
        }

        if let SemanticExpressionKind::Call {
            method,
            parameter_types,
            ..
        } = &expr.kind
        {
            if matches!(method, Some(key)
                if matches!(key.name.as_ref(), "CopyBlockUnaligned" | "CopyBlock" | "InitBlockUnaligned" | "InitBlock" | "MemCpy" | "MemMove" | "MemSet"))
            {
                return true;
            }

            if !parameter_types.is_empty() && parameter_types.iter().any(is_unmanaged_pointer_type)
            {
                return true;
            }
        }
    }

    false
}

fn unwrap_pointer_cast(
    expr: SemanticExpression,
    pointer_locals: &HashSet<i32>,
) -> SemanticExpression {
    let mut cur = expr;
    loop {
        let SemanticExpressionKind::Unary {
            operator,
            operand: inner,
        } = &cur.kind
        else {
            break;
        };
        if !matches!(
            operator.as_ref(),
            "cast" | "zero_extend" | "sign_extend" | "copy"
        ) {
            break;
        }
        if !matches!(cur.ty, TypeConstraint::Integer { width: 64, .. }) {
            break;
        }
        if !is_unmanaged_pointer_expr(inner, pointer_locals) {
            break;
        }
        cur = (**inner).clone();
    }
    cur
}

fn try_lower_unmanaged_pair_store(
    pair_store: &SemanticStatement,
    pair_args: &[SemanticExpression],
    pointer_locals: &HashSet<i32>,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Vec<SemanticStatement> {
    let default_context = TypeKey::default();
    let w0_arc = rewrite_unmanaged_expr(
        owner_arc(pair_args[0].clone()),
        pointer_locals,
        0,
        None,
        None,
        None,
        None,
        &default_context,
    );
    let w1_arc = rewrite_unmanaged_expr(
        owner_arc(pair_args[1].clone()),
        pointer_locals,
        0,
        None,
        None,
        None,
        None,
        &default_context,
    );
    let w0 = (*w0_arc).clone();
    let w1 = (*w1_arc).clone();
    let base_ptr = unwrap_pointer_cast(pair_args[2].clone(), pointer_locals);
    let offset = if pair_args.len() == 4 {
        Some(pair_args[3].clone())
    } else {
        None
    };
    let evidence = pair_store.evidence.clone();
    let zero = SemanticExpression::constant(
        ConstValue::I32(0),
        int_ty(32, Signedness::Signed, &evidence),
        evidence.clone(),
    );

    let pair_access_width = match &pair_store.kind {
        SemanticStatementKind::StoreIntrinsic { access_width, .. } => *access_width,
        _ => 0,
    };

    // ARM64 `stp s0, s1` / `stp w0, w1`（两个 4 字节标量，如向 int* / SimulationMessage* 写 Vector3.x, Vector3.y）：
    // 拆成相邻两条 4 字节按类型重解释的指针写（offset 与 offset + 4）。
    if pair_access_width != 16 && is_four_byte_scalar(&w0.ty) && is_four_byte_scalar(&w1.ty) {
        let t0 = element_type_for_width(4, Some(&w0.ty), &evidence, lookup, context);
        let t1 = element_type_for_width(4, Some(&w1.ty), &evidence, lookup, context);
        let p0 = build_pointer_address(base_ptr.clone(), offset.clone(), t0.clone(), &evidence);
        let p1 = build_pointer_address(
            base_ptr.clone(),
            add_byte_offset(offset.as_ref(), 4, &evidence),
            t1.clone(),
            &evidence,
        );
        return vec![
            SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: owner_arc(array_element_expr(p0, zero.clone(), t0, &evidence)),
                    value: owner_arc(w0),
                },
                evidence.clone(),
            ),
            SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: owner_arc(array_element_expr(p1, zero, t1, &evidence)),
                    value: owner_arc(w1),
                },
                evidence,
            ),
        ];
    }

    let Some(val0) = coerce_to_u64_word(&w0, lookup, context, &evidence) else {
        return Vec::new();
    };
    let Some(val1) = coerce_to_u64_word(&w1, lookup, context, &evidence) else {
        return Vec::new();
    };

    let u64_ty = element_type_for_width(8, None, &evidence, None, &default_context);
    let addr0 = build_pointer_address(base_ptr.clone(), offset.clone(), u64_ty.clone(), &evidence);
    let addr1 = build_pointer_address(
        base_ptr,
        add_byte_offset(offset.as_ref(), 8, &evidence),
        u64_ty.clone(),
        &evidence,
    );
    vec![
        SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: owner_arc(array_element_expr(
                    addr0,
                    zero.clone(),
                    u64_ty.clone(),
                    &evidence,
                )),
                value: owner_arc(val0),
            },
            evidence.clone(),
        ),
        SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: owner_arc(array_element_expr(addr1, zero, u64_ty, &evidence)),
                value: owner_arc(val1),
            },
            evidence,
        ),
    ]
}

fn is_four_byte_scalar(ty: &TypeConstraint) -> bool {
    match ty {
        TypeConstraint::Float { width: 32, .. } => true,
        TypeConstraint::Integer { width: 32, .. } => true,
        TypeConstraint::Enum { underlying, .. } => {
            matches!(&**underlying, TypeConstraint::Integer { width: 32, .. })
        }
        _ => false,
    }
}

fn coerce_to_u64_word(
    value: &SemanticExpression,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
    evidence: &EvidenceSet,
) -> Option<SemanticExpression> {
    let u64_ty = int_ty(64, Signedness::Unsigned, evidence);
    if matches!(
        value.ty,
        TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Unsigned,
            ..
        }
    ) {
        return Some(value.clone());
    }

    if matches!(value.ty, TypeConstraint::Integer { width, .. } if width <= 64) {
        return Some(unary_expr("cast", value.clone(), u64_ty, evidence));
    }

    if let TypeConstraint::ManagedByRef { ty: Some(key), .. } = &value.ty
        && key.namespace.as_ref() == "System"
        && matches!(key.name.as_ref(), "UInt64" | "Int64")
    {
        return if key.name.as_ref() == "UInt64" {
            Some(value.clone())
        } else {
            Some(unary_expr("cast", value.clone(), u64_ty, evidence))
        };
    }

    // 16 字节非托管结构体（如 decimal value）作为 stp 第一路：取其低 64 位 `Unsafe.As<T, ulong>(ref value)`。
    if matches!(
        value.kind,
        SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
    ) && let TypeConstraint::ManagedValue { ty: owner, .. } = &value.ty
        && lookup.is_some_and(|lk| lk.is_value_type(owner, Some(context)) == Some(true))
        && lookup.is_some_and(|lk| {
            lk.unboxed_instance_size(owner, Some(context))
                .is_some_and(|size| size >= 8)
        })
    {
        let u64_key = TypeKey::new("mscorlib.dll", "System", "UInt64");
        return Some(call_expr(
            method_key(
                unsafe_type_key(),
                "As",
                2,
                vec![owner.clone(), u64_key.clone()],
            ),
            "Unsafe.As",
            vec![value.clone()],
            managed_by_ref(u64_key, evidence),
            vec![managed_by_ref(owner.clone(), evidence)],
            evidence,
            true,
        ));
    }

    None
}

/// Returns `(elementKey, elementConstraint, isPrimitive)`.
fn resolve_element_type(
    array_type: &TypeConstraint,
    evidence: &EvidenceSet,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Option<(TypeKey, TypeConstraint, bool)> {
    let element = ManagedArrayType::try_element(array_type)?;
    let element_key = ArrayAddressing::element_key(&element)?;

    let primitive: Option<TypeConstraint> = if element_key.namespace.as_ref() != "System" {
        None
    } else {
        match element_key.name.as_ref() {
            "Boolean" => Some(int_ty(1, Signedness::Unsigned, evidence)),
            "Char" => Some(TypeConstraint::Integer {
                width: 16,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: true,
                is_zero_literal: false,
            }),
            "SByte" => Some(int_ty(8, Signedness::Signed, evidence)),
            "Byte" => Some(int_ty(8, Signedness::Unsigned, evidence)),
            "Int16" => Some(int_ty(16, Signedness::Signed, evidence)),
            "UInt16" => Some(int_ty(16, Signedness::Unsigned, evidence)),
            "Int32" => Some(int_ty(32, Signedness::Signed, evidence)),
            "UInt32" => Some(int_ty(32, Signedness::Unsigned, evidence)),
            "Int64" => Some(int_ty(64, Signedness::Signed, evidence)),
            "UInt64" => Some(int_ty(64, Signedness::Unsigned, evidence)),
            "Single" => Some(TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            }),
            "Double" => Some(TypeConstraint::Float {
                width: 64,
                evidence: evidence.clone(),
            }),
            _ => None,
        }
    };
    if let Some(primitive) = primitive {
        return Some((element_key, primitive, true));
    }

    // ECMA-334 §23.3：fixed / Unsafe.AsPointer 只能用于非托管值类型数组，绝不能用于托管引用数组（Sprite[] / object[] / string[]）。
    let lk = lookup?;
    if lk.is_value_type(&element_key, Some(context)) != Some(true) {
        return None;
    }
    if let Some(fields) = lk.value_type_instance_fields(&element_key, Some(context))
        && !fields.is_empty()
        && fields
            .iter()
            .any(|f| matches!(f.ty, TypeConstraint::ManagedReference { .. }))
    {
        return None;
    }

    Some((
        element_key.clone(),
        TypeConstraint::ManagedValue {
            ty: element_key,
            evidence: evidence.clone(),
        },
        false,
    ))
}

/// 收集仍作为托管数组使用的局部（用于索引、取 Length、作为托管数组形参传入）：绝不把写进这些局部的表达式改写成裸指针。
fn collect_managed_array_locals(method: &SemanticMethod) -> HashSet<i32> {
    let mut managed: HashSet<i32> = HashSet::new();
    for node in method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(SemanticExpressionWalk::all_statement)
    {
        match &node.kind {
            SemanticExpressionKind::ArrayElement { array, .. } => {
                if let Some(id) = local_id(array) {
                    managed.insert(id);
                }
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } => {
                if let Some(id) = local_id(receiver) {
                    managed.insert(id);
                }
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                ..
            } => {
                if let Some(receiver) = receiver
                    && let Some(id) = local_id(receiver)
                {
                    managed.insert(id);
                }

                if !arguments.is_empty() && !parameter_types.is_empty() {
                    for i in 0..arguments.len().min(parameter_types.len()) {
                        if let Some(arg_id) = local_id(&arguments[i])
                            && matches!(parameter_types[i], TypeConstraint::ManagedReference { .. })
                        {
                            managed.insert(arg_id);
                        }
                    }
                }
            }
            // Span<T> / ReadOnlySpan<T> 第 0 格的数据起点（`arr + 32`）由结构化层 StructuredSpanFromArrayPass 整颗认回 `new Span<T>(arr)`：
            // 绝不能提前改写成 `Unsafe.AsPointer`。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == REGISTER_LANES_INSERT
                && arguments.len() == 3
                && matches!(&node.ty, TypeConstraint::ManagedValue { ty: span_type, .. }
                        if SemanticLoweringSession::is_span_like(span_type))
                && SemanticConstants::try_int64(&arguments[1]) == Some(0) =>
            {
                if let Some(id) = local_id(&arguments[2]) {
                    managed.insert(id);
                }
            }
            _ => {}
        }
    }

    managed
}
