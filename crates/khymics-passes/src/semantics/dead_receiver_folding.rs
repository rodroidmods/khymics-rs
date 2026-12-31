//! Port of `Khymics.Decompiler/Semantics/DeadReceiverFolding.cs`.
//! 规则已补齐：CopyWebs web 规则、UnusedDowncastBefore、
//! AllocatedReceiverBefore、DominatingTypedReceiverBefore、
//! StaticOfClassPointer（经新增 `apply_with_statics` 传 `IStaticFieldLookup`）、
//! interior-pointer 帧检查（`FrameAddressSlotFolding::frame_offset`）。
//! Implemented: dead-scalar arguments, clobber rule (caller-saved / zero /
//! void-runtime / narrow / metadata-pointer / interior-pointer / eliminated /
//! receiver-read==false), nullcheck dead-recv, stale, web, type rule,
//! `CheckedReceiverBefore`, `TryResolveCheckedField`, `FindTypedValueBefore`, `OuterThis`.
//! 签名变化：新增 `apply_with_statics(method, lookup, statics, null_checks_intact)` 与
//! `apply_result_with_statics(...)`；原 `apply`/`apply_result` 签名不变（statics=None）。

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticLocalRenumbering, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::frame_address_slot_folding::FrameAddressSlotFolding;
use super::implicit_check_folding::ImplicitCheckFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_def_use::SemanticDefUse;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, IStaticFieldLookup};

pub struct DeadReceiverFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把 LTO 死实参消除留下的接收者换回真正的对象。
pub struct DeadReceiverFolding;

const PREDECESSOR_HOPS: usize = 4;
pub(crate) const ELIMINATED_RECEIVER_REASON: &str = "调用点没有给接收者赋值（被调方不读 this）";
const STALE_REGION_BLOCKS: usize = 16;

type SingleDef = (i32, usize, Arc<SemanticExpression>);

impl DeadReceiverFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        null_checks_intact: bool,
    ) -> SemanticMethod {
        apply_result_with_statics(method, lookup, None, null_checks_intact).method
    }

    /// 带静态字段查询的入口（C# 里同一适配器同时实现两个接口，
    /// Rust trait object 无法向下转型，故单列此入口）。
    pub fn apply_with_statics(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        statics: Option<&dyn IStaticFieldLookup>,
        null_checks_intact: bool,
    ) -> SemanticMethod {
        apply_result_with_statics(method, lookup, statics, null_checks_intact).method
    }
}

pub fn apply_result(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
    null_checks_intact: bool,
) -> DeadReceiverFoldingResult {
    apply_result_with_statics(method, lookup, None, null_checks_intact)
}

pub fn apply_result_with_statics(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
    statics: Option<&dyn IStaticFieldLookup>,
    null_checks_intact: bool,
) -> DeadReceiverFoldingResult {
    let Some(lookup) = lookup else {
        return DeadReceiverFoldingResult { method, folded: 0 };
    };
    let owner = method.method.declaring_type.clone();
    if owner.assembly.is_empty() && owner.name.as_ref() == "<native>" {
        return DeadReceiverFoldingResult { method, folded: 0 };
    }
    let self_param: Option<Arc<SemanticExpression>> = if method.is_static {
        None
    } else {
        method
            .parameters
            .iter()
            .find(|p| matches!(&p.kind, SemanticExpressionKind::Parameter { index: -1, .. }))
            .map(|p| Arc::new(p.clone()))
            .or(Some(Arc::new(SemanticExpression::parameter(
                -1,
                "this",
                TypeConstraint::ManagedReference {
                    ty: Some(owner.clone()),
                    evidence: method.return_type.evidence().clone(),
                },
                method.return_type.evidence().clone(),
            ))))
    };
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
    for block in &method.blocks {
        for successor in SemanticReachability::successors(block) {
            predecessors.entry(successor).or_default().push(block.id);
        }
    }
    let undefined = SemanticDefUse::undefined_reads(&method);
    let single = single_definitions(&method);
    let has_indirect_last = method.blocks.iter().any(|b| {
        matches!(
            b.statements.last().map(|s| &s.kind),
            Some(SemanticStatementKind::IndirectBranch { .. })
        )
    });
    let definitions_active = null_checks_intact && !has_indirect_last;
    let narrow_only = narrow_only_locals(&method);
    let webs = CopyWebs::of(&method);
    let dominators = SemanticDominators::compute(&method);
    let single_values: IndexMap<i32, Arc<SemanticExpression>> = single
        .iter()
        .map(|(id, (_, _, value))| (*id, value.clone()))
        .collect();
    let reads_count = local_reads_count(&method);
    // C# `ReceiverPhiState(nextLocal)`：尾合并接收者的 φ 插入。
    let next_local = method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .flat_map(SemanticExpressionWalk::all_statement)
        .filter_map(|item| match &item.kind {
            SemanticExpressionKind::Local { id, .. }
                if *id < SemanticLocalRenumbering::NESTED_BASE =>
            {
                Some(*id)
            }
            _ => None,
        })
        .max()
        .unwrap_or(0)
        + 1;
    let phi_state = ReceiverPhiState::new(next_local);
    let folded_cell = Cell::new(0i32);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let ctx = Ctx {
            owner: &owner,
            self_param: self_param.as_deref(),
            lookup,
            statics,
            undefined: &undefined,
            single: &single,
            definitions_active,
            narrow_only: &narrow_only,
            blocks: &blocks,
            predecessors: &predecessors,
            folded: &folded_cell,
            webs: &webs,
            dominators: &dominators,
            single_values: &single_values,
            reads_count: &reads_count,
            phi_state: &phi_state,
        };
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for (index, statement) in block.statements.iter().enumerate() {
            let next = SemanticExpressionMap::map_statement(statement, &|expr| {
                rewrite(expr, block, index, &ctx)
            });
            if next != *statement {
                changed = true;
            }
            statements.push(next);
        }
        if changed {
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }
    }
    let folded = folded_cell.get();
    // C# 176–190：把尾合并 φ 的赋值插到前驱块（终止语句之前）。
    if !phi_state.insertions.borrow().is_empty() {
        for (pred_id, assigns) in phi_state.insertions.borrow().iter() {
            let source = rewritten
                .get(pred_id)
                .cloned()
                .or_else(|| blocks.get(pred_id).cloned());
            let Some(source) = source else {
                continue;
            };
            let mut statements: Vec<SemanticStatement> = source.statements.to_vec();
            let insert_at = if statements.last().is_some_and(is_terminator) {
                statements.len() - 1
            } else {
                statements.len()
            };
            for (offset, assign) in assigns.iter().enumerate() {
                statements.insert(insert_at + offset, assign.clone());
            }
            rewritten.insert(
                *pred_id,
                SemanticBlock::with_exception_successors(
                    *pred_id,
                    statements,
                    source.exception_successors.clone(),
                ),
            );
        }
    }
    if folded == 0 {
        DeadReceiverFoldingResult { method, folded: 0 }
    } else {
        DeadReceiverFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }
}

/// C# `ReceiverPhiState`（197–201）：尾合并接收者的 φ 局部下标与各前驱的插入语句。
struct ReceiverPhiState {
    next_local: Cell<i32>,
    insertions: RefCell<IndexMap<i32, Vec<SemanticStatement>>>,
}

impl ReceiverPhiState {
    fn new(next_local: i32) -> Self {
        Self {
            next_local: Cell::new(next_local),
            insertions: RefCell::new(IndexMap::new()),
        }
    }
}

/// C# `IsTerminator`（203–208）。
fn is_terminator(statement: &SemanticStatement) -> bool {
    matches!(
        statement.kind,
        SemanticStatementKind::Branch { .. }
            | SemanticStatementKind::ConditionalBranch { .. }
            | SemanticStatementKind::IndirectBranch { .. }
            | SemanticStatementKind::Return { .. }
            | SemanticStatementKind::Throw { .. }
    )
}

struct Ctx<'a> {
    owner: &'a TypeKey,
    self_param: Option<&'a SemanticExpression>,
    lookup: &'a dyn IInstanceFieldLookup,
    statics: Option<&'a dyn IStaticFieldLookup>,
    undefined: &'a IndexSet<i32>,
    single: &'a IndexMap<i32, SingleDef>,
    definitions_active: bool,
    narrow_only: &'a IndexSet<i32>,
    blocks: &'a IndexMap<i32, SemanticBlock>,
    predecessors: &'a IndexMap<i32, Vec<i32>>,
    folded: &'a Cell<i32>,
    webs: &'a CopyWebs,
    dominators: &'a SemanticDominators,
    single_values: &'a IndexMap<i32, Arc<SemanticExpression>>,
    reads_count: &'a IndexMap<i32, i32>,
    phi_state: &'a ReceiverPhiState,
}

fn rewrite(
    expression: Arc<SemanticExpression>,
    block: &SemanticBlock,
    statement_index: usize,
    ctx: &Ctx<'_>,
) -> Arc<SemanticExpression> {
    let lookup = ctx.lookup;
    let owner = ctx.owner;
    // Dead scalar arguments (metadata pointer in a scalar slot).
    if let SemanticExpressionKind::Call {
        dispatch: CallDispatch::Direct,
        parameter_types,
        arguments,
        ..
    } = &expression.kind
        && !parameter_types.is_empty()
        && parameter_types.len() == arguments.len()
        && let Some(revived) = dead_scalar_arguments(arguments, parameter_types, ctx.single)
    {
        ctx.folded.set(ctx.folded.get() + 1);
        let mut e = (*expression).clone();
        if let SemanticExpressionKind::Call {
            arguments: args, ..
        } = &mut e.kind
        {
            *args = Arc::from(revived);
        }
        return Arc::new(e);
    }

    let is_call = matches!(expression.kind, SemanticExpressionKind::Call { .. });
    if !is_call {
        return expression;
    }
    let (dispatch, receiver, method_key, receiver_read, call_evidence) = match &expression.kind {
        SemanticExpressionKind::Call {
            dispatch,
            receiver: Some(r),
            method: Some(m),
            receiver_read,
            ..
        } => (
            *dispatch,
            r.clone(),
            m.clone(),
            *receiver_read,
            expression.evidence.clone(),
        ),
        _ => return expression,
    };
    let declaring = method_key.declaring_type.clone();
    let reads_receiver = receiver_read == Some(true);

    // Clobber rule.
    let clobbered = (matches!(dispatch, CallDispatch::Direct | CallDispatch::Virtual)
        && (is_dead_caller_saved_receiver(&receiver, ctx, block, statement_index)
            || is_zero_constant(&receiver)
            || is_void_runtime_result(&receiver, ctx.single)
            || is_narrow_integer_receiver(&receiver, &declaring, ctx)
            || is_metadata_pointer_receiver(&receiver, &declaring, ctx)
            || is_interior_pointer_receiver(&receiver, &declaring, ctx)
            || is_eliminated_receiver(&receiver)
            || (dispatch == CallDispatch::Direct
                && receiver_read == Some(false)
                && !is_system_object(&declaring)
                && matches!(
                    receiver.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::Unknown { .. }
                )
                && !matches!(static_type(&receiver), Some(t) if TypeKey::same_definition(&t, &declaring) || lookup.is_assignable_to(&t, &declaring, Some(owner)) == Some(true)))))
        && !reads_receiver;
    if clobbered {
        if let Some(self_p) = ctx.self_param
            && TypeKey::same_definition(owner, &declaring)
        {
            ctx.folded.set(ctx.folded.get() + 1);
            return with_receiver(&expression, Arc::new(self_p.clone()));
        }
        if dispatch == CallDispatch::Direct {
            let revived = if let Some(self_p) = ctx.self_param
                && lookup.is_assignable_to(owner, &declaring, Some(owner)) == Some(true)
            {
                Some(Arc::new(self_p.clone()))
            } else {
                checked_receiver_before(block, statement_index, &declaring, ctx)
                    .or_else(|| unused_downcast_before(block, statement_index, &declaring, ctx))
                    .or_else(|| {
                        outer_this(ctx.self_param, owner, &declaring, lookup, &call_evidence)
                    })
                    .or_else(|| static_of_class_pointer(&receiver, &declaring, ctx, &call_evidence))
                    .or_else(|| {
                        if is_eliminated_receiver(&receiver) || receiver_read == Some(false) {
                            allocated_receiver_before(block.id, statement_index, &declaring, ctx)
                                .or_else(|| {
                                    dominating_typed_receiver_before(
                                        block,
                                        statement_index,
                                        &declaring,
                                        ctx,
                                    )
                                })
                                .or_else(|| {
                                    find_typed_value_before(block, statement_index, &declaring, ctx)
                                })
                                .or_else(|| {
                                    if is_eliminated_receiver(&receiver) {
                                        tail_merged_eliminated_receiver_before(
                                            block,
                                            statement_index,
                                            &declaring,
                                            ctx,
                                            &call_evidence,
                                        )
                                    } else {
                                        None
                                    }
                                })
                        } else {
                            None
                        }
                    })
            };
            if let Some(revived) = revived {
                ctx.folded.set(ctx.folded.get() + 1);
                return with_receiver(&expression, revived);
            }
        }
    }

    // Nullcheck dead-recv rule.
    if ctx.definitions_active
        && dispatch == CallDispatch::Direct
        && receiver_read == Some(false)
        && !matches!(static_type(&receiver), Some(t) if TypeKey::same_definition(&t, &declaring) || lookup.is_assignable_to(&t, &declaring, Some(owner)) == Some(true))
        && let Some(checked) = checked_receiver_before(block, statement_index, &declaring, ctx)
    {
        ctx.folded.set(ctx.folded.get() + 1);
        return with_receiver(&expression, checked);
    }

    // Stale receiver rule.
    if ctx.definitions_active
        && dispatch == CallDispatch::Direct
        && matches!(&receiver.kind, SemanticExpressionKind::Local { .. })
        && static_type(&receiver).is_none()
        && let Some(revived) = stale_receiver(&receiver, &declaring, ctx, block, statement_index)
        && !reads_receiver
    {
        ctx.folded.set(ctx.folded.get() + 1);
        return with_receiver(&expression, revived);
    }

    // Web rule（CopyWebs.OnlyThisOrJunk）：接收者 φ 网里只有 this 与垃圾时归回 this。
    if dispatch == CallDispatch::Direct
        && let SemanticExpressionKind::Local { id: web_id, .. } = &receiver.kind
        && (ctx.definitions_active || receiver_read == Some(false))
        && let Some(self_p) = ctx.self_param
        && (TypeKey::same_definition(owner, &declaring)
            || lookup.is_assignable_to(owner, &declaring, Some(owner)) == Some(true))
        && ctx.webs.only_this_or_junk(*web_id, ctx.undefined)
        && !checks_another_receiver(&declaring, ctx)
        && !reads_receiver
    {
        let _ = web_id;
        ctx.folded.set(ctx.folded.get() + 1);
        return with_receiver(&expression, Arc::new(self_p.clone()));
    }

    // Type rule.
    if dispatch == CallDispatch::Direct
        && matches!(
            receiver.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
        )
        && let Some(receiver_type) = static_type(&receiver)
        && !TypeKey::same_definition(&receiver_type, &declaring)
        && (is_array_outside_system(&receiver_type, &declaring)
            || lookup.is_assignable_to(&receiver_type, &declaring, Some(owner)) == Some(false))
        && (is_system_object(&receiver_type)
            || lookup.is_assignable_to(&declaring, &receiver_type, Some(owner)) == Some(false))
        && !reads_receiver
    {
        if let Some(self_p) = ctx.self_param
            && lookup.is_assignable_to(owner, &declaring, Some(owner)) == Some(true)
        {
            if matches!(
                &receiver.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ) {
                return expression;
            }
            ctx.folded.set(ctx.folded.get() + 1);
            return with_receiver(&expression, Arc::new(self_p.clone()));
        }
        if let Some(replacement) = find_typed_value_before(block, statement_index, &declaring, ctx)
        {
            ctx.folded.set(ctx.folded.get() + 1);
            return with_receiver(&expression, replacement);
        }
    }
    expression
}

fn with_receiver(
    call: &Arc<SemanticExpression>,
    receiver: Arc<SemanticExpression>,
) -> Arc<SemanticExpression> {
    let mut e = (**call).clone();
    if let SemanticExpressionKind::Call { receiver: r, .. } = &mut e.kind {
        *r = Some(receiver);
    }
    Arc::new(e)
}

fn static_type(expression: &SemanticExpression) -> Option<TypeKey> {
    match &expression.ty {
        TypeConstraint::ManagedReference { ty: Some(t), .. } => Some(t.clone()),
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        _ => None,
    }
}

fn is_system_object(ty: &TypeKey) -> bool {
    ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Object"
}

fn is_array_outside_system(receiver_type: &TypeKey, declaring: &TypeKey) -> bool {
    khymics_core::ir::ManagedArrayType::rank_of_name(&receiver_type.name) >= 1
        && !declaring.namespace.as_ref().starts_with("System")
}

fn is_narrow(ty: &TypeConstraint) -> bool {
    match ty {
        TypeConstraint::Integer { width, .. } => *width < 64,
        TypeConstraint::Enum { underlying, .. } => {
            matches!(&**underlying, TypeConstraint::Integer { width, .. } if *width < 64)
        }
        _ => false,
    }
}

fn is_zero_constant(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: khymics_core::ir::ConstValue::Null,
            ..
        }
    ) || SemanticConstants::try_int64(expression) == Some(0)
        && matches!(expression.kind, SemanticExpressionKind::Constant { .. })
}

fn is_eliminated_receiver(receiver: &SemanticExpression) -> bool {
    matches!(&receiver.kind, SemanticExpressionKind::Unknown { reason, .. } if reason.as_ref() == ELIMINATED_RECEIVER_REASON)
}

fn is_caller_saved_clobber(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Unknown { reason, .. } if reason.as_ref().starts_with("调用破坏了 caller-saved"))
}

fn is_void_runtime_result(
    receiver: &SemanticExpression,
    single: &IndexMap<i32, SingleDef>,
) -> bool {
    let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
        return false;
    };
    let Some((_, _, defined)) = single.get(id) else {
        return false;
    };
    matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.__cxa_end_catch")
        || matches!(&defined.kind, SemanticExpressionKind::Call { .. })
            && (matches!(defined.ty, TypeConstraint::Float { .. })
                || matches!(&defined.ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void"))
}

fn is_narrow_integer_receiver(
    receiver: &SemanticExpression,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
) -> bool {
    let narrow = is_narrow(&receiver.ty)
        || matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if ctx.narrow_only.contains(id))
        || (matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if ctx.single.contains_key(id))
            && ctx
                .single
                .get(match &receiver.kind {
                    SemanticExpressionKind::Local { id, .. } => id,
                    _ => unreachable!(),
                })
                .is_some_and(|(_, _, v)| {
                    is_narrow(&v.ty)
                        || matches!(&v.kind, SemanticExpressionKind::Call { .. })
                            && (matches!(
                                &v.ty,
                                TypeConstraint::Integer {
                                    signedness: Signedness::Signed,
                                    ..
                                }
                            ) || matches!(v.ty, TypeConstraint::Float { .. }))
                }));
    if !narrow {
        return false;
    }
    !(declaring.namespace.as_ref() == "System"
        && declaring.generic_arguments.is_empty()
        && matches!(
            declaring.name.as_ref(),
            "Object"
                | "ValueType"
                | "Enum"
                | "Boolean"
                | "Char"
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
                | "Single"
                | "Double"
                | "Decimal"
        ))
}

fn is_metadata_pointer(value: &SemanticExpression) -> bool {
    matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.as_ref().starts_with("metadata.type:")
            || name.as_ref().starts_with("metadata.method:")
            || matches!(name.as_ref(), "runtime.methodinfo" | "rgctx.methodinfo"))
}

fn through_copies(
    mut value: Arc<SemanticExpression>,
    single: &IndexMap<i32, SingleDef>,
) -> Arc<SemanticExpression> {
    for _ in 0..8 {
        let SemanticExpressionKind::Local { id, .. } = &value.kind else {
            break;
        };
        let Some((_, _, defined)) = single.get(id) else {
            break;
        };
        value = defined.clone();
    }
    value
}

fn is_metadata_pointer_receiver(
    receiver: &SemanticExpression,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
) -> bool {
    is_metadata_pointer(&through_copies(Arc::new(receiver.clone()), ctx.single))
        && declaring.namespace.as_ref() != "System"
}

fn dead_scalar_arguments(
    arguments: &[SemanticExpression],
    parameter_types: &[TypeConstraint],
    single: &IndexMap<i32, SingleDef>,
) -> Option<Vec<SemanticExpression>> {
    let mut builder: Option<Vec<SemanticExpression>> = None;
    for (index, argument) in arguments.iter().enumerate() {
        let mut value = Arc::new(argument.clone());
        while let SemanticExpressionKind::Unary { operator, operand } = &value.kind {
            if !matches!(
                operator.as_ref(),
                "int_convert" | "uint_convert" | "truncate" | "cast"
            ) {
                break;
            }
            value = operand.clone();
        }
        if let SemanticExpressionKind::Local { id, .. } = &value.kind
            && let Some((_, _, defined)) = single.get(id)
        {
            value = defined.clone();
        }
        if !is_metadata_pointer(&value) {
            continue;
        }
        let Some(zero) = default_scalar(&parameter_types[index], &argument.evidence) else {
            continue;
        };
        builder.get_or_insert_with(|| arguments.to_vec())[index] = zero;
    }
    builder
}

fn default_scalar(ty: &TypeConstraint, evidence: &EvidenceSet) -> Option<SemanticExpression> {
    use khymics_core::ir::ConstValue;
    match ty {
        TypeConstraint::Integer { width: 1, .. } => Some(SemanticExpression::constant(
            ConstValue::Bool(false),
            ty.clone(),
            evidence.clone(),
        )),
        TypeConstraint::Integer {
            width: 8 | 16 | 32, ..
        } => Some(SemanticExpression::constant(
            ConstValue::I64(0),
            ty.clone(),
            evidence.clone(),
        )),
        TypeConstraint::Float { width: 32, .. } => Some(SemanticExpression::constant(
            ConstValue::F32(0.0),
            ty.clone(),
            evidence.clone(),
        )),
        TypeConstraint::Float { width: 64, .. } => Some(SemanticExpression::constant(
            ConstValue::F64(0.0),
            ty.clone(),
            evidence.clone(),
        )),
        TypeConstraint::Enum { .. } => Some(SemanticExpression::constant(
            ConstValue::I64(0),
            ty.clone(),
            evidence.clone(),
        )),
        _ => None,
    }
}

fn is_dead_caller_saved_receiver(
    receiver: &SemanticExpression,
    ctx: &Ctx<'_>,
    block: &SemanticBlock,
    statement_index: usize,
) -> bool {
    if is_caller_saved_clobber(receiver) {
        return true;
    }
    if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
        if ctx.undefined.contains(id) && static_type(receiver).is_none() {
            return true;
        }
        if let Some((_, _, only)) = ctx.single.get(id)
            && is_caller_saved_clobber(only)
        {
            return true;
        }
    } else {
        return false;
    }
    let SemanticExpressionKind::Local { id: local_id, .. } = &receiver.kind else {
        return false;
    };
    let local_id = *local_id;
    let mut current_id = block.id;
    let mut upto = statement_index;
    for _hop in 0..=PREDECESSOR_HOPS {
        let Some(current) = ctx.blocks.get(&current_id) else {
            return false;
        };
        for index in (0..upto.min(current.statements.len())).rev() {
            if let SemanticStatementKind::Assign { target, value } = &current.statements[index].kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                return is_caller_saved_clobber(value);
            }
        }
        let Some(incoming) = ctx.predecessors.get(&current_id) else {
            return false;
        };
        if incoming.len() != 1 {
            return false;
        }
        current_id = incoming[0];
        upto = ctx
            .blocks
            .get(&current_id)
            .map(|b| b.statements.len())
            .unwrap_or(0);
    }
    false
}

/// C# `TailMergedEliminatedReceiverBefore`（716–822）：接收者只在各前驱末尾被
/// 空检查/定型值恢复、φ 汇合处直接调用时，为每个前驱插一句 `phi = 整颗值`。
fn tail_merged_eliminated_receiver_before(
    block: &SemanticBlock,
    statement_index: usize,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    let raw_incoming = ctx.predecessors.get(&block.id)?;
    let mut incoming: Vec<i32> = Vec::new();
    for pred in raw_incoming {
        if !incoming.contains(pred) {
            incoming.push(*pred);
        }
    }
    if incoming.len() < 2
        || incoming.len() > 16
        || incoming.contains(&block.id)
        || incoming.iter().any(|pred| {
            !ctx.blocks.contains_key(pred) || ctx.dominators.dominates(block.id, *pred)
        })
    {
        return None;
    }

    let has_call_before_in_block = block
        .statements
        .iter()
        .take(statement_index)
        .any(|statement| {
            SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|item| {
                    matches!(
                        item.kind,
                        SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::NewObject { .. }
                    )
                })
        });

    let mut matched: Option<Vec<Arc<SemanticExpression>>> = None;
    if !has_call_before_in_block {
        matched = match_all_predecessors(&incoming, |pred| {
            let pred_block = ctx.blocks.get(&pred)?;
            checked_receiver_before(pred_block, pred_block.statements.len(), declaring, ctx)
        });
    }
    if matched.is_none() {
        matched = match_all_predecessors(&incoming, |pred| {
            let pred_block = ctx.blocks.get(&pred)?;
            find_typed_value_before(pred_block, pred_block.statements.len(), declaring, ctx)
        });
    }
    let matched = matched?;
    if matched
        .iter()
        .all(|item| same_pure_receiver(item, &matched[0]))
    {
        return Some(matched[0].clone());
    }

    let receiver_type = if ctx.lookup.is_value_type(declaring, Some(ctx.owner)) == Some(true) {
        TypeConstraint::ManagedValue {
            ty: declaring.clone(),
            evidence: evidence.clone(),
        }
    } else {
        TypeConstraint::ManagedReference {
            ty: Some(declaring.clone()),
            evidence: evidence.clone(),
        }
    };
    let phi_id = ctx.phi_state.next_local.get();
    ctx.phi_state.next_local.set(phi_id + 1);
    let phi = Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id: phi_id,
            preferred_name: None,
            ssa_identity: 0,
        },
        ty: receiver_type,
        evidence: evidence.clone(),
    });
    let mut insertions = ctx.phi_state.insertions.borrow_mut();
    for (index, pred_id) in incoming.iter().enumerate() {
        insertions
            .entry(*pred_id)
            .or_default()
            .push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: phi.clone(),
                    value: matched[index].clone(),
                },
                evidence: evidence.clone(),
            });
    }
    Some(phi)
}

/// C# `MatchAllPredecessors`（788–802）的本地闭包形态。
fn match_all_predecessors<F>(
    preds: &[i32],
    mut resolve: F,
) -> Option<Vec<Arc<SemanticExpression>>>
where
    F: FnMut(i32) -> Option<Arc<SemanticExpression>>,
{
    let mut values = Vec::with_capacity(preds.len());
    for pred in preds {
        let found = resolve(*pred)?;
        if !is_pure_receiver(&found) {
            return None;
        }
        values.push(found);
    }
    Some(values)
}

/// C# `IsPureReceiver`（804–810）。
fn is_pure_receiver(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            ..
        } => is_pure_receiver(receiver),
        SemanticExpressionKind::Field {
            is_static: true, ..
        } => true,
        _ => false,
    }
}

/// C# `SamePureReceiver`（812–821）。
fn same_pure_receiver(a: &SemanticExpression, b: &SemanticExpression) -> bool {
    match (&a.kind, &b.kind) {
        (
            SemanticExpressionKind::Local { id: left, .. },
            SemanticExpressionKind::Local { id: right, .. },
        ) => left == right,
        (
            SemanticExpressionKind::Parameter { index: left, .. },
            SemanticExpressionKind::Parameter { index: right, .. },
        ) => left == right,
        (
            SemanticExpressionKind::Field {
                key: left_key,
                is_static: left_static,
                receiver: left_receiver,
                ..
            },
            SemanticExpressionKind::Field {
                key: right_key,
                is_static: right_static,
                receiver: right_receiver,
                ..
            },
        ) if left_key == right_key && left_static == right_static => {
            match (left_receiver, right_receiver) {
                (None, None) => true,
                (Some(left), Some(right)) => same_pure_receiver(left, right),
                _ => false,
            }
        }
        _ => false,
    }
}

fn find_typed_value_before(
    block_in: &SemanticBlock,
    statement_index: usize,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
) -> Option<Arc<SemanticExpression>> {
    let lookup = ctx.lookup;
    let mut current_id = block_in.id;
    let mut upto = statement_index;
    for _hop in 0..=PREDECESSOR_HOPS {
        let current = ctx.blocks.get(&current_id)?;
        for index in (0..upto.min(current.statements.len())).rev() {
            let statement = &current.statements[index];
            let candidate: Option<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    if is_metadata_pointer(value) {
                        None
                    } else {
                        Some(target.clone())
                    }
                }
                SemanticStatementKind::ConditionalBranch { condition, .. } => {
                    if let SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } = &condition.kind
                        && matches!(operator.as_ref(), "==" | "!=")
                        && is_null_or_zero(right)
                    {
                        Some(left.clone())
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(candidate) = candidate
                && let Some(ty) = static_type(&candidate)
                && (TypeKey::same_definition(&ty, declaring)
                    || lookup.is_assignable_to(&ty, declaring, Some(ctx.owner)) == Some(true))
            {
                return Some(candidate);
            }
        }
        let incoming = ctx.predecessors.get(&current_id)?;
        if incoming.len() != 1 {
            return None;
        }
        current_id = incoming[0];
        upto = ctx.blocks.get(&current_id)?.statements.len();
    }
    None
}

fn checked_receiver_before(
    block_in: &SemanticBlock,
    statement_index: usize,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
) -> Option<Arc<SemanticExpression>> {
    let lookup = ctx.lookup;
    let mut current_id = block_in.id;
    let mut upto = statement_index;
    for _hop in 0..=PREDECESSOR_HOPS {
        let current = ctx.blocks.get(&current_id)?;
        for index in (0..upto.min(current.statements.len())).rev() {
            let statement = &current.statements[index];
            if let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &statement.kind
                && let SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } = &condition.kind
                && matches!(operator.as_ref(), "==" | "!=")
                && is_null_or_zero(right)
            {
                let failing = if operator.as_ref() == "==" {
                    *true_block
                } else {
                    *false_block
                };
                if !ImplicitCheckFolding::fails_with_null_reference(failing, ctx.blocks) {
                    continue;
                }
                if let Some(ty) = static_type(left)
                    && (TypeKey::same_definition(&ty, declaring)
                        || lookup.is_assignable_to(&ty, declaring, Some(ctx.owner)) == Some(true))
                {
                    return Some(left.clone());
                }
                if let Some(field) = try_resolve_checked_field(left, declaring, ctx) {
                    return Some(field);
                }
                return None;
            }
            if SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|n| {
                    matches!(
                        n.kind,
                        SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::NewObject { .. }
                    )
                })
            {
                return None;
            }
        }
        let incoming = ctx.predecessors.get(&current_id)?;
        if incoming.len() != 1 {
            return None;
        }
        current_id = incoming[0];
        upto = ctx.blocks.get(&current_id)?.statements.len();
    }
    None
}

fn try_resolve_checked_field(
    tested: &Arc<SemanticExpression>,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
) -> Option<Arc<SemanticExpression>> {
    let lookup = ctx.lookup;
    let mut current = tested.clone();
    for _ in 0..4 {
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            break;
        };
        let Some((_, _, defined)) = ctx.single.get(id) else {
            break;
        };
        current = defined.clone();
    }
    let (target, offset): (Arc<SemanticExpression>, i64) = match &current.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "load.unknown" && arguments.len() == 2 => (
            Arc::new(arguments[0].clone()),
            SemanticConstants::try_int64(&arguments[1])?,
        ),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "load.unknown" && arguments.len() == 1 => {
            let addr = Arc::new(arguments[0].clone());
            match &addr.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                    if let Some(off) = SemanticConstants::try_int64(&arguments[0]) {
                        (Arc::new(arguments[1].clone()), off)
                    } else if let Some(off) = SemanticConstants::try_int64(&arguments[1]) {
                        (Arc::new(arguments[0].clone()), off)
                    } else {
                        return None;
                    }
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "+" => {
                    if let Some(off) = SemanticConstants::try_int64(left) {
                        (right.clone(), off)
                    } else if let Some(off) = SemanticConstants::try_int64(right) {
                        (left.clone(), off)
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        _ => return None,
    };
    let mut unwrapped = target;
    for _ in 0..4 {
        let SemanticExpressionKind::Local { id, .. } = &unwrapped.kind else {
            break;
        };
        let Some((_, _, defined)) = ctx.single.get(id) else {
            break;
        };
        unwrapped = defined.clone();
    }
    let host_type = static_type(&unwrapped).or_else(|| {
        matches!(
            &unwrapped.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        )
        .then(|| ctx.owner.clone())
    })?;
    let field = lookup.find_instance_field(&host_type, offset, Some(ctx.owner))?;
    let field_type = match &field.ty {
        TypeConstraint::ManagedReference { ty: Some(t), .. } => t.clone(),
        _ => return None,
    };
    if !(TypeKey::same_definition(&field_type, declaring)
        || lookup.is_assignable_to(&field_type, declaring, Some(ctx.owner)) == Some(true))
    {
        return None;
    }
    Some(Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Field {
            key: field.key.clone(),
            receiver: Some(unwrapped),
            is_static: false,
        },
        field.ty.clone(),
        tested.evidence.clone(),
    )))
}

fn outer_this(
    self_param: Option<&SemanticExpression>,
    owner: &TypeKey,
    declaring: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    let self_p = self_param?;
    let field = lookup.find_instance_field_by_name(owner, "<>4__this", Some(owner))?;
    let captured = match &field.ty {
        TypeConstraint::ManagedReference { ty: Some(t), .. } => t.clone(),
        _ => return None,
    };
    if TypeKey::same_definition(&captured, declaring)
        || lookup.is_assignable_to(&captured, declaring, Some(owner)) == Some(true)
    {
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(Arc::new(self_p.clone())),
                is_static: false,
            },
            field.ty.clone(),
            evidence.clone(),
        )))
    } else {
        None
    }
}

fn stale_receiver(
    stale: &SemanticExpression,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
    block: &SemanticBlock,
    statement_index: usize,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Local { id, .. } = &stale.kind else {
        return None;
    };
    let (def_block, def_index, definition) = ctx.single.get(id)?;
    if !is_call_result(definition) {
        return None;
    }
    let mut checks = 0usize;
    let mut visited: IndexSet<i32> = IndexSet::new();
    let mut pending: Vec<(i32, usize)> = vec![(block.id, statement_index)];
    while let Some((block_id, upto)) = pending.pop() {
        let current = ctx.blocks.get(&block_id)?;
        let start = if block_id == *def_block && upto > *def_index {
            def_index + 1
        } else {
            0
        };
        for index in (start..upto.min(current.statements.len())).rev() {
            let statement = &current.statements[index];
            if SemanticExpressionWalk::all_statement(statement).iter().any(|n| {
                matches!(n.kind, SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. })
                    || matches!(&n.kind, SemanticExpressionKind::Local { id: nid, .. } if nid == id)
            }) {
                return None;
            }
            if is_runtime_null_check(statement, ctx.blocks).is_some() {
                checks += 1;
            }
        }
        if start > 0 {
            continue;
        }
        let incoming = ctx.predecessors.get(&block_id)?;
        if incoming.is_empty() {
            return None;
        }
        for previous in incoming.iter() {
            if *previous == block.id || !ctx.blocks.contains_key(previous) {
                return None;
            }
            if visited.insert(*previous) {
                if visited.len() > STALE_REGION_BLOCKS {
                    return None;
                }
                pending.push((*previous, ctx.blocks[previous].statements.len()));
            }
        }
    }
    if checks == 0 {
        let self_p = ctx.self_param?;
        return (TypeKey::same_definition(ctx.owner, declaring)
            || ctx
                .lookup
                .is_assignable_to(ctx.owner, declaring, Some(ctx.owner))
                == Some(true))
        .then(|| Arc::new(self_p.clone()));
    }
    let tested = nearest_check_before(block, statement_index, ctx)?;
    let ty = static_type(&tested)?;
    (TypeKey::same_definition(&ty, declaring)
        || ctx.lookup.is_assignable_to(&ty, declaring, Some(ctx.owner)) == Some(true))
    .then_some(tested)
}

fn is_call_result(value: &SemanticExpression) -> bool {
    matches!(value.kind, SemanticExpressionKind::Call { .. })
        || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("call."))
}

fn is_runtime_null_check(
    statement: &SemanticStatement,
    blocks: &IndexMap<i32, SemanticBlock>,
) -> Option<Arc<SemanticExpression>> {
    let SemanticStatementKind::ConditionalBranch {
        condition,
        true_block,
        false_block,
    } = &statement.kind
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
    if !matches!(operator.as_ref(), "==" | "!=") || SemanticConstants::try_int64(right) != Some(0) {
        return None;
    }
    let failing = if operator.as_ref() == "==" {
        *true_block
    } else {
        *false_block
    };
    ImplicitCheckFolding::fails_with_null_reference(failing, blocks).then(|| left.clone())
}

fn nearest_check_before(
    block_in: &SemanticBlock,
    statement_index: usize,
    ctx: &Ctx<'_>,
) -> Option<Arc<SemanticExpression>> {
    let mut current_id = block_in.id;
    let mut upto = statement_index;
    for _hop in 0..=PREDECESSOR_HOPS {
        let current = ctx.blocks.get(&current_id)?;
        for index in (0..upto.min(current.statements.len())).rev() {
            if let Some(tested) = is_runtime_null_check(&current.statements[index], ctx.blocks) {
                return Some(tested);
            }
        }
        let incoming = ctx.predecessors.get(&current_id)?;
        if incoming.len() != 1 {
            return None;
        }
        current_id = incoming[0];
        upto = ctx.blocks.get(&current_id)?.statements.len();
    }
    None
}

fn is_null_or_zero(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: khymics_core::ir::ConstValue::Null,
            ..
        }
    ) || SemanticConstants::try_int64(expression) == Some(0)
}

fn single_definitions(method: &SemanticMethod) -> IndexMap<i32, SingleDef> {
    let mut found: IndexMap<i32, SingleDef> = IndexMap::new();
    let mut repeated: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                if found.contains_key(id) {
                    repeated.insert(*id);
                } else {
                    found.insert(*id, (block.id, index, value.clone()));
                }
            }
        }
    }
    for id in &repeated {
        found.shift_remove(id);
    }
    found
}

fn narrow_only_locals(method: &SemanticMethod) -> IndexSet<i32> {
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
    let mut narrow: IndexSet<i32> = values.keys().copied().collect();
    loop {
        let mut changed = false;
        for (id, assigned) in &values {
            if narrow.contains(id)
                && !assigned.iter().all(|value| {
                    is_narrow(&value.ty)
                        || is_zero_constant(value)
                        || matches!(&value.kind, SemanticExpressionKind::Local { id: copied, .. } if narrow.contains(copied) || !values.contains_key(copied))
                })
            {
                narrow.shift_remove(id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    narrow
}

// ---- CopyWebs / downcast / allocated / dominating / static-of-class / interior ----

struct CopyWebs {
    assigned: IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    escaped: IndexSet<i32>,
}

impl CopyWebs {
    fn of(method: &SemanticMethod) -> CopyWebs {
        let mut assigned: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        let mut escaped: IndexSet<i32> = IndexSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigned.entry(*id).or_default().push(value.clone());
                }
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Unary { operator, operand } = &node.kind
                        && matches!(operator.as_ref(), "&" | "ref" | "out")
                        && let SemanticExpressionKind::Local { id, .. } = &operand.kind
                    {
                        escaped.insert(*id);
                    }
                }
            }
        }
        CopyWebs { assigned, escaped }
    }

    fn only_this_or_junk(&self, receiver: i32, undefined: &IndexSet<i32>) -> bool {
        let mut pending: Vec<i32> = vec![receiver];
        let mut visited: IndexSet<i32> = IndexSet::new();
        while let Some(id) = pending.pop() {
            if !visited.insert(id) {
                continue;
            }
            if visited.len() > 16 || self.escaped.contains(&id) {
                return false;
            }
            let Some(values) = self.assigned.get(&id) else {
                return false;
            };
            for value in values {
                if matches!(
                    &value.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) || is_narrow(&value.ty)
                    || matches!(
                        &value.kind,
                        SemanticExpressionKind::Constant {
                            value: khymics_core::ir::ConstValue::Null,
                            ..
                        }
                    )
                    || SemanticConstants::try_int64(value) == Some(0)
                    || matches!(&value.kind, SemanticExpressionKind::Local { id: never, .. } if undefined.contains(never))
                {
                    continue;
                }
                let SemanticExpressionKind::Local { id: copied, .. } = &value.kind else {
                    return false;
                };
                pending.push(*copied);
            }
        }
        true
    }
}

fn local_reads_count(method: &SemanticMethod) -> IndexMap<i32, i32> {
    let mut reads: IndexMap<i32, i32> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let nodes: Vec<Arc<SemanticExpression>> =
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(target.kind, SemanticExpressionKind::Local { .. })
                {
                    SemanticExpressionWalk::all(Some(value))
                } else {
                    SemanticExpressionWalk::all_statement(statement)
                };
            for node in nodes {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    *reads.entry(*id).or_insert(0) += 1;
                }
            }
        }
    }
    reads
}

fn checks_another_receiver(declaring: &TypeKey, ctx: &Ctx<'_>) -> bool {
    ctx.blocks.values().any(|block| {
        block.statements.last().is_some_and(|last| {
            is_runtime_null_check_pub(last, ctx.blocks).is_some_and(|tested| {
                !matches!(
                    &tested.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) && match static_type(&tested) {
                    None => true,
                    Some(ty) => {
                        TypeKey::same_definition(&ty, declaring)
                            || ctx.lookup.is_assignable_to(&ty, declaring, Some(ctx.owner))
                                == Some(true)
                            || ctx.lookup.is_assignable_to(declaring, &ty, Some(ctx.owner))
                                == Some(true)
                    }
                }
            })
        })
    })
}

fn is_runtime_null_check_pub(
    statement: &SemanticStatement,
    blocks: &IndexMap<i32, SemanticBlock>,
) -> Option<Arc<SemanticExpression>> {
    is_runtime_null_check(statement, blocks)
}

fn unused_downcast_before(
    block: &SemanticBlock,
    statement_index: usize,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
) -> Option<Arc<SemanticExpression>> {
    let mut found: Option<Arc<SemanticExpression>> = None;
    let mut found_block = -1i32;
    for candidate in ctx.blocks.values() {
        if !ctx.dominators.dominates(candidate.id, block.id) {
            continue;
        }
        if found.is_some()
            && candidate.id != found_block
            && ctx.dominators.dominates(candidate.id, found_block)
        {
            continue;
        }
        let limit = if candidate.id == block.id {
            statement_index
        } else {
            candidate.statements.len()
        };
        for index in (0..limit.min(candidate.statements.len())).rev() {
            let statement = &candidate.statements[index];
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: cast_id, .. } = &target.kind else {
                continue;
            };
            let SemanticExpressionKind::Unary { operator, operand } = &value.kind else {
                continue;
            };
            if operator.as_ref() != "cast" {
                continue;
            }
            let (Some(cast_to), Some(cast_from)) = (
                match &target.ty {
                    TypeConstraint::ManagedReference { ty: Some(k), .. } => Some(k.clone()),
                    _ => None,
                },
                match &operand.ty {
                    TypeConstraint::ManagedReference { ty: Some(k), .. } => Some(k.clone()),
                    _ => None,
                },
            ) else {
                continue;
            };
            if ctx.single.contains_key(cast_id)
                && ctx.reads_count.get(cast_id).copied().unwrap_or(0) == 0
                && !TypeKey::same_definition(&cast_from, &cast_to)
                && (TypeKey::same_definition(&cast_to, declaring)
                    || ctx
                        .lookup
                        .is_assignable_to(&cast_to, declaring, Some(ctx.owner))
                        == Some(true))
                && ctx
                    .lookup
                    .is_assignable_to(&cast_from, &cast_to, Some(ctx.owner))
                    == Some(false)
                && ctx
                    .lookup
                    .is_assignable_to(&cast_to, &cast_from, Some(ctx.owner))
                    == Some(true)
            {
                found = Some(target.clone());
                found_block = candidate.id;
                break;
            }
        }
    }
    found
}

fn allocated_receiver_before(
    call_block: i32,
    statement_index: usize,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
) -> Option<Arc<SemanticExpression>> {
    let mut best: Option<Arc<SemanticExpression>> = None;
    let mut best_at: (i32, i32) = (-1, -1);
    for (id, (definition_block, definition_index, value)) in ctx.single.iter() {
        let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind else {
            continue;
        };
        if !matches!(value.ty, TypeConstraint::ManagedReference { .. }) {
            continue;
        }
        if !(TypeKey::same_definition(object_type, declaring)
            || ctx
                .lookup
                .is_assignable_to(object_type, declaring, Some(ctx.owner))
                == Some(true))
        {
            continue;
        }
        let dominates = if *definition_block == call_block {
            (*definition_index as i32) < statement_index as i32
        } else {
            ctx.dominators.dominates(*definition_block, call_block)
        };
        if !dominates {
            continue;
        }
        let better = match &best {
            None => true,
            Some(_) => {
                (*definition_block == best_at.0 && (*definition_index as i32) > best_at.1)
                    || (*definition_block != best_at.0
                        && ctx.dominators.dominates(best_at.0, *definition_block))
            }
        };
        if better {
            best = Some(Arc::new(SemanticExpression::local(
                *id,
                None,
                TypeConstraint::ManagedReference {
                    ty: Some(object_type.clone()),
                    evidence: value.evidence.clone(),
                },
                value.evidence.clone(),
            )));
            best_at = (*definition_block, *definition_index as i32);
        }
    }
    best
}

fn dominating_typed_receiver_before(
    block: &SemanticBlock,
    statement_index: usize,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
) -> Option<Arc<SemanticExpression>> {
    let matches_declaring = |candidate: &SemanticExpression| -> bool {
        static_type(candidate).is_some_and(|ty| {
            !is_system_object(&ty)
                && (TypeKey::same_definition(&ty, declaring)
                    || ctx.lookup.is_assignable_to(&ty, declaring, Some(ctx.owner)) == Some(true))
        })
    };
    let mut best: Option<Arc<SemanticExpression>> = None;
    let mut best_at: (i32, i32) = (-1, -1);
    let mut best_is_prior = false;
    for candidate_block in ctx.blocks.values() {
        if candidate_block.id != block.id && !ctx.dominators.dominates(candidate_block.id, block.id)
        {
            continue;
        }
        let limit = if candidate_block.id == block.id {
            statement_index
        } else {
            candidate_block.statements.len()
        };
        for index in 0..limit.min(candidate_block.statements.len()) {
            let stmt = &candidate_block.statements[index];
            for node in SemanticExpressionWalk::all_statement(stmt) {
                if let SemanticExpressionKind::Call {
                    receiver: Some(recv),
                    ..
                } = &node.kind
                    && matches!(
                        recv.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    )
                    && !is_eliminated_receiver(recv)
                    && matches_declaring(recv)
                {
                    let better = match &best {
                        None => true,
                        Some(_) => {
                            true && (!best_is_prior
                                || (candidate_block.id == best_at.0 && (index as i32) > best_at.1)
                                || (candidate_block.id != best_at.0
                                    && ctx.dominators.dominates(best_at.0, candidate_block.id)))
                        }
                    };
                    if better {
                        best = Some(recv.clone());
                        best_at = (candidate_block.id, index as i32);
                        best_is_prior = true;
                    }
                }
            }
            if let SemanticStatementKind::Assign { target, value: _ } = &stmt.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && ctx.single.contains_key(id)
                && !is_metadata_pointer(&through_copies(value_arc(stmt).clone(), ctx.single))
                && matches_declaring(target)
            {
                let better = match &best {
                    None => true,
                    Some(_) => {
                        !best_is_prior
                            && ((candidate_block.id == best_at.0 && (index as i32) > best_at.1)
                                || (candidate_block.id != best_at.0
                                    && ctx.dominators.dominates(best_at.0, candidate_block.id)))
                    }
                };
                if better {
                    best = Some(target.clone());
                    best_at = (candidate_block.id, index as i32);
                    best_is_prior = false;
                }
            }
        }
    }
    best
}

fn value_arc(statement: &SemanticStatement) -> &Arc<SemanticExpression> {
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => value,
        _ => unreachable!(),
    }
}

fn static_of_class_pointer(
    receiver: &SemanticExpression,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    let statics = ctx.statics?;
    let value = match &receiver.kind {
        SemanticExpressionKind::Local { id, .. } => ctx
            .single
            .get(id)
            .map(|(_, _, v)| v.clone())
            .unwrap_or_else(|| Arc::new(receiver.clone())),
        _ => Arc::new(receiver.clone()),
    };
    if !is_metadata_pointer(&value) {
        return None;
    }
    let klass = match &value.ty {
        TypeConstraint::ManagedReference { ty: Some(k), .. } => k.clone(),
        _ => match &receiver.ty {
            TypeConstraint::ManagedReference { ty: Some(k), .. } => k.clone(),
            _ => return None,
        },
    };
    let binding = statics.find_static_field(&klass, 0)?;
    let declared = match &binding.ty {
        TypeConstraint::ManagedReference { ty: Some(k), .. } => k.clone(),
        _ => return None,
    };
    let generic = klass.generic_arguments.len() == 1 && is_bare_parameter_key_local(&declared);
    let chosen = if generic {
        klass.generic_arguments[0].clone()
    } else {
        declared
    };
    if !(TypeKey::same_definition(&chosen, declaring)
        || ctx
            .lookup
            .is_assignable_to(&chosen, declaring, Some(ctx.owner))
            == Some(true))
    {
        return None;
    }
    let mut key = binding.key.clone();
    if generic {
        key.declaring_type = chosen.clone();
    }
    Some(Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Field {
            key,
            receiver: None,
            is_static: true,
        },
        TypeConstraint::ManagedReference {
            ty: Some(chosen),
            evidence: evidence.clone(),
        },
        evidence.clone(),
    )))
}

fn is_bare_parameter_key_local(key: &TypeKey) -> bool {
    key.assembly.is_empty()
        && key.namespace.is_empty()
        && !key.is_constructed()
        && (key.name.as_ref() == "T"
            || key.name.as_ref() == "TM"
            || (key.name.as_ref().starts_with('T')
                && key.name[1..].chars().all(|c| c.is_ascii_digit())))
}

fn is_interior_pointer_receiver(
    receiver: &SemanticExpression,
    declaring: &TypeKey,
    ctx: &Ctx<'_>,
) -> bool {
    if ctx.lookup.is_value_type(declaring, Some(ctx.owner)) == Some(true) {
        return false;
    }
    let value = match &receiver.kind {
        SemanticExpressionKind::Local { id, .. } => ctx
            .single
            .get(id)
            .map(|(_, _, v)| v.clone())
            .unwrap_or_else(|| Arc::new(receiver.clone())),
        _ => Arc::new(receiver.clone()),
    };
    if FrameAddressSlotFolding::frame_offset(&value, ctx.single_values, 0).is_some() {
        return true;
    }
    let (left, right) = match &value.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "add") => (left.clone(), right.clone()),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => (
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
        ),
        _ => return false,
    };
    (matches!(left.ty, TypeConstraint::ManagedReference { .. })
        && SemanticConstants::try_int64(&right).is_some_and(|o| o != 0))
        || (matches!(right.ty, TypeConstraint::ManagedReference { .. })
            && SemanticConstants::try_int64(&left).is_some_and(|o| o != 0))
}
