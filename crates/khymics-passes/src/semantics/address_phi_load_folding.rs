//! Port of `Khymics.Decompiler/Semantics/AddressPhiLoadFolding.cs`.
//! NOTE(port): 全量移植（含 `SplitConstantOffsetLoads`、`SplitAddressPhiStores`、
//! `SplitSharedWriteTail` 与 `MayAliasPrecedingWrites` 的别名证明、各臂地址识别与链式 φ 回溯）。
//! 适配点：C# `RuntimeIntrinsic.Operation`（Unbox/Box/IsInst/CastClass/IsAssignableFrom/
//! ObjectNew/ArrayNew/MetadataInit）在 Rust IR 没有 `Operation` 字段，按内在名认（`il2cpp.unbox`
//! 等，见 `is_unbox_intrinsic` / `is_non_mutating_operation`，与既有趟口径一致）；
//! `ReferenceEqualityComparer` 计划表按 `Arc` 同一分配认键，替换走 `replace_by_reference` 的结构相等查找；
//! `CallCompletesBefore` 的结点身份按 `Arc` 同一性或结构相等认首个命中（跨语句推进无差，同一语句两颗同形
//! load 夹一次调用时按保守侧处理）；`ArrayAddressing::try_slot` 的游标表传 `None`。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::array_addressing::ArrayAddressing;
use super::async_await_plan;
use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::lockstep_address_rebasing::LockstepAddressRebasing;
use super::runtime_operations::RuntimeOperation;

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_dump::SemanticDump;
use super::semantic_flow::SemanticFlow;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, InstanceFieldBinding};
use super::writeback_folding::{ADDRESS_WRITEBACK, STORE_WRITEBACK};

pub struct AddressPhiLoadFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// clang 把 `c ? a.f : b.g` 合成「各臂只算地址、汇合后取一次值」：前驱里 `p = &a.f` / `p = &b.g`，
/// 汇合块里 `load(p)`（LLVM InstCombine 把 φ(load a, load b) 收成 load(φ(a, b))）。地址的 φ 对不上任何字段，
/// 这次读就只能留成一条访存。
///
/// 反过来做：每条臂在算出地址处各读一次，写进同一个新局部；汇合块里读这个局部。之后字段折叠把各臂的读落到字段上。
/// 合法的前提与那次折叠相同：汇合块的每个前驱都只跳到汇合块，并在里面给 p 赋一个地址（基址 + 常量位移，
/// 不引用 p 自己）；从这次赋值到汇合块里的读之间没有写内存的语句（写、调用），汇合块也不在读之前改 p。
/// 中间有写的那条路径，读改放在它进汇合块前的最后一个前驱末尾（地址到那里不变时）。
/// 栈上的地址交给栈帧到达定义，不在这里动。
pub struct AddressPhiLoadFolding;

impl AddressPhiLoadFolding {
    pub fn apply(
        method: SemanticMethod,
        static_fields: Option<i64>,
        layout: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        apply_result(method, static_fields, layout).method
    }
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;
type ArmDef = (i32, i32, Arc<SemanticExpression>);

/// IL2CPP_TRACE_ADDRPHI=1：列读不搬回各臂的地址 φ（这些读随后会被当字段值，读的时机可能提前到地址算出来的地方）。
fn trace_missed() -> bool {
    crate::cached_env!("IL2CPP_TRACE_ADDRPHI") == Some("1")
}

pub fn apply_result(
    method: SemanticMethod,
    static_fields: Option<i64>,
    layout: Option<&dyn IInstanceFieldLookup>,
) -> AddressPhiLoadFoldingResult {
    apply_core(method, static_fields, layout)
}

fn distinct_ids(ids: &[i32]) -> Vec<i32> {
    let mut seen: HashSet<i32> = HashSet::new();
    let mut out: Vec<i32> = Vec::new();
    for id in ids {
        if seen.insert(*id) {
            out.push(*id);
        }
    }
    out
}

fn all_of(expression: &Arc<SemanticExpression>) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all(Some(expression))
}

fn walk_value(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn preferred_name_is(expression: &SemanticExpression, names: &[&str]) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local {
            preferred_name: Some(name),
            ..
        } => names.iter().any(|candidate| name.as_ref() == *candidate),
        _ => false,
    }
}

fn is_string_reference_type(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
        if key.name.as_ref() == "String" && key.namespace.as_ref() == "System")
}

fn intrinsic_name(expression: &SemanticExpression) -> Option<&str> {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => Some(name.as_ref()),
        _ => None,
    }
}

fn intrinsic_arguments(expression: &SemanticExpression) -> Option<&[SemanticExpression]> {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => Some(arguments),
        _ => None,
    }
}

fn clone_with_intrinsic_name(expression: &SemanticExpression, name: &str) -> SemanticExpression {
    let mut next = expression.clone();
    if let SemanticExpressionKind::RuntimeIntrinsic { name: slot, .. } = &mut next.kind {
        *slot = Arc::from(name);
    }
    next
}

fn clone_with_arguments(
    expression: &SemanticExpression,
    arguments: Vec<SemanticExpression>,
) -> SemanticExpression {
    let mut next = expression.clone();
    if let SemanticExpressionKind::RuntimeIntrinsic {
        arguments: slot, ..
    } = &mut next.kind
    {
        *slot = Arc::from(arguments);
    }
    next
}

fn clone_with_argument(
    expression: &SemanticExpression,
    index: usize,
    value: SemanticExpression,
) -> SemanticExpression {
    let mut arguments = intrinsic_arguments(expression)
        .map(<[SemanticExpression]>::to_vec)
        .unwrap_or_default();
    if index >= arguments.len() {
        arguments.resize(index + 1, value.clone());
    }
    arguments[index] = value;
    clone_with_arguments(expression, arguments)
}

fn new_local(
    id: i32,
    ty: TypeConstraint,
    evidence: khymics_core::evidence::EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::local(id, None, ty, evidence))
}

fn assign_statement(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: khymics_core::evidence::EvidenceSet,
) -> SemanticStatement {
    SemanticStatement::new(SemanticStatementKind::Assign { target, value }, evidence)
}

fn is_unbox_intrinsic(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
        if !arguments.is_empty()
            && expression.runtime_operation() == Some(RuntimeOperation::Unbox))
}

fn is_non_mutating_operation(expression: &SemanticExpression) -> bool {
    matches!(
        expression.runtime_operation(),
        Some(
            RuntimeOperation::Box
                | RuntimeOperation::IsInst
                | RuntimeOperation::CastClass
                | RuntimeOperation::IsAssignableFrom
                | RuntimeOperation::ObjectNew
                | RuntimeOperation::ArrayNew
                | RuntimeOperation::MetadataInit
        )
    )
}

fn plan_contains(
    plans: &[(Arc<SemanticExpression>, Arc<SemanticExpression>)],
    load: &Arc<SemanticExpression>,
) -> bool {
    plans
        .iter()
        .any(|(from, _)| Arc::ptr_eq(from, load) || from.as_ref() == load.as_ref())
}

fn expression_kind_name(expression: &SemanticExpression) -> &'static str {
    match &expression.kind {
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

fn apply_core(
    method: SemanticMethod,
    static_fields: Option<i64>,
    layout: Option<&dyn IInstanceFieldLookup>,
) -> AddressPhiLoadFoldingResult {
    let context = method.method.declaring_type.clone();
    // 地址 φ 若处处就是另一颗对象 φ 加同一个常量，先改写成那样：读不必挪，字段折叠直接认得出。
    let (rebased_method, rebased) = LockstepAddressRebasing::apply(method.clone());
    if rebased > 0 {
        let rest = apply_result(rebased_method, static_fields, layout);
        return AddressPhiLoadFoldingResult {
            method: rest.method,
            folded: rest.folded + rebased,
        };
    }

    // 多赋值地址局部每条定义都是托管基址 + 同一个常量位移且仅作访存基址：直接把公共位移提到访存点，零读写移动。
    let (factored_method, factored) =
        LockstepAddressRebasing::factor_common_displacement(method.clone());
    if factored > 0 {
        let rest = apply_result(factored_method, static_fields, layout);
        return AddressPhiLoadFoldingResult {
            method: rest.method,
            folded: rest.folded + factored,
        };
    }

    let offsets = split_constant_offset_loads(&method);
    if offsets.folded > 0 {
        let rest = apply_result(offsets.method, static_fields, layout);
        return AddressPhiLoadFoldingResult {
            method: rest.method,
            folded: rest.folded + offsets.folded,
        };
    }

    // 单块内的条件地址选择（csel(c, &a.f, &b.g) 或对齐 orr(base, c ? 0 : 4)）：读分配进 select、写/读改写拆成条件分支。
    let selected_addresses =
        crate::semantics::select_address_splitting::apply_result(method.clone());
    if selected_addresses.split > 0 {
        let rest = apply_result(selected_addresses.method, static_fields, layout);
        return AddressPhiLoadFoldingResult {
            method: rest.method,
            folded: rest.folded + selected_addresses.split,
        };
    }

    let definitions = SemanticDefinitions::collect(&method);
    let blocks: IndexMap<i32, SemanticBlock> = method
        .blocks
        .iter()
        .map(|block| (block.id, block.clone()))
        .collect();
    let predecessors = SemanticFlow::predecessors(&method, true, None);
    let mut next_local: i32 = method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .flat_map(SemanticExpressionWalk::all_statement)
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .max()
        .unwrap_or(0)
        + 1;
    let mut assigned_parameters_value: HashSet<i32> = HashSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Parameter { index, .. } = &target.kind
            {
                assigned_parameters_value.insert(*index);
            }
        }
    }
    let assigned_parameters: &HashSet<i32> = &assigned_parameters_value;

    if let Some(unshared) = split_shared_write_tail(
        &method,
        &blocks,
        &predecessors,
        &definitions,
        static_fields,
        assigned_parameters,
        layout,
    ) {
        return apply_result(unshared, static_fields, layout);
    }

    if let Some((stores_method, stores_folded)) = split_address_phi_stores(
        &method,
        &blocks,
        &predecessors,
        &definitions,
        static_fields,
        assigned_parameters,
        next_local,
        layout,
    ) {
        let rest = apply_result(stores_method, static_fields, layout);
        return AddressPhiLoadFoldingResult {
            method: rest.method,
            folded: rest.folded + stores_folded,
        };
    }

    let mut plans: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = Vec::new();
    let mut insertions: IndexMap<(i32, i32), Vec<SemanticStatement>> = IndexMap::new();
    let mut folded: i32 = 0;
    for block in &method.blocks {
        let mut preceding_managed_writes: Vec<Arc<SemanticExpression>> = Vec::new();
        for index in 0..block.statements.len() {
            let statement = &block.statements[index];
            let loads: Vec<Arc<SemanticExpression>> =
                SemanticExpressionWalk::all_statement(statement)
                    .into_iter()
                    .filter(|node| is_scalar_load(node))
                    .collect();
            for load in loads {
                if trace_missed()
                    && !plan_contains(&plans, &load)
                    && let Some(arguments) = intrinsic_arguments(&load)
                    && !arguments.is_empty()
                    && let Some(missed_id) = local_id(&arguments[0])
                    && !definitions.contains_key(&missed_id)
                {
                    let (missed_arms, missed_why) = arm_definitions(
                        block.id,
                        &predecessors,
                        &blocks,
                        missed_id,
                        displacement(&load),
                        &definitions,
                        static_fields,
                        assigned_parameters,
                        Some(&load.ty),
                        layout,
                        &context,
                    );
                    if missed_arms.is_none() {
                        let mut all_addresses: Vec<String> = Vec::new();
                        for item in method.blocks.iter().flat_map(|item| item.statements.iter()) {
                            if let SemanticStatementKind::Assign { target, value } = &item.kind
                                && local_id(target) == Some(missed_id)
                            {
                                all_addresses.push(
                                    if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ptr.add" || name.as_ref() == ADDRESS_WRITEBACK)
                                        || matches!(&value.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "+")
                                    {
                                        "addr".to_string()
                                    } else {
                                        expression_kind_name(value).to_string()
                                    },
                                );
                            }
                        }
                        eprintln!(
                            "[addrphi-missed] {} B{} {} defs={} why={}",
                            method.method,
                            block.id,
                            missed_id,
                            all_addresses.join(","),
                            missed_why.unwrap_or_default()
                        );
                    }
                }

                if plan_contains(&plans, &load) || call_completes_before(statement, &load) {
                    continue;
                }
                let Some(arguments) = intrinsic_arguments(&load) else {
                    continue;
                };
                if arguments.is_empty() {
                    continue;
                }
                let Some((pointer_id, total_displacement)) = try_phi_pointer(
                    block,
                    index as i32,
                    &arguments[0],
                    displacement(&load),
                    &definitions,
                ) else {
                    continue;
                };
                if !pointer_unmodified_before(block, index, pointer_id) {
                    continue;
                }
                let (Some(arms), _) = arm_definitions(
                    block.id,
                    &predecessors,
                    &blocks,
                    pointer_id,
                    total_displacement,
                    &definitions,
                    static_fields,
                    assigned_parameters,
                    Some(&load.ty),
                    layout,
                    &context,
                ) else {
                    continue;
                };
                if arms.len() < 2 {
                    continue;
                }
                if may_alias_preceding_writes(
                    &preceding_managed_writes,
                    &arms,
                    total_displacement,
                    &load.ty,
                    &definitions,
                    static_fields,
                    layout,
                    &context,
                ) {
                    continue;
                }

                // 汇合处的字段名是降层对着 φ 地址猜的（load.field_candidate）：各臂的读按各自的确切地址重新解。
                let mut read = if intrinsic_name(&load) == Some("load.unknown") {
                    (*load).clone()
                } else {
                    clone_with_intrinsic_name(&load, "load.unknown")
                };
                if total_displacement != displacement(&load) {
                    read = with_displacement(&read, total_displacement);
                }

                let target = new_local(next_local, load.ty.clone(), load.evidence.clone());
                next_local += 1;
                for (arm_block, at, address) in &arms {
                    insertions
                        .entry((*arm_block, *at))
                        .or_default()
                        .push(assign_statement(
                            target.clone(),
                            load_at(&read, address, &definitions, 0),
                            load.evidence.clone(),
                        ));
                }

                plans.push((load.clone(), target));
                folded += 1;
            }

            if writes_memory(statement) {
                // 仅当写语句是纯托管字段 / 数组元素写（不含调用或未建模存储）时记录下来，
                // 后续同一块里对不重叠字段 / 不兼容值类型数组元素的地址 φ 读仍可安全搬回各臂（ECMA-335 堆别名不变量）。
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(
                        target.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    )
                    && !all_of(value)
                        .iter()
                        .any(|node| may_write_in_expression(node))
                    && !all_of(target)
                        .iter()
                        .any(|node| may_write_in_expression(node))
                {
                    preceding_managed_writes.push(target.clone());
                    continue;
                }

                break;
            }
        }
    }

    if folded == 0 {
        return AddressPhiLoadFoldingResult { method, folded: 0 };
    }

    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let arm_block_ids = distinct_ids(&insertions.keys().map(|(arm, _)| *arm).collect::<Vec<i32>>());
    for arm in arm_block_ids {
        let original = &blocks[&arm];
        let mut builder: Vec<SemanticStatement> = Vec::new();
        if let Some(leading) = insertions.get(&(arm, -1)) {
            builder.extend(leading.iter().cloned());
        }
        for (stmt_index, original_statement) in original.statements.iter().enumerate() {
            builder.push(original_statement.clone());
            if let Some(added) = insertions.get(&(arm, stmt_index as i32)) {
                builder.extend(added.iter().cloned());
            }
        }
        rewritten.insert(
            arm,
            SemanticBlock::with_exception_successors(
                original.id,
                Arc::from(builder),
                original.exception_successors.clone(),
            ),
        );
    }

    let with_loads = SemanticReachability::keep_reachable(&method, &rewritten);
    AddressPhiLoadFoldingResult {
        method: SemanticReachability::replace_by_reference(&with_loads, &plans),
        folded,
    }
}

fn may_write_in_expression(expression: &SemanticExpression) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::Await { .. }
            | SemanticExpressionKind::Lambda { .. }
            | SemanticExpressionKind::StackAlloc { .. }
    ) || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.starts_with("call.") || name.starts_with("store."))
}

/// 判定本块先前已发生的托管写（字段或数组元素）是否可能与任一 φ 臂的读位置重叠。
/// 仅当能依据 ECMA-335 类型/偏移不变量证明完全不相交时返回 `false`：
/// 1) 写的是数组元素而臂读的是对象字段（或反之）；
/// 2) 写的是值类型数组 `T1[]` 的元素（或其子字段区间 `[wStart, wEnd)`），臂读的是不同值类型数组 `T2[]`，
///    或是同一值类型 `T1[]` 内互不重叠的字节区间 `[rStart, rEnd)`（如写 `a.x`@[0,4) 改不到读 `a.y`@[4,8)）。
fn may_alias_preceding_writes(
    preceding_writes: &[Arc<SemanticExpression>],
    arms: &[ArmDef],
    total_displacement: i64,
    load_type: &TypeConstraint,
    definitions: &Definitions,
    static_fields: Option<i64>,
    layout: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> bool {
    if preceding_writes.is_empty() {
        return false;
    }

    let read_size = scalar_byte_width(load_type);
    for written in preceding_writes {
        let written_array = try_describe_array_element_write(written, layout, context);
        for (_, _, arm_address) in arms {
            if !are_provably_disjoint(
                written,
                written_array.as_ref(),
                arm_address,
                total_displacement,
                read_size,
                definitions,
                static_fields,
                layout,
                context,
                0,
            ) {
                return true;
            }
        }
    }

    false
}

#[derive(Clone)]
struct ArrayElementWriteInfo {
    element_type: TypeKey,
    byte_start: Option<i64>,
    byte_end: Option<i64>,
}

fn value_type_key_of(
    constraint: &TypeConstraint,
    layout: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Option<TypeKey> {
    match constraint {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedReference {
            ty: Some(reference),
            ..
        } if layout.and_then(|lookup| lookup.is_value_type(reference, Some(context)))
            == Some(true) =>
        {
            Some(reference.clone())
        }
        _ => None,
    }
}

fn try_describe_array_element_write(
    target: &SemanticExpression,
    layout: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Option<ArrayElementWriteInfo> {
    let mut path: Vec<FieldKey> = Vec::new();
    let mut current: &SemanticExpression = target;
    while let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
    } = &current.kind
    {
        path.push(key.clone());
        current = receiver;
    }

    let SemanticExpressionKind::ArrayElement { array, .. } = &current.kind else {
        return None;
    };
    let Some(elem_constraint) = ManagedArrayType::try_element(&array.ty) else {
        return None;
    };
    let Some(value_elem) = value_type_key_of(&elem_constraint, layout, context) else {
        return None;
    };

    if path.is_empty() || layout.is_none() {
        return Some(ArrayElementWriteInfo {
            element_type: value_elem,
            byte_start: None,
            byte_end: None,
        });
    }
    let layout = layout.expect("layout checked above");

    path.reverse();
    let mut owner = value_elem.clone();
    let mut offset: i64 = 0;
    for (position, path_key) in path.iter().enumerate() {
        let Some(fields) = layout.complete_unboxed_instance_fields(&owner, Some(context)) else {
            return Some(ArrayElementWriteInfo {
                element_type: value_elem,
                byte_start: None,
                byte_end: None,
            });
        };

        let mut binding: Option<InstanceFieldBinding> = None;
        let mut field_offset: Option<i64> = None;
        for (entry_offset, entry_binding) in &fields {
            if entry_binding.key.name.as_ref() == path_key.name.as_ref() {
                field_offset = Some(*entry_offset);
                binding = Some(entry_binding.clone());
                break;
            }
        }

        let (Some(binding), Some(unboxed_offset)) = (binding, field_offset) else {
            return Some(ArrayElementWriteInfo {
                element_type: value_elem,
                byte_start: None,
                byte_end: None,
            });
        };

        offset += unboxed_offset;
        if position == path.len() - 1 {
            let width = scalar_byte_width(&binding.ty);
            return Some(ArrayElementWriteInfo {
                element_type: value_elem,
                byte_start: (width > 0).then_some(offset),
                byte_end: (width > 0).then_some(offset + width),
            });
        }

        match &binding.ty {
            TypeConstraint::ManagedValue { ty: next_value, .. } => {
                owner = next_value.clone();
            }
            TypeConstraint::ManagedReference {
                ty: Some(next_reference),
                ..
            } if layout.is_value_type(next_reference, Some(context)) == Some(true) => {
                owner = next_reference.clone();
            }
            _ => {
                return Some(ArrayElementWriteInfo {
                    element_type: value_elem,
                    byte_start: None,
                    byte_end: None,
                });
            }
        }
    }

    Some(ArrayElementWriteInfo {
        element_type: value_elem,
        byte_start: None,
        byte_end: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn are_provably_disjoint(
    written: &SemanticExpression,
    written_array: Option<&ArrayElementWriteInfo>,
    arm_address: &SemanticExpression,
    total_displacement: i64,
    read_size: i64,
    definitions: &Definitions,
    static_fields: Option<i64>,
    layout: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
    depth: i32,
) -> bool {
    if depth > 4 {
        return false;
    }

    // 条件地址选择 `ssa.select(c, a, b)`（或指向它的单赋值局部）：两臂地址均与该写不相交才整体不相交。
    let resolved_owned: Arc<SemanticExpression> = if let SemanticExpressionKind::Local {
        id, ..
    } = &arm_address.kind
        && let Some(arm_def) = definitions.get(id)
        && matches!(&arm_def.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ssa.select")
    {
        arm_def.clone()
    } else {
        Arc::new(arm_address.clone())
    };
    let resolved_arm: &SemanticExpression = &resolved_owned;
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &resolved_arm.kind
        && name.as_ref() == "ssa.select"
        && arguments.len() == 3
    {
        return are_provably_disjoint(
            written,
            written_array,
            &arguments[1],
            total_displacement,
            read_size,
            definitions,
            static_fields,
            layout,
            context,
            depth + 1,
        ) && are_provably_disjoint(
            written,
            written_array,
            &arguments[2],
            total_displacement,
            read_size,
            definitions,
            static_fields,
            layout,
            context,
            depth + 1,
        );
    }

    // 字符串字面量槽是只读常量内存：任何堆写都不可能与之别名。
    if matches!(
        &resolved_arm.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Str(_),
            ..
        }
    ) && is_string_reference_type(&resolved_arm.ty)
    {
        return true;
    }

    if let Some((_, _, arm_field_offset, arm_element_type)) = ArrayAddressing::try_slot(
        arm_address,
        total_displacement,
        definitions,
        layout,
        Some(context),
        None,
    ) {
        // 写的是对象/静态字段，读的是数组元素：托管堆类别不相交。
        if written_array.is_none() && is_pure_non_array_field_write(written) {
            return true;
        }

        let Some(w_info) = written_array else {
            return false;
        };

        let Some(a_key) = value_type_key_of(&arm_element_type, layout, context) else {
            return false;
        };

        // 两种不同值类型数组（如 ControlPoint[] vs Vector3[]）永不别名。
        if !TypeKey::same_definition(&w_info.element_type, &a_key) {
            return true;
        }

        // 同一值类型数组内，读写子字段的字节区间互不重叠（如 [0, 4) vs [4, 8)）。
        return w_info.byte_start.is_some_and(|ws| {
            w_info.byte_end.is_some_and(|we| {
                read_size > 0 && (arm_field_offset >= we || arm_field_offset + read_size <= ws)
            })
        });
    }

    // 写的是数组元素（含 object[] 等引用类型数组），臂读的是对象/静态字段地址：ECMA-335 托管堆类别不相交。
    if (written_array.is_some() || !is_pure_non_array_field_write(written))
        && is_field_address(arm_address, definitions, static_fields, 0)
    {
        return true;
    }

    // 写的是对象/静态字段，臂读的也是对象/静态字段：依据 ECMA-335 类型系统与字段偏移判定非别名。
    if written_array.is_none()
        && let Some(write_field) = try_describe_field_write(written, layout, context)
        && let Some(arm_field) =
            try_describe_field_address(arm_address, total_displacement, definitions, static_fields)
    {
        if write_field.is_static != arm_field.is_static {
            return true;
        }

        if write_field.is_static {
            if !TypeKey::same_definition(&write_field.owner, &arm_field.owner) {
                return true;
            }

            return write_field.byte_start.is_some_and(|sws| {
                write_field.byte_end.is_some_and(|swe| {
                    read_size > 0
                        && (arm_field.offset >= swe || arm_field.offset + read_size <= sws)
                })
            });
        }

        if let Some(lookup) = layout
            && lookup.is_value_type(&write_field.owner, Some(context)) == Some(false)
            && lookup.is_value_type(&arm_field.owner, Some(context)) == Some(false)
            && lookup
                .find_instance_field(&arm_field.owner, arm_field.offset, Some(context))
                .is_some()
        {
            // 两个不具继承关系的引用类实例字段（如 TEdge.WindCnt vs Clipper.m_SubjFillType）在托管堆上永不别名。
            if lookup.is_assignable_to(&write_field.owner, &arm_field.owner, Some(context))
                == Some(false)
                && lookup.is_assignable_to(&arm_field.owner, &write_field.owner, Some(context))
                    == Some(false)
            {
                return true;
            }

            // 同类（或继承链）内互不重叠的字段字节区间（如 offset 108..112 vs offset 24..28）永不别名。
            if write_field.byte_start.is_some_and(|iws| {
                write_field.byte_end.is_some_and(|iwe| {
                    read_size > 0
                        && (arm_field.offset >= iwe || arm_field.offset + read_size <= iws)
                })
            }) {
                return true;
            }
        }
    }

    false
}

#[derive(Clone)]
struct FieldWriteInfo {
    is_static: bool,
    owner: TypeKey,
    byte_start: Option<i64>,
    byte_end: Option<i64>,
}

#[derive(Clone)]
struct FieldAddressInfo {
    is_static: bool,
    owner: TypeKey,
    offset: i64,
}

fn try_describe_field_write(
    written: &SemanticExpression,
    layout: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Option<FieldWriteInfo> {
    let mut path: Vec<(FieldKey, TypeConstraint)> = Vec::new();
    let mut current: &SemanticExpression = written;
    while let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
    } = &current.kind
    {
        path.push((key.clone(), current.ty.clone()));
        current = receiver;
    }

    if let SemanticExpressionKind::Field {
        key,
        is_static: true,
        ..
    } = &current.kind
    {
        return Some(FieldWriteInfo {
            is_static: true,
            owner: key.declaring_type.clone(),
            byte_start: None,
            byte_end: None,
        });
    }

    if path.is_empty() || matches!(current.kind, SemanticExpressionKind::ArrayElement { .. }) {
        return None;
    }

    let TypeConstraint::ManagedReference {
        ty: Some(ref_owner),
        ..
    } = &current.ty
    else {
        return None;
    };
    if layout.and_then(|lookup| lookup.is_value_type(ref_owner, Some(context))) == Some(true) {
        return None;
    }

    let (outermost_key, outermost_type) = path.last().expect("path checked non-empty");
    let owner_class = outermost_key.declaring_type.clone();
    let mut byte_start: Option<i64> = None;
    let mut byte_end: Option<i64> = None;
    if let Some(start) = layout.and_then(|lookup| lookup.instance_field_offset(outermost_key)) {
        if path.len() == 1 {
            let mut width = scalar_byte_width(outermost_type);
            if width <= 0
                && let TypeConstraint::ManagedValue { ty: val_key, .. } = outermost_type
                && let Some(lookup) = layout
            {
                width = lookup
                    .unboxed_instance_size(val_key, Some(context))
                    .map(i64::from)
                    .unwrap_or(0);
            }

            if width > 0 {
                byte_start = Some(start);
                byte_end = Some(start + width);
            }
        } else if let TypeConstraint::ManagedValue { ty: outer_val, .. } = outermost_type
            && let Some(lookup) = layout
            && let Some(outer_size) = lookup
                .unboxed_instance_size(outer_val, Some(context))
                .map(i64::from)
            && outer_size > 0
        {
            byte_start = Some(start);
            byte_end = Some(start + outer_size);
        }
    }

    Some(FieldWriteInfo {
        is_static: false,
        owner: owner_class,
        byte_start,
        byte_end,
    })
}

fn try_describe_field_address(
    address: &SemanticExpression,
    total_displacement: i64,
    definitions: &Definitions,
    static_fields: Option<i64>,
) -> Option<FieldAddressInfo> {
    let mut offset = total_displacement;
    let mut current: Arc<SemanticExpression> = Arc::new(address.clone());
    for _step in 0..6 {
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(definition) = definitions.get(id)
        {
            current = definition.clone();
            continue;
        }

        if let Some((inner, delta)) = try_peel_constant_address_offset(&current) {
            offset += delta;
            current = Arc::new(inner);
            continue;
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && (name.as_ref() == ADDRESS_WRITEBACK || name.as_ref() == STORE_WRITEBACK)
            && arguments.len() == 2
        {
            if let Some(wb_delta) = SemanticConstants::try_int64(&arguments[0]) {
                offset += wb_delta;
                current = Arc::new(arguments[1].clone());
                continue;
            }

            if let Some(wb_delta) = SemanticConstants::try_int64(&arguments[1]) {
                offset += wb_delta;
                current = Arc::new(arguments[0].clone());
                continue;
            }
        }

        break;
    }

    if let Some(storage) = static_fields
        && let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        && name.as_ref() == "load.unknown"
        && arguments.len() == 2
        && SemanticConstants::try_int64(&arguments[1]) == Some(storage)
    {
        let klass = &arguments[0];
        let resolved_klass_owned: Arc<SemanticExpression> =
            if let SemanticExpressionKind::Local { id, .. } = &klass.kind
                && let Some(klass_def) = definitions.get(id)
            {
                klass_def.clone()
            } else {
                Arc::new(klass.clone())
            };
        if let TypeConstraint::ManagedReference {
            ty: Some(static_owner),
            ..
        } = &resolved_klass_owned.ty
        {
            return Some(FieldAddressInfo {
                is_static: true,
                owner: static_owner.clone(),
                offset,
            });
        }
    }

    if matches!(
        current.kind,
        SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Field { .. }
    ) && !preferred_name_is(&current, &["sp", "x29"])
        && let TypeConstraint::ManagedReference {
            ty: Some(instance_owner),
            ..
        } = &current.ty
    {
        return Some(FieldAddressInfo {
            is_static: false,
            owner: instance_owner.clone(),
            offset,
        });
    }

    None
}

fn is_pure_non_array_field_write(written: &SemanticExpression) -> bool {
    let mut current: &SemanticExpression = written;
    while let SemanticExpressionKind::Field {
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &current.kind
    {
        current = receiver;
    }

    !matches!(current.kind, SemanticExpressionKind::ArrayElement { .. })
}

fn type_width_bits(ty: &TypeConstraint) -> i64 {
    match ty {
        TypeConstraint::Integer { width, .. } => i64::from(*width),
        TypeConstraint::Float { width, .. } => i64::from(*width),
        _ => 0,
    }
}

fn scalar_byte_width(ty: &TypeConstraint) -> i64 {
    match ty {
        TypeConstraint::Float { width, .. } if *width > 0 => (*width / 8).max(1) as i64,
        TypeConstraint::Integer { width, .. } if *width > 0 => ((*width + 7) / 8).max(1) as i64,
        TypeConstraint::Enum { underlying, .. } => {
            let bits = type_width_bits(underlying);
            if bits > 0 { (bits / 8).max(1) } else { 0 }
        }
        TypeConstraint::ManagedReference { .. }
        | TypeConstraint::NativePointer { .. }
        | TypeConstraint::ManagedByRef { .. } => 8,
        _ => 0,
    }
}

/// 解析读的基址是否为汇合点 φ 局部（直接是 φ，或是本块先前语句用 `ptr.add(C, phi)` / `phi + C`
/// 算出的单赋值常位移包装——clang 读结构体前几个字段时常先把 `phi + 32`、`phi + 36` 放进临时寄存器再无位移加载）。
fn try_phi_pointer(
    block: &SemanticBlock,
    use_index: i32,
    raw_base: &SemanticExpression,
    initial_displacement: i64,
    definitions: &Definitions,
) -> Option<(i32, i64)> {
    let mut total_displacement = initial_displacement;
    let mut current: Arc<SemanticExpression> = Arc::new(raw_base.clone());
    for _step in 0..6 {
        // 先直接剥离内联的常位移包装（SingleUseForwardSubstitution 常在 AddressPhiLoadFolding 前
        // 已把 `x9 = ptr.add(32, phi); load(x9)` 合并为 `load(ptr.add(32, phi))`）。
        if let Some((inner, delta)) = try_peel_constant_address_offset(&current) {
            total_displacement += delta;
            current = Arc::new(inner);
            continue;
        }

        let SemanticExpressionKind::Local {
            id: local_id_value, ..
        } = &current.kind
        else {
            return None;
        };
        let local_id_value = *local_id_value;

        // 优先查本块当前读之前的最近一次赋值：即使该局部在方法别处还有赋值（因而不在全局单赋值 definitions 表中），
        // 只要在本块读前刚由 `ptr.add(C, phi)` 定义过，它在读处就不是 φ 本身，而是常位移包装。
        let mut local_def: Option<Arc<SemanticExpression>> = None;
        for index in (0..use_index).rev() {
            if index < 0 || index as usize >= block.statements.len() {
                continue;
            }
            if let SemanticStatementKind::Assign { target, value } =
                &block.statements[index as usize].kind
                && local_id(target) == Some(local_id_value)
            {
                local_def = Some(value.clone());
                break;
            }
        }

        let Some(local_def) = local_def else {
            if !definitions.contains_key(&local_id_value) {
                return Some((local_id_value, total_displacement));
            }
            return None;
        };

        if let Some((inner, delta)) = try_peel_constant_address_offset(&local_def) {
            total_displacement += delta;
            current = Arc::new(inner);
            continue;
        }

        if matches!(local_def.kind, SemanticExpressionKind::Local { .. }) {
            current = local_def;
            continue;
        }

        return None;
    }

    None
}

fn try_peel_constant_address_offset(
    expression: &SemanticExpression,
) -> Option<(SemanticExpression, i64)> {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
            if let Some(delta) = SemanticConstants::try_int64(&arguments[0]) {
                return Some((arguments[1].clone(), delta));
            }
            if let Some(delta) = SemanticConstants::try_int64(&arguments[1]) {
                return Some((arguments[0].clone(), delta));
            }
            None
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            if let Some(delta) = SemanticConstants::try_int64(left) {
                return Some(((**right).clone(), delta));
            }
            if let Some(delta) = SemanticConstants::try_int64(right) {
                return Some(((**left).clone(), delta));
            }
            None
        }
        _ => None,
    }
}

fn with_displacement(load: &SemanticExpression, displacement_value: i64) -> SemanticExpression {
    let offset_expr = SemanticExpression::constant(
        ConstValue::I64(displacement_value),
        TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Unknown,
            evidence: load.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        load.evidence.clone(),
    );
    match intrinsic_arguments(load) {
        Some(arguments) if arguments.len() >= 2 => {
            let mut next_arguments = arguments.to_vec();
            next_arguments[1] = offset_expr;
            clone_with_arguments(load, next_arguments)
        }
        Some(arguments) => {
            let mut next_arguments = arguments.to_vec();
            next_arguments.push(offset_expr);
            clone_with_arguments(load, next_arguments)
        }
        None => clone_with_arguments(load, vec![offset_expr]),
    }
}

/// clang 把各臂上的一次写并到汇合之后（SimplifyCFG 把相同的写沉到汇合块：内联的 `ctrl1[i][axis] = value`，Vector4 的索引器
/// 各 case 写一个字段，合成「各臂只算字段地址、汇合后写一次」，Cinemachine SplineHelpers）：写是汇合块的第一句，地址是 φ。
/// 反做：把这句写放回每个前驱的末尾（无条件跳进汇合块之前）——对每条路径都是同一时刻执行，不要求值是纯的；
/// 地址换成这条路唯一到达的那一臂的地址（`IsArmAddress`、`IsStableAddress`），后面的写折叠才落得到字段上。
/// 值不是局部 / 常量时：纯的、操作数在汇合块的直接支配者末尾就已定、从那里到汇合块之间各路都不改时，在那里先算进一个新局部
/// （源码里右值本就先于索引器求值），各臂写这个局部；否则把值原样抄进各前驱（仍只在走到的那一条路上执行一次）。
#[allow(clippy::too_many_arguments)]
fn split_address_phi_stores(
    method: &SemanticMethod,
    blocks: &IndexMap<i32, SemanticBlock>,
    predecessors: &IndexMap<i32, Vec<i32>>,
    definitions: &Definitions,
    static_fields: Option<i64>,
    assigned_parameters: &HashSet<i32>,
    mut next_local: i32,
    layout: Option<&dyn IInstanceFieldLookup>,
) -> Option<(SemanticMethod, i32)> {
    let context = method.method.declaring_type.clone();
    let mut dominators: Option<SemanticDominators> = None;
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded: i32 = 0;
    let mut uses: Option<HashMap<i32, i32>> = None;
    for candidate in method.blocks.iter().cloned().collect::<Vec<_>>() {
        // 写之前只有给它算右值的纯临时量（单赋值、只用一次：LLVM 把右值拆成几步，`v3' = v3 * 2f; store(v3' - v4, p)`）：
        // 代回写的值里，求值时刻不变；写成了汇合块第一句再按下面拆。
        let mut join = candidate;
        if matches!(
            join.statements.first().map(|statement| &statement.kind),
            Some(SemanticStatementKind::Assign { .. })
        ) {
            let uses_ref = uses.get_or_insert_with(|| local_uses(method));
            if let Some(inlined) = inline_temporary_prefix(&join, definitions, uses_ref) {
                join = inlined;
            }
        }

        let Some(first) = join.statements.first() else {
            continue;
        };
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &first.kind
        else {
            continue;
        };
        if !(name.as_ref() == "store.unknown" || name.as_ref() == "store.compound") {
            continue;
        }
        if rewritten.contains_key(&join.id) {
            continue;
        }
        let Some(destination) = async_await_plan::store_destination_index(arguments) else {
            continue;
        };
        let Some(pointer_id) = local_id(&arguments[destination]) else {
            continue;
        };
        if definitions.contains_key(&pointer_id) {
            continue;
        }
        let Some(incoming) = predecessors.get(&join.id) else {
            continue;
        };
        let incoming_distinct = distinct_ids(incoming);
        if incoming_distinct.len() < 2 {
            continue;
        }

        let displacement_value = if destination + 1 < arguments.len() {
            SemanticConstants::try_int64(&arguments[destination + 1]).unwrap_or(0)
        } else {
            0
        };
        let mut routes: Vec<(i32, Arc<SemanticExpression>)> = Vec::new();
        let mut object_address = false;
        let mut rejected = false;
        for entry in &incoming_distinct {
            let entry = *entry;
            let last_is_branch_to_join = blocks
                .get(&entry)
                .and_then(|block| block.statements.last())
                .is_some_and(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Branch { target_block } if *target_block == join.id)
                });
            let reaching =
                unique_reaching_address(blocks, predecessors, definitions, entry, pointer_id);
            let Some((address, after)) = reaching else {
                rejected = true;
                break;
            };
            if rewritten.contains_key(&entry)
                || !last_is_branch_to_join
                || mentions_through_definitions(&address, pointer_id, definitions)
                || !unchanged_along(&address, &after, definitions, assigned_parameters)
                || !is_arm_address(
                    &address,
                    displacement_value,
                    definitions,
                    static_fields,
                    layout,
                    &context,
                    &mut object_address,
                    0,
                )
            {
                rejected = true;
                break;
            }
            routes.push((entry, address));
        }
        if rejected {
            routes.clear();
        }

        if routes.len() < 2 || !object_address {
            continue;
        }

        // 值：局部 / 常量照用；纯的复合式在直接支配者末尾先算一次（操作数到汇合块之间不变）；否则各前驱各抄一份。
        let dominators_ref = dominators.get_or_insert_with(|| SemanticDominators::compute(method));
        let values: Vec<SemanticExpression> = arguments[..destination].to_vec();
        let mut hoisted: Vec<SemanticStatement> = Vec::new();
        let mut hoist: Option<i32> = None;
        if let Some(head) = dominators_ref.immediate_dominator(join.id)
            && let Some(head_block) = blocks.get(&head)
            && matches!(
                head_block
                    .statements
                    .last()
                    .map(|statement| &statement.kind),
                Some(
                    SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                        | SemanticStatementKind::IndirectBranch { .. }
                )
            )
            && !rewritten.contains_key(&head)
        {
            hoist = Some(head);
        }

        let region = hoist.and_then(|top| region_between(predecessors, top, join.id));
        let stored: Vec<Arc<SemanticExpression>> = values
            .iter()
            .map(|value| {
                if matches!(
                    value.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Parameter { .. }
                ) || hoist.is_none()
                    || !is_pure_value(value)
                    || region.is_none()
                    || walk_value(value).iter().any(|node| {
                        (matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if region.as_ref().is_some_and(|set| assigned_in(blocks, set, *id))))
                            || (matches!(&node.kind, SemanticExpressionKind::Parameter { index, .. } if region.as_ref().is_some_and(|set| parameter_assigned_in(blocks, set, *index))))
                    })
                {
                    Arc::new(value.clone())
                } else {
                    let temporary = new_local(next_local, value.ty.clone(), value.evidence.clone());
                    next_local += 1;
                    hoisted.push(assign_statement(
                        temporary.clone(),
                        Arc::new(value.clone()),
                        value.evidence.clone(),
                    ));
                    temporary
                }
            })
            .collect();
        if !hoisted.is_empty() {
            let hoist_id = hoist.expect("hoisted implies hoist");
            let original = rewritten
                .get(&hoist_id)
                .cloned()
                .unwrap_or_else(|| blocks[&hoist_id].clone());
            let mut statements = original.statements.to_vec();
            let insert_at = statements.len().saturating_sub(1);
            let drained: Vec<SemanticStatement> = hoisted.iter().cloned().collect();
            for (offset, statement) in drained.into_iter().enumerate() {
                statements.insert(insert_at + offset, statement);
            }
            rewritten.insert(
                hoist_id,
                SemanticBlock::with_exception_successors(
                    original.id,
                    Arc::from(statements),
                    original.exception_successors.clone(),
                ),
            );
        }

        for (entry, address) in routes {
            let original = rewritten
                .get(&entry)
                .cloned()
                .unwrap_or_else(|| blocks[&entry].clone());
            let mut moved_arguments: Vec<SemanticExpression> =
                stored.iter().map(|item| (**item).clone()).collect();
            moved_arguments.push((*address).clone());
            moved_arguments.extend(arguments[(destination + 1)..].iter().cloned());
            let moved = SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(moved_arguments),
                    access_width: match &first.kind {
                        SemanticStatementKind::StoreIntrinsic { access_width, .. } => *access_width,
                        _ => 0,
                    },
                    value_count: match &first.kind {
                        SemanticStatementKind::StoreIntrinsic { value_count, .. } => *value_count,
                        _ => 0,
                    },
                    zero_from: match &first.kind {
                        SemanticStatementKind::StoreIntrinsic { zero_from, .. } => *zero_from,
                        _ => 0,
                    },
                },
                evidence: first.evidence.clone(),
            };
            let mut statements = original.statements.to_vec();
            let insert_at = statements.len().saturating_sub(1);
            statements.insert(insert_at, moved);
            rewritten.insert(
                entry,
                SemanticBlock::with_exception_successors(
                    original.id,
                    Arc::from(statements),
                    original.exception_successors.clone(),
                ),
            );
        }

        let mut join_statements = join.statements.to_vec();
        if !join_statements.is_empty() {
            join_statements.remove(0);
        }
        rewritten.insert(
            join.id,
            SemanticBlock::with_exception_successors(
                join.id,
                Arc::from(join_statements),
                join.exception_successors.clone(),
            ),
        );
        folded += 1;
    }

    if folded == 0 {
        None
    } else {
        Some((
            SemanticReachability::keep_reachable(method, &rewritten),
            folded,
        ))
    }
}

/// 这个前驱只经一条直线链到达的那次给 p 的赋值（沿唯一前驱往上走，块里最后一次赋值）：赋的地址
/// （臂里先算的局部按 `InArm` 代回），以及从那次赋值之后到前驱末尾执行的语句（写挪到前驱末尾，地址要在这一段里不变）。
fn unique_reaching_address(
    blocks: &IndexMap<i32, SemanticBlock>,
    predecessors: &IndexMap<i32, Vec<i32>>,
    definitions: &Definitions,
    entry: i32,
    local: i32,
) -> Option<(Arc<SemanticExpression>, Vec<SemanticStatement>)> {
    let mut current = entry;
    let mut visited: HashSet<i32> = HashSet::new();
    let mut after: Vec<SemanticStatement> = Vec::new();
    while visited.insert(current) {
        let block = blocks.get(&current)?;
        for index in (0..block.statements.len()).rev() {
            if let SemanticStatementKind::Assign { target, value } = &block.statements[index].kind
                && local_id(target) == Some(local)
            {
                after.extend(block.statements[(index + 1)..].iter().cloned());
                return Some((in_arm(value, block, index as i32, definitions), after));
            }
        }
        after.extend(block.statements.iter().cloned());
        let above = predecessors.get(&current)?;
        if distinct_ids(above).len() != 1 {
            return None;
        }
        current = above[0];
    }
    None
}

/// 地址里用到的局部 / 形参在这一段里没被赋值，地址也不读内存（读内存的地址交给 IsStableAddress 那套更严的判据）。
fn unchanged_along(
    address: &SemanticExpression,
    after: &[SemanticStatement],
    definitions: &Definitions,
    assigned_parameters: &HashSet<i32>,
) -> bool {
    let nodes = walk_value(address);
    if nodes.iter().any(|node| {
        !matches!(
            node.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. }
        ) && !matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ptr.add" || name.as_ref() == "ptr.subtract" || name.as_ref() == ADDRESS_WRITEBACK)
    }) {
        return is_stable_address(address, definitions, assigned_parameters);
    }

    let locals: HashSet<i32> = nodes
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    let parameters: HashSet<i32> = nodes
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Parameter { index, .. } => Some(*index),
            _ => None,
        })
        .collect();
    !after.iter().any(|statement| match &statement.kind {
        SemanticStatementKind::Assign { target, .. } => match &target.kind {
            SemanticExpressionKind::Local { id, .. } => locals.contains(id),
            SemanticExpressionKind::Parameter { index, .. } => parameters.contains(index),
            _ => false,
        },
        _ => false,
    })
}

/// 从 top 到 bottom 之间的块（不含两端）：从 bottom 的前驱往回走、到 top 为止。
fn region_between(
    predecessors: &IndexMap<i32, Vec<i32>>,
    top: i32,
    bottom: i32,
) -> Option<HashSet<i32>> {
    let mut region: HashSet<i32> = HashSet::new();
    let mut pending: Vec<i32> = predecessors.get(&bottom).cloned().unwrap_or_default();
    while let Some(current) = pending.pop() {
        if current == top || current == bottom || !region.insert(current) {
            continue;
        }
        if region.len() > 256 {
            return None;
        }
        if let Some(above) = predecessors.get(&current) {
            pending.extend(above.iter().copied());
        }
    }
    Some(region)
}

fn assigned_in(blocks: &IndexMap<i32, SemanticBlock>, region: &HashSet<i32>, local: i32) -> bool {
    region.iter().any(|id| {
        blocks.get(id).is_some_and(|block| {
            block.statements.iter().any(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if local_id(target) == Some(local))
            })
        })
    })
}

fn parameter_assigned_in(
    blocks: &IndexMap<i32, SemanticBlock>,
    region: &HashSet<i32>,
    parameter: i32,
) -> bool {
    region.iter().any(|id| {
        blocks.get(id).is_some_and(|block| {
            block.statements.iter().any(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Parameter { index, .. } if *index == parameter))
            })
        })
    })
}

/// 每个局部被读的次数（赋值目标不算）。
fn local_uses(method: &SemanticMethod) -> HashMap<i32, i32> {
    let mut uses: HashMap<i32, i32> = HashMap::new();
    for statement in method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
    {
        let target: Option<Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => Some(target.clone()),
            _ => None,
        };
        for local in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &local.kind
                && !target
                    .as_ref()
                    .is_some_and(|item| Arc::ptr_eq(&local, item))
            {
                *uses.entry(*id).or_insert(0) += 1;
            }
        }
    }
    uses
}

/// 块开头一串纯标量局部赋值再接一次写：
/// 逆向求写语句在这段前缀内的传递数据依赖闭包——闭包内每条都必须是全方法单赋值、单使用的纯临时量（如 LLVM 拆开的
/// `v3' = v3 * 2f; store(v3' - v4, p)`），其余与写无数据依赖的纯标量更新（如循环归纳步进 `t3212 = t3212 + 1`）
/// 既不读写内存也不改变写或其临时量的操作数，按 Bernstein 条件可安全留在写之后执行；把闭包依次代进写、删掉临时量，写成为第一句。
fn inline_temporary_prefix(
    block: &SemanticBlock,
    definitions: &Definitions,
    uses: &HashMap<i32, i32>,
) -> Option<SemanticBlock> {
    let mut store_statement: Option<SemanticStatement> = None;
    let mut store_index: usize = 0;
    for index in 0..block.statements.len() {
        let statement = &block.statements[index];
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && is_pure_value(value) =>
            {
                continue;
            }
            SemanticStatementKind::StoreIntrinsic { name, .. }
                if (name.as_ref() == "store.unknown" || name.as_ref() == "store.compound")
                    && index > 0 =>
            {
                store_index = index;
                store_statement = Some(statement.clone());
                break;
            }
            _ => return None,
        }
    }

    let store = store_statement?;
    let mut needed: HashSet<i32> = SemanticExpressionWalk::all_statement(&store)
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    let mut inlined_indices = vec![false; store_index];
    for index in (0..store_index).rev() {
        let SemanticStatementKind::Assign { target, value } = &block.statements[index].kind else {
            return None;
        };
        let Some(target_id) = local_id(target) else {
            return None;
        };
        if !needed.contains(&target_id) {
            continue;
        }
        if !definitions.contains_key(&target_id) || uses.get(&target_id).copied().unwrap_or(0) != 1
        {
            return None;
        }
        inlined_indices[index] = true;
        needed.remove(&target_id);
        for node in all_of(value) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                needed.insert(*id);
            }
        }
    }

    fn substitute(
        value: &Arc<SemanticExpression>,
        substitutions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        SemanticExpressionMap::map(value.clone(), &|node: Arc<SemanticExpression>| {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && let Some(inlined) = substitutions.get(id)
            {
                inlined.clone()
            } else {
                node
            }
        })
    }

    let mut substitutions: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    let mut kept: Vec<SemanticStatement> = Vec::new();
    for index in 0..store_index {
        let SemanticStatementKind::Assign { target, value } = &block.statements[index].kind else {
            return None;
        };
        let Some(target_id) = local_id(target) else {
            return None;
        };
        if inlined_indices[index] {
            let replaced_value = substitute(value, &substitutions);
            substitutions.insert(target_id, replaced_value);
        } else {
            // 留在后面的纯语句不能读取任何已被删掉的内联临时量。
            if all_of(value).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if substitutions.contains_key(id))
            }) {
                return None;
            }
            kept.push(block.statements[index].clone());
        }
    }

    let replaced =
        SemanticExpressionMap::map_statement(&store, &|node: Arc<SemanticExpression>| {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && let Some(inlined) = substitutions.get(id)
            {
                inlined.clone()
            } else {
                node
            }
        });
    let mut statements: Vec<SemanticStatement> = vec![replaced];
    statements.extend(kept);
    statements.extend(block.statements[(store_index + 1)..].iter().cloned());
    Some(SemanticBlock::with_exception_successors(
        block.id,
        Arc::from(statements),
        block.exception_successors.clone(),
    ))
}

/// 只由局部、形参、常量和算术 / 比较 / 转换组成，不读写内存、不调用：在哪一点算结果都一样（操作数不变的前提下）。
fn is_pure_value(value: &SemanticExpression) -> bool {
    walk_value(value).iter().all(|node| {
        matches!(
            node.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. }
        )
    })
}

/// 读之前有写的那个前驱是几条臂共用的尾巴（clang 把 `SaveData(x); return x.f + 1;` 的调用并到一处，地址在各臂里算好：cd SubLevelSO.GetCurrentLevel）：
/// 读只能放在写之后，而那里地址还是 φ。把这段尾巴抄回各臂，各臂才有自己的末尾可以读；否则这次读随后会被当成字段值，时机提前到调用之前。
#[allow(clippy::too_many_arguments)]
fn split_shared_write_tail(
    method: &SemanticMethod,
    blocks: &IndexMap<i32, SemanticBlock>,
    predecessors: &IndexMap<i32, Vec<i32>>,
    definitions: &Definitions,
    static_fields: Option<i64>,
    assigned_parameters: &HashSet<i32>,
    layout: Option<&dyn IInstanceFieldLookup>,
) -> Option<SemanticMethod> {
    const MAX_SHARED_TAIL: usize = 6;
    let context = method.method.declaring_type.clone();
    for block in method.blocks.iter().cloned().collect::<Vec<_>>() {
        for index in 0..block.statements.len() {
            let statement = block.statements[index].clone();
            let loads: Vec<Arc<SemanticExpression>> =
                SemanticExpressionWalk::all_statement(&statement)
                    .into_iter()
                    .filter(|node| is_scalar_load(node))
                    .collect();
            for load in loads {
                let Some(arguments) = intrinsic_arguments(&load) else {
                    continue;
                };
                if arguments.is_empty() {
                    continue;
                }
                let Some(pointer_id) = local_id(&arguments[0]) else {
                    continue;
                };
                if call_completes_before(&statement, &load)
                    || definitions.contains_key(&pointer_id)
                    || !quiet_before(&block, index, pointer_id)
                    || !predecessors.contains_key(&block.id)
                {
                    continue;
                }
                let (arms_now, _) = arm_definitions(
                    block.id,
                    predecessors,
                    blocks,
                    pointer_id,
                    displacement(&load),
                    definitions,
                    static_fields,
                    assigned_parameters,
                    None,
                    layout,
                    &context,
                );
                if arms_now.is_some() {
                    continue;
                }
                let Some(incoming) = predecessors.get(&block.id) else {
                    continue;
                };
                for entry in distinct_ids(incoming) {
                    // 调用结束基本块：尾巴和汇合块之间常隔着只有一句跳转的块。
                    let mut tail_id = entry;
                    let mut seen_tail: HashSet<i32> = HashSet::new();
                    seen_tail.insert(tail_id);
                    while let Some(tail_cursor) = blocks.get(&tail_id)
                        && tail_cursor.statements.len() == 1
                        && matches!(
                            tail_cursor.statements[0].kind,
                            SemanticStatementKind::Branch { .. }
                        )
                        && let Some(above) = predecessors.get(&tail_id)
                        && distinct_ids(above).len() == 1
                        && seen_tail.insert(above[0])
                    {
                        tail_id = above[0];
                    }

                    let Some(tail) = blocks.get(&tail_id) else {
                        continue;
                    };
                    let Some(entry_block) = blocks.get(&entry) else {
                        continue;
                    };
                    let entry_branches_to_block = matches!(
                        entry_block.statements.last().map(|item| &item.kind),
                        Some(SemanticStatementKind::Branch { target_block }) if *target_block == block.id
                    );
                    let tail_ends_branch = matches!(
                        tail.statements.last().map(|item| &item.kind),
                        Some(SemanticStatementKind::Branch { .. })
                    );
                    let tail_assigns_pointer = tail.statements.iter().any(|item| {
                        matches!(&item.kind, SemanticStatementKind::Assign { target, .. } if local_id(target) == Some(pointer_id))
                    });
                    let Some(tail_arms) = predecessors.get(&tail_id) else {
                        continue;
                    };
                    let tail_arms_distinct = distinct_ids(tail_arms);
                    let arms_branch_to_tail = tail_arms_distinct.iter().all(|arm| {
                        blocks.get(arm).is_some_and(|arm_block| {
                            matches!(
                                arm_block.statements.last().map(|item| &item.kind),
                                Some(SemanticStatementKind::Branch { target_block }) if *target_block == tail_id
                            )
                        })
                    });
                    if !tail_ends_branch
                        || !entry_branches_to_block
                        || tail.statements.len() > MAX_SHARED_TAIL + 1
                        || !tail.exception_successors.is_empty()
                        || !tail.statements.iter().any(writes_memory)
                        || tail_assigns_pointer
                        || tail_arms_distinct.len() < 2
                        || !arms_branch_to_tail
                    {
                        continue;
                    }

                    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
                    for arm in &tail_arms_distinct {
                        let original = &blocks[arm];
                        let mut statements: Vec<SemanticStatement> = Vec::new();
                        if !original.statements.is_empty() {
                            statements.extend(
                                original.statements[..original.statements.len() - 1]
                                    .iter()
                                    .cloned(),
                            );
                        }
                        if !tail.statements.is_empty() {
                            statements.extend(
                                tail.statements[..tail.statements.len() - 1].iter().cloned(),
                            );
                            let evidence = tail
                                .statements
                                .last()
                                .expect("tail non-empty")
                                .evidence
                                .clone();
                            statements.push(SemanticStatement::new(
                                SemanticStatementKind::Branch {
                                    target_block: block.id,
                                },
                                evidence,
                            ));
                        }
                        rewritten.insert(
                            *arm,
                            SemanticBlock::with_exception_successors(
                                *arm,
                                Arc::from(statements),
                                original.exception_successors.clone(),
                            ),
                        );
                    }

                    let split = SemanticReachability::keep_reachable(method, &rewritten);
                    let split_predecessors = SemanticFlow::predecessors(&split, true, None);
                    let split_blocks: IndexMap<i32, SemanticBlock> = split
                        .blocks
                        .iter()
                        .map(|item| (item.id, item.clone()))
                        .collect();
                    let split_definitions = SemanticDefinitions::collect(&split);
                    let (verified, _) = arm_definitions(
                        block.id,
                        &split_predecessors,
                        &split_blocks,
                        pointer_id,
                        displacement(&load),
                        &split_definitions,
                        static_fields,
                        assigned_parameters,
                        None,
                        layout,
                        &context,
                    );
                    if verified.is_some() {
                        return Some(split);
                    }
                }
            }

            if writes_memory(&statement) {
                break;
            }
        }
    }

    None
}

/// clang 把 `c ? Cls.a : Cls.b`（同一块存储上只差位移的两个字段）写成「两臂各给位移赋一个常数、汇合后
/// `ldr x, [statics, x_off]`」（VoodooTuneSandboxDebugScreen.Start：`num = draft ? 16 : 8`）：位移是 φ 不是 csel，
/// 按选择拆读的那几趟看不见，读剩成 `load.unknown(statics, num)`。位移的两次赋值都是常数、分别被同一个条件分支的
/// 两臂支配，读被分支块支配、不被任一臂支配，条件只读写一次的局部 / 形参 / 常量（到读处还是同一个值）时，
/// 位移就是 `c ? k1 : k2`：读写成 `c ? load(base, k1) : load(base, k2)`，各自再按字段解。
fn split_constant_offset_loads(method: &SemanticMethod) -> AddressPhiLoadFoldingResult {
    let mut sites: IndexMap<i32, Vec<(i32, Arc<SemanticExpression>)>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(target.kind, SemanticExpressionKind::Local { .. })
                && let Some(target_id) = local_id(target)
            {
                sites
                    .entry(target_id)
                    .or_default()
                    .push((block.id, value.clone()));
            }
        }
    }

    let mut candidates: IndexMap<i32, Vec<(i32, Arc<SemanticExpression>)>> = IndexMap::new();
    for (key, values) in &sites {
        if values.len() == 2
            && matches!(values[0].1.kind, SemanticExpressionKind::Constant { .. })
            && matches!(values[1].1.kind, SemanticExpressionKind::Constant { .. })
            && let (Some(low), Some(high)) = (
                SemanticConstants::try_int64(&values[0].1),
                SemanticConstants::try_int64(&values[1].1),
            )
            && low != high
        {
            candidates.insert(*key, values.clone());
        }
    }
    if candidates.is_empty() {
        return AddressPhiLoadFoldingResult {
            method: method.clone(),
            folded: 0,
        };
    }

    let definitions = SemanticDefinitions::collect(method);
    let mut dominators: Option<SemanticDominators> = None;
    let mut plans: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = Vec::new();
    for block in &method.blocks {
        let loads: Vec<Arc<SemanticExpression>> = block
            .statements
            .iter()
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter(|node| {
                matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, access_width , ..}
                    if name.as_ref() == "load.unknown"
                        && *access_width > 0
                        && *access_width <= 8
                        && arguments.len() == 2
                        && matches!(arguments[1].kind, SemanticExpressionKind::Local { .. }))
            })
            .collect();
        for load in loads {
            let Some(arguments) = intrinsic_arguments(&load) else {
                continue;
            };
            if arguments.len() != 2 {
                continue;
            }
            let Some(offset_id) = local_id(&arguments[1]) else {
                continue;
            };
            if plan_contains(&plans, &load) {
                continue;
            }
            let Some(assigned) = candidates.get(&offset_id) else {
                continue;
            };
            let assigned = assigned.clone();
            let dominators_ref =
                dominators.get_or_insert_with(|| SemanticDominators::compute(method));
            for head in &method.blocks {
                let Some(SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                }) = head.statements.last().map(|statement| &statement.kind)
                else {
                    continue;
                };
                if true_block == false_block
                    || !dominators_ref.dominates(head.id, block.id)
                    || dominators_ref.dominates(*true_block, block.id)
                    || dominators_ref.dominates(*false_block, block.id)
                    || !is_stable_condition(condition, &definitions)
                {
                    continue;
                }

                let (when_true, when_false): (
                    Option<Arc<SemanticExpression>>,
                    Option<Arc<SemanticExpression>>,
                ) = if dominators_ref.dominates(*true_block, assigned[0].0)
                    && dominators_ref.dominates(*false_block, assigned[1].0)
                {
                    (Some(assigned[0].1.clone()), Some(assigned[1].1.clone()))
                } else if dominators_ref.dominates(*true_block, assigned[1].0)
                    && dominators_ref.dominates(*false_block, assigned[0].0)
                {
                    (Some(assigned[1].1.clone()), Some(assigned[0].1.clone()))
                } else {
                    (None, None)
                };
                let (Some(when_true), Some(when_false)) = (when_true, when_false) else {
                    continue;
                };

                // 指针宽的读（i64 / 未定型）多半是引用：两臂各自解成字段后才知道是什么类型，选择本身先不定型，
                // 不然发射时两臂都被转成 long（`c ? (long)ToPointer(StringComparer.OrdinalIgnoreCase) : …`）。
                let select_type = if matches!(&load.ty, TypeConstraint::Integer { width: 64, .. })
                    || matches!(load.ty, TypeConstraint::Unknown { .. })
                {
                    TypeConstraint::Unknown {
                        evidence: load.evidence.clone(),
                    }
                } else {
                    load.ty.clone()
                };
                let select = SemanticExpression::new(
                    SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("ssa.select"),
                        arguments: Arc::from(vec![
                            (**condition).clone(),
                            clone_with_argument(&load, 1, (*when_true).clone()),
                            clone_with_argument(&load, 1, (*when_false).clone()),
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
                    select_type,
                    load.evidence.clone(),
                );
                plans.push((load.clone(), Arc::new(select)));
                break;
            }
        }
    }

    if plans.is_empty() {
        AddressPhiLoadFoldingResult {
            method: method.clone(),
            folded: 0,
        }
    } else {
        let folded = plans.len() as i32;
        AddressPhiLoadFoldingResult {
            method: SemanticReachability::replace_by_reference(method, &plans),
            folded,
        }
    }
}

/// 条件到读处还是同一个值：只由写一次的局部、形参、常量和纯运算组成，不读内存、不调用。
fn is_stable_condition(condition: &SemanticExpression, definitions: &Definitions) -> bool {
    walk_value(condition).iter().all(|item| match &item.kind {
        SemanticExpressionKind::Local { id, .. } => definitions.contains_key(id),
        SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Binary { .. }
        | SemanticExpressionKind::Unary { .. } => true,
        _ => false,
    })
}

fn is_scalar_load(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &expression.kind
    else {
        return false;
    };
    *access_width > 0
        && *access_width <= 8
        && (arguments.len() == 1 || arguments.len() == 2)
        && name.as_ref() == "load.unknown"
        && (arguments.len() == 1
            || matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }))
}

fn displacement(load: &SemanticExpression) -> i64 {
    match intrinsic_arguments(load) {
        Some(arguments) if arguments.len() == 2 => {
            SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
        }
        _ => 0,
    }
}

/// 从读所在的块的每个前驱往回走：途经的块不给 p 赋值就继续往上；碰到给 p 赋值的块，最后那次赋值就是一条臂——
/// 赋的必须是臂上就能读的地址（`IsArmAddress`；不引用 p，不是栈地址）。赋值之后到汇合前不写内存时，
/// 读放在赋值处（插在第 Index 句之后）。
/// 中间有写时（clang 把字段地址留在 callee-saved 寄存器里跨调用复用：`ldr x0, [x23, #0x10]!; bl IsNullOrEmpty; …; ldr x2, [x23]`，
/// 即 `IsNullOrEmpty(f) ? "" : f`），读只能放在这个前驱的末尾：要求它只经这一条臂到达、无条件跳到汇合块，
/// 地址到那里还是同一个值（`IsStableAddress`）。
/// 走回读所在的块（循环）、走到入口还没碰到赋值、任何一处对不上，整体不做。至少一条臂是对象上的地址：
/// 全是字面量槽的 φ 由 UnknownLoadFolding 整体收。
#[allow(clippy::too_many_arguments)]
fn arm_definitions(
    join: i32,
    predecessors: &IndexMap<i32, Vec<i32>>,
    blocks: &IndexMap<i32, SemanticBlock>,
    pointer: i32,
    displacement_value: i64,
    definitions: &Definitions,
    static_fields: Option<i64>,
    assigned_parameters: &HashSet<i32>,
    load_type: Option<&TypeConstraint>,
    layout: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> (Option<Vec<ArmDef>>, Option<String>) {
    let Some(incoming) = predecessors.get(&join) else {
        return (None, None);
    };
    if incoming.is_empty() {
        return (None, None);
    }

    let mut arms: Vec<ArmDef> = Vec::new();
    let mut placed: HashSet<(i32, i32)> = HashSet::new();
    let mut object_address = false;
    for entry in distinct_ids(incoming) {
        let (reaching, why) = reaching(
            entry,
            join,
            predecessors,
            blocks,
            pointer,
            displacement_value,
            definitions,
            static_fields,
            layout,
            context,
            load_type,
            &mut object_address,
        );
        let Some((mut reached, written)) = reaching else {
            return (None, why);
        };
        if written {
            let single_stable_branch = reached.len() == 1
                && is_stable_address(&reached[0].2, definitions, assigned_parameters)
                && blocks.get(&entry).is_some_and(|block| {
                    matches!(
                        block.statements.last().map(|statement| &statement.kind),
                        Some(SemanticStatementKind::Branch { target_block }) if *target_block == join
                    )
                });
            if !single_stable_branch {
                let why = trace_missed().then(|| {
                    format!(
                        "B{entry}: 赋值之后写过内存，又不是单臂直跳的稳定地址（臂 {}）",
                        reached.len()
                    )
                });
                return (None, why);
            }

            let address = reached[0].2.clone();
            let entry_len = blocks
                .get(&entry)
                .map(|block| block.statements.len() as i32)
                .unwrap_or(0);
            reached = vec![(entry, entry_len - 2, address)];
        }

        for arm in reached {
            if placed.insert((arm.0, arm.1)) {
                arms.push(arm);
            }
        }
    }

    if object_address {
        (Some(arms), None)
    } else {
        (None, None)
    }
}

/// 一个前驱的到达定义：各条臂，以及赋值之后到这个前驱末尾之间有没有可能与之别名的写内存语句。
/// 支持嵌套/链式地址 φ（如 `a?.b?.c?.field ?? ""` 形成的 `p = q` 而 `q` 自身也是地址 φ）：
/// 沿 `p <- q` 继续向 `q` 的各叶臂回溯并记录途经的全部内存写，按路径环集合防循环游标误折。
#[allow(clippy::too_many_arguments)]
fn reaching(
    start: i32,
    join: i32,
    predecessors: &IndexMap<i32, Vec<i32>>,
    blocks: &IndexMap<i32, SemanticBlock>,
    pointer: i32,
    displacement_value: i64,
    definitions: &Definitions,
    static_fields: Option<i64>,
    layout: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
    load_type: Option<&TypeConstraint>,
    object_address: &mut bool,
) -> (Option<(Vec<ArmDef>, bool)>, Option<String>) {
    let mut found: Vec<ArmDef> = Vec::new();
    let mut opaque_write = false;
    let mut managed_writes: Vec<Arc<SemanticExpression>> = Vec::new();
    let mut visited: HashSet<(i32, i32)> = HashSet::new();
    let mut work: Vec<(i32, i32, i32, HashSet<i32>)> = Vec::new();
    let mut initial_path: HashSet<i32> = HashSet::new();
    initial_path.insert(pointer);
    work.push((start, pointer, i32::MAX, initial_path));

    fn record_writes(
        statements: &[SemanticStatement],
        opaque_write: &mut bool,
        managed_writes: &mut Vec<Arc<SemanticExpression>>,
    ) {
        if *opaque_write {
            return;
        }
        for statement in statements {
            if !writes_memory(statement) {
                continue;
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(
                    target.kind,
                    SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                )
                && !all_of(value)
                    .iter()
                    .any(|node| may_write_in_expression(node))
                && !all_of(target)
                    .iter()
                    .any(|node| may_write_in_expression(node))
            {
                managed_writes.push(target.clone());
            } else if is_non_mutating_runtime_statement(statement) {
                // 仅分配新对象/数组、装箱或类型检查（box / isinst / castclass / array_new / object_new / metadata_init）：
                // 不改写任何已有托管对象的字段或只读字面量。
                continue;
            } else {
                *opaque_write = true;
                break;
            }
        }
    }

    while let Some((id, tracked_local, search_up_to, path_locals)) = work.pop() {
        if id == join || !blocks.contains_key(&id) {
            let why =
                trace_missed().then(|| format!("B{start}: 往回走到了汇合块自己或不存在的 B{id}"));
            return (None, why);
        }
        let arm = &blocks[&id];

        let scan_end = search_up_to.min(arm.statements.len() as i32 - 1);
        if scan_end == arm.statements.len() as i32 - 1 && !visited.insert((id, tracked_local)) {
            continue;
        }

        let mut at: i32 = -1;
        for index in (0..=scan_end).rev() {
            if index < 0 {
                break;
            }
            if let SemanticStatementKind::Assign { target, .. } =
                &arm.statements[index as usize].kind
                && local_id(target) == Some(tracked_local)
            {
                at = index;
                break;
            }
        }

        if at < 0 {
            let Some(above) = predecessors.get(&id).filter(|above| !above.is_empty()) else {
                let why = trace_missed().then(|| {
                    format!("B{start}: 往回走到没有语句前驱的 B{id}（落地点 / 入口）还没碰到赋值")
                });
                return (None, why);
            };
            let take = (scan_end + 1).max(0) as usize;
            record_writes(
                &arm.statements[..take.min(arm.statements.len())],
                &mut opaque_write,
                &mut managed_writes,
            );
            for predecessor in above.clone() {
                work.push((predecessor, tracked_local, i32::MAX, path_locals.clone()));
            }
            continue;
        }

        let at_usize = at as usize;
        let arm_value: Arc<SemanticExpression> = match &arm.statements[at_usize].kind {
            SemanticStatementKind::Assign { value, .. } => value.clone(),
            _ => {
                let why = trace_missed().then(|| {
                    format!(
                        "B{id}: 认不出的地址 {}",
                        SemanticDump::statement(&arm.statements[at_usize])
                    )
                });
                return (None, why);
            }
        };

        let address = in_arm(&arm_value, arm, at, definitions);
        if mentions_through_definitions(&address, pointer, definitions)
            || (tracked_local != pointer
                && mentions_through_definitions(&address, tracked_local, definitions))
        {
            let why = trace_missed().then(|| {
                format!(
                    "B{id}: 地址形成循环引用 {}",
                    SemanticDump::statement(&arm.statements[at_usize])
                )
            });
            return (None, why);
        }

        if is_arm_address(
            &address,
            displacement_value,
            definitions,
            static_fields,
            layout,
            context,
            object_address,
            0,
        ) {
            if at + 1 <= scan_end {
                let range_start = (at + 1) as usize;
                let range_end = (scan_end as usize + 1).min(arm.statements.len());
                record_writes(
                    &arm.statements[range_start..range_end],
                    &mut opaque_write,
                    &mut managed_writes,
                );
            }

            found.push((id, at, address));
            continue;
        }

        // 链式地址 φ：`trackedLocal = nextLocal`（`nextLocal` 自身也是多赋值局部且不在当前路径环中）→
        // 继续回溯 `nextLocal` 的各叶臂（同块前序或前驱块），并把 `at+1..scanEnd` 间的写纳入别名检查。
        let mut unwrapped_next: Arc<SemanticExpression> = address.clone();
        loop {
            match &unwrapped_next.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if operator.as_ref() == "copy" || operator.as_ref() == "cast" =>
                {
                    unwrapped_next = operand.clone();
                }
                _ => break,
            }
        }

        if let Some(next_local) = local_id(&unwrapped_next)
            && !definitions.contains_key(&next_local)
            && !path_locals.contains(&next_local)
            && path_locals.len() < 8
        {
            if at + 1 <= scan_end {
                let range_start = (at + 1) as usize;
                let range_end = (scan_end as usize + 1).min(arm.statements.len());
                record_writes(
                    &arm.statements[range_start..range_end],
                    &mut opaque_write,
                    &mut managed_writes,
                );
            }

            let mut next_path = path_locals.clone();
            next_path.insert(next_local);
            if at > 0 {
                work.push((id, next_local, at - 1, next_path));
            } else {
                let Some(above) = predecessors.get(&id).filter(|above| !above.is_empty()) else {
                    let why = trace_missed().then(|| {
                        format!(
                            "B{id}: 链式地址 φ 无前驱 {}",
                            SemanticDump::statement(&arm.statements[at_usize])
                        )
                    });
                    return (None, why);
                };
                for predecessor in above.clone() {
                    work.push((predecessor, next_local, i32::MAX, next_path.clone()));
                }
            }

            continue;
        }

        let why = trace_missed().then(|| {
            format!(
                "B{id}: 认不出的地址 {}",
                SemanticDump::statement(&arm.statements[at_usize])
            )
        });
        return (None, why);
    }

    let written = opaque_write
        || (!managed_writes.is_empty()
            && load_type.is_some_and(|ty| {
                may_alias_preceding_writes(
                    &managed_writes,
                    &found,
                    displacement_value,
                    ty,
                    definitions,
                    static_fields,
                    layout,
                    context,
                )
            }));
    (Some((found, written)), None)
}

/// 这一臂的地址经单赋值的定义链读到 p 自己：循环游标的递推（回边上 `p = p'`、`p' = writeback(p, 12)`），不是 `c ? a.f : b.g`。
/// 把读拆到回边上就成了「这一圈末尾先读好下一格」，循环收不成按下标的样子（g3 MeshUtility.ToOBJString 的 `z = v[i].z`）。
fn mentions_through_definitions(
    address: &SemanticExpression,
    pointer: i32,
    definitions: &Definitions,
) -> bool {
    let mut seen: HashSet<i32> = HashSet::new();
    let mut pending: Vec<Arc<SemanticExpression>> = vec![Arc::new(address.clone())];
    while let Some(current) = pending.pop() {
        for local in SemanticExpressionWalk::all(Some(&current)) {
            let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                continue;
            };
            if *id == pointer {
                return true;
            }
            if seen.insert(*id)
                && let Some(defined) = definitions.get(id)
            {
                pending.push(defined.clone());
            }
        }
    }
    false
}

/// 几路地址一起成 φ（`x8 = base; x9 = x8 + 4; x10 = x8 + 8`，另一臂各算各的）：这一臂的算式里用到的另一颗 φ，就是这一臂前面给它赋的值。
fn in_arm(
    address: &Arc<SemanticExpression>,
    arm: &SemanticBlock,
    at: i32,
    definitions: &Definitions,
) -> Arc<SemanticExpression> {
    let mut earlier: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    for statement in arm.statements.iter().take(at.max(0) as usize) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let Some(target_id) = local_id(target)
            && !definitions.contains_key(&target_id)
        {
            earlier.insert(target_id, value.clone());
        }
    }
    if earlier.is_empty()
        || !all_of(address).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if earlier.contains_key(id))
        })
    {
        return address.clone();
    }
    SemanticExpressionMap::map(address.clone(), &|node: Arc<SemanticExpression>| {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind
            && let Some(value) = earlier.get(id)
        {
            value.clone()
        } else {
            node
        }
    })
}

/// 地址到臂之后的某一点还是同一个值：只由没被再赋值的形参、常量、写一次的局部和地址运算组成，自己不读内存
/// （写一次的局部在赋值处就定了值，不管它是怎么算出来的）。
fn is_stable_address(
    address: &SemanticExpression,
    definitions: &Definitions,
    assigned_parameters: &HashSet<i32>,
) -> bool {
    walk_value(address).iter().all(|item| match &item.kind {
        SemanticExpressionKind::Local { id, .. } => definitions.contains_key(id),
        SemanticExpressionKind::Parameter { index, .. } => !assigned_parameters.contains(index),
        // 值类型局部（如 await 返回的 ValueTuple）本身在栈帧上，其字段读只依赖该局部自身，不受臂内堆写/调用影响。
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => true,
        SemanticExpressionKind::Constant { .. } => true,
        SemanticExpressionKind::Binary { operator, .. } => matches!(
            operator.as_ref(),
            "+" | "-" | "==" | "!=" | "eq" | "ne" | "<" | "<=" | ">" | ">=" | "&" | "|" | "^"
        ),
        SemanticExpressionKind::Unary { operator, .. } => matches!(
            operator.as_ref(),
            "!" | "cast" | "truncate" | "zero_extend" | "sign_extend"
        ),
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
            matches!(
                name.as_ref(),
                "ptr.add" | ADDRESS_WRITEBACK | STORE_WRITEBACK | "ssa.select" | "cselect"
            ) || name.starts_with("arm64.condition.")
        }
        _ => false,
    })
}

/// 臂上算出、在臂上就能读的地址：对象字段（`IsFieldAddress`）；数组元素
/// （`il2cpp_array_addr`：`arr + 32 + i * size`，`c ? a.f : arr[i]`）；或字串字面量的 usage 槽地址——
/// 降层把经 GOT 取到的槽地址直接写成字串常量，位移 0 的读就是那个字面量（`c ? "-1" : a.f`；
/// UnknownLoadFolding 按同一约定收）。在这几种之间按条件选（`select`）也算。
/// `objectAddress` 记是否见到对象上的地址（字段或元素）。
#[allow(clippy::too_many_arguments)]
fn is_arm_address(
    address: &SemanticExpression,
    displacement_value: i64,
    definitions: &Definitions,
    static_fields: Option<i64>,
    layout: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
    object_address: &mut bool,
    depth: i32,
) -> bool {
    if depth > 4 {
        return false;
    }

    match &address.kind {
        SemanticExpressionKind::Constant { value: ConstValue::Str(_), .. }
            if is_string_reference_type(&address.ty) =>
        {
            return displacement_value == 0;
        }
        SemanticExpressionKind::Local { id, .. }
            if definitions
                .get(id)
                .is_some_and(|defined| {
                    matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ssa.select")
                        || matches!(defined.kind, SemanticExpressionKind::Constant { .. })
                }) =>
        {
            let defined = definitions.get(id).expect("checked above");
            return is_arm_address(
                defined,
                displacement_value,
                definitions,
                static_fields,
                layout,
                context,
                object_address,
                depth + 1,
            );
        }
        SemanticExpressionKind::RuntimeIntrinsic { name, arguments , ..}
            if name.as_ref() == "ssa.select" && arguments.len() == 3 =>
        {
            return is_arm_address(
                &arguments[1],
                displacement_value,
                definitions,
                static_fields,
                layout,
                context,
                object_address,
                depth + 1,
            ) && is_arm_address(
                &arguments[2],
                displacement_value,
                definitions,
                static_fields,
                layout,
                context,
                object_address,
                depth + 1,
            );
        }
        _ => {}
    }

    if is_field_address(address, definitions, static_fields, 0)
        || ArrayAddressing::try_slot(
            address,
            displacement_value,
            definitions,
            layout,
            Some(context),
            None,
        )
        .is_some()
        || is_array_element_address(address, definitions, 0)
    {
        *object_address = true;
        return true;
    }

    // 拆箱交回的数据指针（`UnBox(obj[, klass])`）：盒子里那颗值的地址，读它就是读拆出来的值。iTween.RotateUpdate 的
    // `isLocal = args.Contains("islocal") ? (bool)args["islocal"] : Defaults.isLocal`：一臂是它、一臂是静态字段地址，汇合后 `ldrb` 一次。
    // 数据指针加常量是拆出来那颗值的一个字段（iTween.ColorFrom：`(Color)args["color"]` 那一臂是 `UnBox + 12` 即 `.a`，
    // `(float)args["a"]` 那一臂是数据指针本身，汇合后 `ldr s` 一次）。
    if let Some(inside) = unboxed_data_offset(address, definitions, 0)
        && inside + displacement_value >= 0
    {
        *object_address = true;
        return true;
    }

    // ref / out 托管引用形参（位移 0）：多条分支各选不同 out 形参汇合写回（如 `typeName = ...` vs `assemblyName = ...` 尾合并成一条 store.unknown(val, phi)）。
    if displacement_value == 0
        && matches!(address.kind, SemanticExpressionKind::Parameter { .. })
        && (matches!(address.ty, TypeConstraint::ManagedByRef { .. })
            || ByRefParameterAccessFolding::is_by_ref(address))
    {
        *object_address = true;
        return true;
    }

    // 混合「对象/字段地址 + 栈槽地址」的汇合（如完全共享泛型 ToString/Equals 里一臂取 &this.field、另一臂取栈临时槽 &temp）：
    // 不把 objectAddress 置 true，保证纯栈地址 φ 仍留给栈帧到达定义处理；只要另一臂是对象地址，就拆回各臂各自折叠。
    if FramePointerAddressFolding::try_offset_from_lost_frame(address, Some(definitions)).is_some()
    {
        return true;
    }

    // rodata 表里的一格（`switch` 收成的常量表：常数基址 + 下标 << k）：读搬到臂上才看得见那条越界检查。
    displacement_value == 0
        && matches!(&address.kind, SemanticExpressionKind::Binary { operator, left, right } if operator.as_ref() == "+")
        && match &address.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                (matches!(left.kind, SemanticExpressionKind::Constant { .. })
                    && matches!(&right.kind, SemanticExpressionKind::Binary { operator, right: shift_right, .. } if operator.as_ref() == "<<" && matches!(shift_right.kind, SemanticExpressionKind::Constant { .. })))
                    || (matches!(&left.kind, SemanticExpressionKind::Binary { operator, right: shift_right, .. } if operator.as_ref() == "<<" && matches!(shift_right.kind, SemanticExpressionKind::Constant { .. }))
                        && matches!(right.kind, SemanticExpressionKind::Constant { .. }))
            }
            _ => false,
        }
}

/// 臂上的地址是 `select(c, &a.f, &b.g)`（csel 先选好两个字段地址）时，读也按同一个条件选：
/// `c ? a.f : b.g`，只求值被选中的那一侧。
fn load_at(
    load: &SemanticExpression,
    address: &Arc<SemanticExpression>,
    definitions: &Definitions,
    depth: i32,
) -> Arc<SemanticExpression> {
    let resolved: Arc<SemanticExpression> = if let SemanticExpressionKind::Local { id, .. } =
        &address.kind
        && let Some(defined) = definitions.get(id)
    {
        defined.clone()
    } else {
        address.clone()
    };
    if depth <= 4
        && let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &resolved.kind
        && name.as_ref() == "ssa.select"
        && arguments.len() == 3
    {
        let condition = arguments[0].clone();
        let when_true = load_at(
            load,
            &Arc::new(arguments[1].clone()),
            definitions,
            depth + 1,
        );
        let when_false = load_at(
            load,
            &Arc::new(arguments[2].clone()),
            definitions,
            depth + 1,
        );
        let mut selected = (*resolved).clone();
        selected.ty = load.ty.clone();
        return Arc::new(clone_with_arguments(
            &selected,
            vec![condition, (*when_true).clone(), (*when_false).clone()],
        ));
    }
    Arc::new(clone_with_argument(load, 0, (**address).clone()))
}

/// 地址是拆箱交回的数据指针（或单赋值局部里的它）加常量时那个常量：读它就是读拆出来那颗值在这个位移上的一段。
fn unboxed_data_offset(
    address: &SemanticExpression,
    definitions: &Definitions,
    depth: i32,
) -> Option<i64> {
    if depth > 4 {
        return None;
    }

    let resolved_owned: Arc<SemanticExpression> =
        if let SemanticExpressionKind::Local { id, .. } = &address.kind
            && let Some(defined) = definitions.get(id)
        {
            defined.clone()
        } else {
            Arc::new(address.clone())
        };
    let resolved: &SemanticExpression = &resolved_owned;
    match &resolved.kind {
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
            if is_unbox_intrinsic(resolved) && !arguments.is_empty() =>
        {
            Some(0)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            if let Some(leading) = SemanticConstants::try_int64(left) {
                unboxed_data_offset(right, definitions, depth + 1).map(|value| value + leading)
            } else if let Some(trailing) = SemanticConstants::try_int64(right) {
                unboxed_data_offset(left, definitions, depth + 1).map(|value| value + trailing)
            } else {
                None
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
            SemanticConstants::try_int64(&arguments[1]).and_then(|added| {
                unboxed_data_offset(&arguments[0], definitions, depth + 1)
                    .map(|value| value + added)
            })
        }
        _ => None,
    }
}

/// 托管数组元素地址：`ptr.add(offset, arr)` 或 `arr + offset`（其中一侧是托管数组，另一侧不是栈帧基址）。
/// 当下标仍是循环字节游标（如 `x21 = 32, 40, …`）时，`ArrayAddressing::TrySlot` 尚未能算出下标表达式，
/// 但这依然是一条有效的托管堆数组元素地址，搬回臂上后再由数组/循环折叠落成 `arr[i]`。
fn is_array_element_address(
    address: &SemanticExpression,
    definitions: &Definitions,
    depth: i32,
) -> bool {
    if depth > 4 {
        return false;
    }

    match &address.kind {
        SemanticExpressionKind::Local { id, .. } => definitions
            .get(id)
            .is_some_and(|defined| is_array_element_address(defined, definitions, depth + 1)),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            is_array_with_offset(left, right, definitions)
                || is_array_with_offset(right, left, definitions)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if (name.as_ref() == "ptr.add"
            || name.as_ref() == ADDRESS_WRITEBACK
            || name.as_ref() == STORE_WRITEBACK)
            && arguments.len() == 2 =>
        {
            is_array_with_offset(&arguments[0], &arguments[1], definitions)
                || is_array_with_offset(&arguments[1], &arguments[0], definitions)
        }
        _ => false,
    }
}

fn is_array_with_offset(
    array_candidate: &SemanticExpression,
    offset_candidate: &SemanticExpression,
    definitions: &Definitions,
) -> bool {
    let resolved_owned: Arc<SemanticExpression> =
        if let SemanticExpressionKind::Local { id, .. } = &array_candidate.kind
            && let Some(defined) = definitions.get(id)
        {
            defined.clone()
        } else {
            Arc::new(array_candidate.clone())
        };
    ManagedArrayType::try_element(&resolved_owned.ty).is_some()
        && !preferred_name_is(offset_candidate, &["sp", "x29"])
        && !matches!(
            offset_candidate.ty,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::ManagedValue { .. }
        )
}

/// 对象上的「基址 + 常量」（含 `arm64.address_writeback`、`ptr.add`，或单赋值局部里的这种式子），
/// 或在两个这种地址之间按条件选（`select`）；栈地址不算。
fn is_field_address(
    address: &SemanticExpression,
    definitions: &Definitions,
    static_fields: Option<i64>,
    depth: i32,
) -> bool {
    if depth > 4 {
        return false;
    }

    match &address.kind {
        SemanticExpressionKind::Local { id, .. } => definitions.get(id).is_some_and(|defined| {
            is_field_address(defined, definitions, static_fields, depth + 1)
        }),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
            is_field_address(&arguments[1], definitions, static_fields, depth + 1)
                && is_field_address(&arguments[2], definitions, static_fields, depth + 1)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            if matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
                is_object_base(left, definitions, static_fields)
            } else {
                matches!(left.kind, SemanticExpressionKind::Constant { .. })
                    && is_object_base(right, definitions, static_fields)
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if (name.as_ref() == "ptr.add"
            || name.as_ref() == ADDRESS_WRITEBACK
            || name.as_ref() == STORE_WRITEBACK)
            && arguments.len() == 2 =>
        {
            if matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }) {
                is_object_base(&arguments[0], definitions, static_fields)
            } else {
                matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. })
                    && is_object_base(&arguments[1], definitions, static_fields)
            }
        }
        SemanticExpressionKind::Field { .. }
            if matches!(address.ty, TypeConstraint::ManagedValue { .. }) =>
        {
            true
        }
        // 静态存储块开头的字段（`Vector3.zeroVector` 在位移 0）：地址就是存储块本身。
        _ => is_static_storage(address, definitions, static_fields),
    }
}

fn is_object_base(
    basis: &SemanticExpression,
    definitions: &Definitions,
    static_fields: Option<i64>,
) -> bool {
    (matches!(
        basis.kind,
        SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Field { .. }
    ) && !preferred_name_is(basis, &["sp", "x29"])
        && !matches!(basis.ty, TypeConstraint::Integer { .. }))
        || is_static_storage(basis, definitions, static_fields)
}

/// 类的静态存储块：`load.unknown(klass, static_fields)`（或单赋值成它的局部），klass（或其单赋值定义）是托管类型的类指针。
fn is_static_storage(
    basis: &SemanticExpression,
    definitions: &Definitions,
    static_fields: Option<i64>,
) -> bool {
    let Some(storage) = static_fields else {
        return false;
    };
    let resolved_owned: Arc<SemanticExpression> =
        if let SemanticExpressionKind::Local { id, .. } = &basis.kind
            && let Some(loaded) = definitions.get(id)
        {
            loaded.clone()
        } else {
            Arc::new(basis.clone())
        };
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &resolved_owned.kind
    else {
        return false;
    };
    if name.as_ref() != "load.unknown" || arguments.len() != 2 {
        return false;
    }
    let klass = &arguments[0];
    let klass_is_managed = matches!(
        klass.ty,
        TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. }
    ) || (matches!(&klass.kind, SemanticExpressionKind::Local { .. })
        && match &klass.kind {
            SemanticExpressionKind::Local { id, .. } => {
                definitions.get(id).is_some_and(|klass_def| {
                    matches!(
                        klass_def.ty,
                        TypeConstraint::ManagedReference { .. }
                            | TypeConstraint::ManagedValue { .. }
                    )
                })
            }
            _ => false,
        });
    klass_is_managed && SemanticConstants::try_int64(&arguments[1]) == Some(storage)
}

/// 汇合块里读之前：不写内存，也不改 p。
fn pointer_unmodified_before(block: &SemanticBlock, index: usize, pointer: i32) -> bool {
    for at in 0..index.min(block.statements.len()) {
        if let SemanticStatementKind::Assign { target, .. } = &block.statements[at].kind
            && local_id(target) == Some(pointer)
        {
            return false;
        }
    }
    true
}

fn quiet_before(block: &SemanticBlock, index: usize, pointer: i32) -> bool {
    for at in 0..index.min(block.statements.len()) {
        let statement = &block.statements[at];
        if writes_memory(statement)
            || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if local_id(target) == Some(pointer))
        {
            return false;
        }
    }
    true
}

/// 按求值顺序（接收者、实参从左到右，调用在它的实参都算完之后才执行），读之前语句里已经有调用执行完：
/// 那次调用可能改写内存，各臂提前读到的就不一定是同一个值，不动。读本身是某次调用的实参时不算。
fn call_completes_before(statement: &SemanticStatement, load: &Arc<SemanticExpression>) -> bool {
    fn visit(
        node: &Arc<SemanticExpression>,
        load: &Arc<SemanticExpression>,
        reached: &mut bool,
        called: &mut bool,
    ) -> bool {
        if Arc::ptr_eq(node, load) || node.as_ref() == load.as_ref() {
            *reached = true;
            return true;
        }

        for child in SemanticExpressionWalk::children(node) {
            if visit(&child, load, reached, called) {
                return true;
            }
        }

        *called |= matches!(
            node.kind,
            SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::Lambda { .. }
        ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."));
        false
    }

    let mut reached = false;
    let mut called = false;
    for root in SemanticExpressionWalk::roots(statement) {
        if visit(&root, load, &mut reached, &mut called) {
            break;
        }
    }

    !reached || called
}

fn is_non_mutating_runtime_statement(statement: &SemanticStatement) -> bool {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return false;
    };
    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
        return false;
    }
    all_of(value).iter().all(|node| {
        !matches!(
            node.kind,
            SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
        ) && (!matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
            || (!matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call.") || name.starts_with("store.") || name.starts_with("il2cpp."))
                || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { .. } if is_non_mutating_operation(node))))
    })
}

fn writes_memory(statement: &SemanticStatement) -> bool {
    match &statement.kind {
        SemanticStatementKind::StoreIntrinsic { .. }
        | SemanticStatementKind::Throw { .. }
        | SemanticStatementKind::MemoryFence { .. } => return true,
        SemanticStatementKind::Assign { target, .. } => {
            if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                return true;
            }
            if matches!(target.ty, TypeConstraint::ManagedByRef { .. }) {
                return true;
            }
        }
        _ => {}
    }
    SemanticExpressionWalk::all_statement(statement).iter().any(|item| {
        matches!(
            item.kind,
            SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::StackAlloc { .. }
        ) || matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("call.") || name.starts_with("store.") || name.starts_with("il2cpp."))
    })
}
