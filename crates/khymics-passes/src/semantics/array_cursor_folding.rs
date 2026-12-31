//! Port of `Khymics.Decompiler/Semantics/ArrayCursorFolding.cs` (3245 lines).
//!
//! 把指针递增的数组遍历折回下标访问。
//!
//! 源码里的 `for (i = 0; i < a.Length; i++) use(a[i].f)`，clang 不会每轮重算地址，而是
//! 把 `&a[0].f` 提到循环外、每轮加一个元素宽：
//!
//! ```text
//!   p = ptr.add(36, a)                  // 32 是数组头，4 是 f 在元素里的偏移
//!   …  load.compound(p, -4) …
//!   i = 1 + i ; p = 8 + p               // 下标与游标同步递增
//! ```
//!
//! 这个 `p` 到了 C# 里没法写：它是个裸地址，而 `a` 自己是数组，发射出来就是
//! `a + 36` 这种编译不过的加法。按「元素内偏移 = (基址常量 - 数组头) + 访存位移」把每处
//! 访存换成 `a[i].字段`，游标的初始化和步进就都不必留了。
//!
//! 判据全部来自布局事实：数组头是 64 位 ABI 定死的
//! `ManagedArrayType.VectorOffset`，元素宽来自
//! `IInstanceFieldLookup.UnboxedInstanceSize`，字段名来自偏移查表。游标步进必须
//! 正好等于元素宽——对不上就不是逐元素走。下标取「与游标同块、步长为 1 的那个递增局部」，
//! 数组下标只会一格一格走；有多个就宁可不折。
//!
//! 宽访存（`ldr q` 一条读 16 字节）一次覆盖元素里连着的几个字段，取哪一个由
//! `load.compound_part` 的序号决定；那是相对打头字段再偏几个*字段*，不是几个字节，
//! 与 `IInstanceFieldLookup.FindAdjacentInstanceField` 的定义一致。
//!
//! NOTE(port): 全文件已逐成员移植（`Apply`、`FoldElementAddressSelect`、
//! `FoldElementPointerPhi`、`Candidates`/`Fold` 主干、`Substitute` 家族与
//! `FoldPackedRegister`/`SplitMismatchedFieldLocals`/`PromoteFloatZeros` 家族，
//! 见各成员注）。适配点：C# 的 `WritebackFolding.StoreWriteback`/`AddressWriteback`
//! 取 `writeback_folding::{STORE_WRITEBACK, ADDRESS_WRITEBACK}` 常量；C#
//! `TryLong(object)` 收成对 `ConstValue` 的 `try_long_value`（只认
//! I32/I64/U32/U64，与 C# 的 int/long/uint/ulong 对应）；语句引用身份
//! （ReferenceEquals / ReferenceEqualityComparer）以语句在 `method` 中的地址
//! 与 `Arc::ptr_eq` 模拟；改写是否发生以表达式/语句值相等（`!=`）判定，
//! 代替 C# 的 `ReferenceEquals`。

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::array_addressing::ArrayAddressing;
use super::instance_offset_fields::InstanceOffsetFields;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, InstanceFieldBinding};
use super::wide_access_evidence::WideAccessEvidence;
use super::writeback_folding::{ADDRESS_WRITEBACK, STORE_WRITEBACK};

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

/// C# `record ArrayCursorFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct ArrayCursorFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct ArrayCursorFolding;

#[derive(Clone)]
struct AddressSelect {
    local: i32,
    array: SemanticExpression,
    condition: SemanticExpression,
    true_index: i32,
    false_index: i32,
    element: TypeConstraint,
    branch_block: i32,
    true_def: i32,
    false_def: i32,
    join: Option<i32>,
}

/// C# `BranchChoice` record mirror; `false_block` is written but not yet read.
#[derive(Clone)]
#[allow(dead_code)]
struct BranchChoice {
    block_id: i32,
    condition: SemanticExpression,
    true_block: i32,
    false_block: i32,
    join: Option<i32>,
}

#[derive(Clone)]
struct PointerPhiPlan {
    index_local: SemanticExpression,
    // 键是 C# 的 `SemanticStatement.Assign` 引用身份：语句在 `method` 里按引用迭代，
    // 用其地址作键等价于 ReferenceEqualityComparer。
    splits: HashMap<usize, (SemanticExpression, SemanticExpression)>,
}

#[derive(Clone)]
struct Cursor {
    id: i32,
    array: SemanticExpression,
    element: TypeKey,
    element_type: TypeConstraint,
    base_offset: i64,
    stride: i32,
    // 由游标加减常数派生出来、只赋值一次的地址局部 → 相对游标的位移（见 `aliases`）。
    aliases: HashMap<i32, i64>,
    // 折叠时游标所在元素的下标（含起点）；嵌在式子里的读按它换成元素字段。
    index: Option<SemanticExpression>,
    // 游标基址按 `arr + start * stride` 起步时的动态起始下标 `start`。
    start_index: Option<SemanticExpression>,
}

/// 一次宽访存读到的那一段元素，以及它打头的字段。
#[derive(Clone)]
struct WideRead {
    head: InstanceFieldBinding,
    index: SemanticExpression,
    offset: i64,
    width: i32,
}

#[derive(Clone)]
struct PackedLoad {
    id: i32,
    name: Option<Arc<str>>,
}

impl ArrayCursorFolding {
    pub fn apply(
        method: SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> ArrayCursorFoldingResult {
        let Some(fields) = fields else {
            return ArrayCursorFoldingResult { method, folded: 0 };
        };

        let mut folded = 0;
        let mut current = Self::fold_element_address_select(method, fields);
        current = Self::fold_element_pointer_phi(current, fields, &mut folded);
        for candidate in Self::candidates(&current, fields) {
            if let Some(next) = Self::fold(&current, candidate.clone(), fields) {
                current = next;
                folded += 1;
            } else if let Some(packed) = Self::fold_packed_register(&current, &candidate, fields) {
                current = packed;
                folded += 1;
            }
        }

        ArrayCursorFoldingResult {
            method: current,
            folded,
        }
    }

    /// <c>csel</c> 两条元素地址：<c>p = cond ? arr + 32 : arr + 40</c>，再
    /// <c>ldr</c> 那个地址。引用元素的槽里就是引用本身，所以这是
    /// <c>cond ? arr[0] : arr[1]</c>。头长和步长来自 64 位数组布局，不写死脚本。
    fn fold_element_address_select(
        method: SemanticMethod,
        fields: &dyn IInstanceFieldLookup,
    ) -> SemanticMethod {
        let mut definitions: IndexMap<i32, Vec<(i32, SemanticExpression)>> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let Some(local) = Self::as_local(target) else {
                    continue;
                };
                definitions
                    .entry(local.0)
                    .or_default()
                    .push((block.id, (**value).clone()));
            }
        }

        let mut plans: Vec<AddressSelect> = Vec::new();
        let blocks: HashMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        for (id, values) in &definitions {
            if values.len() != 2 {
                continue;
            }
            let Some((left_array, left_index, element)) =
                Self::try_element_address(&values[0].1, fields)
            else {
                continue;
            };
            let Some((right_array, right_index, _)) =
                Self::try_element_address(&values[1].1, fields)
            else {
                continue;
            };
            if !Self::same_array(&left_array, &right_array)
                || left_index == right_index
                || !Self::type_is_reference(&element)
            {
                continue;
            }
            let Some(branch) = Self::matching_branch(&method, &blocks, values[0].0, values[1].0)
            else {
                continue;
            };
            plans.push(AddressSelect {
                local: *id,
                array: left_array,
                condition: branch.condition,
                true_index: if branch.true_block == values[0].0 {
                    left_index
                } else {
                    right_index
                },
                false_index: if branch.true_block == values[0].0 {
                    right_index
                } else {
                    left_index
                },
                element,
                branch_block: branch.block_id,
                true_def: values[0].0,
                false_def: values[1].0,
                join: branch.join,
            });
        }

        if plans.is_empty() {
            return method;
        }

        let selected: IndexMap<i32, AddressSelect> =
            plans.iter().map(|p| (p.local, p.clone())).collect();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let Some(local) = Self::as_local(target)
                    && let Some(plan) = selected.get(&local.0)
                    && (block.id == plan.true_def || block.id == plan.false_def)
                {
                    changed = true;
                    continue;
                }

                if let SemanticStatementKind::ConditionalBranch { .. } = &statement.kind
                    && let Some(plan) = Self::try_plan_for_branch(&selected, block.id)
                    && let Some(join) = plan.join
                {
                    statements.push(SemanticStatement::new(
                        SemanticStatementKind::Branch { target_block: join },
                        statement.evidence.clone(),
                    ));
                    changed = true;
                    continue;
                }

                let next = Self::rewrite_address_load_statement(statement, &selected);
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

        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// 汇合局部 <c>p: ref T[]</c> 在各前驱臂上分别收到数组基址（<c>arr</c>）或按元素步长移位的元素地址
    /// （<c>arr + idx * stride</c>），且所有读取都形如 <c>p[k]</c>（例如 clang 把 <c>points[0].M()</c> 与
    /// <c>points[i].M()</c> 尾合并成先选元素指针再调 <c>p[0].M()</c>）。
    /// 将元素偏移拆到独立的整数下标局部 <c>index</c>：<c>p</c> 保持纯粹的数组引用（<c>p = arr; index = 0 / idx</c>），
    /// 每处 <c>p[k]</c> 还原为 <c>p[index]</c> / <c>p[index + k]</c>，彻底消除 <c>(long)ToPointer(arr) + idx * stride</c>。
    fn fold_element_pointer_phi(
        method: SemanticMethod,
        fields: &dyn IInstanceFieldLookup,
        folded: &mut i32,
    ) -> SemanticMethod {
        let mut definitions: IndexMap<i32, Vec<(usize, SemanticExpression)>> = IndexMap::new();
        let mut max_local_id = 0;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let stmt_ptr = statement as *const SemanticStatement as usize;
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                        && *id > max_local_id
                    {
                        max_local_id = *id;
                    }
                }
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let Some(local) = Self::as_local(target)
                {
                    definitions
                        .entry(local.0)
                        .or_default()
                        .push((stmt_ptr, (**target).clone()));
                }
            }
        }

        let mut plans: IndexMap<i32, PointerPhiPlan> = IndexMap::new();
        for (id, defs) in &definitions {
            if defs.len() < 2 {
                continue;
            }
            let target_type = defs[0].1.ty.clone();
            if ManagedArrayType::rank_of(&target_type) != 1
                || ManagedArrayType::try_element(&target_type).is_none()
                || Self::element_stride(
                    &ManagedArrayType::try_element(&target_type).unwrap(),
                    fields,
                )
                .is_none()
            {
                continue;
            }
            let element_type = ManagedArrayType::try_element(&target_type).unwrap();
            let Some(stride) = Self::element_stride(&element_type, fields) else {
                continue;
            };
            if stride <= 0 {
                continue;
            }

            let mut splits: HashMap<usize, (SemanticExpression, SemanticExpression)> =
                HashMap::new();
            let mut has_scaled = false;
            let mut valid = true;
            for (stmt_ptr, _target) in defs {
                // 找出这条赋值语句（按引用身份）。
                let Some(assign_value) = Self::find_assign_value(&method, *stmt_ptr) else {
                    valid = false;
                    break;
                };
                // 不处理自递增循环游标（p = p + stride 交给 Fold 处理）。
                if SemanticExpressionWalk::all(Some(&assign_value))
                    .iter()
                    .any(|expr| matches!(&expr.kind, SemanticExpressionKind::Local { id: lid, .. } if lid == id))
                {
                    valid = false;
                    break;
                }

                if let Some((scaled_array, scaled_index)) =
                    Self::unwrap_scaled_array_base(&assign_value, stride)
                    && ManagedArrayType::rank_of(&scaled_array.ty) == 1
                    && let Some(scaled_elem) = ManagedArrayType::try_element(&scaled_array.ty)
                    && Self::element_stride(&scaled_elem, fields) == Some(stride)
                {
                    splits.insert(*stmt_ptr, (scaled_array, scaled_index));
                    has_scaled = true;
                } else if ManagedArrayType::rank_of(&assign_value.ty) == 1
                    && ManagedArrayType::try_element(&assign_value.ty)
                        .is_some_and(|t| Self::element_stride(&t, fields) == Some(stride))
                {
                    splits.insert(
                        *stmt_ptr,
                        (
                            (*assign_value).clone(),
                            Self::int_constant(0, &assign_value.evidence),
                        ),
                    );
                } else {
                    valid = false;
                    break;
                }
            }

            if !valid || !has_scaled || !Self::only_used_as_one_dim_array_base(&method, *id) {
                continue;
            }

            max_local_id += 1;
            let index_local = SemanticExpression::local(
                max_local_id,
                Some(Arc::from("index")),
                Self::int32(&defs[0].1.evidence),
                defs[0].1.evidence.clone(),
            );
            plans.insert(
                *id,
                PointerPhiPlan {
                    index_local,
                    splits,
                },
            );
        }

        if plans.is_empty() {
            return method;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let stmt_ptr = statement as *const SemanticStatement as usize;
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let Some(local) = Self::as_local(target)
                    && let Some(plan) = plans.get(&local.0)
                    && let Some(split) = plan.splits.get(&stmt_ptr)
                {
                    let mapped_array = Self::rewrite_pointer_phi_reads(&split.0, &plans);
                    let mapped_index = Self::rewrite_pointer_phi_reads(&split.1, &plans);
                    let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                        unreachable!()
                    };
                    statements.push(SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Arc::new(mapped_array),
                        },
                        statement.evidence.clone(),
                    ));
                    statements.push(SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(plan.index_local.clone()),
                            value: Arc::new(mapped_index),
                        },
                        statement.evidence.clone(),
                    ));
                    changed = true;
                    continue;
                }

                let next = SemanticExpressionMap::map_statement(statement, &|expr| {
                    Self::rewrite_pointer_phi_node(expr, &plans)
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

        if rewritten.is_empty() {
            return method;
        }

        *folded += plans.len() as i32;
        SemanticReachability::keep_reachable(&method, &rewritten)
    }

    fn only_used_as_one_dim_array_base(method: &SemanticMethod, local_id: i32) -> bool {
        let mut seen_read = false;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                    && Self::mentions_statement(statement, local_id)
                {
                    return false;
                }

                for root in SemanticExpressionWalk::roots(statement) {
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && Arc::ptr_eq(&root, target)
                        && Self::as_local(target).is_some_and(|l| l.0 == local_id)
                    {
                        continue;
                    }

                    if !Self::check_pointer_phi_uses(&root, local_id, &mut seen_read) {
                        return false;
                    }
                }
            }
        }

        seen_read
    }

    fn check_pointer_phi_uses(
        expression: &SemanticExpression,
        local_id: i32,
        seen_read: &mut bool,
    ) -> bool {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            if *id == local_id {
                return false;
            }
        }

        if let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second: None,
            ..
        } = &expression.kind
            && let Some(base) = Self::as_local(array)
            && base.0 == local_id
        {
            *seen_read = true;
            return Self::check_pointer_phi_uses(index, local_id, seen_read);
        }

        for child in SemanticExpressionWalk::children(expression) {
            if !Self::check_pointer_phi_uses(&child, local_id, seen_read) {
                return false;
            }
        }

        true
    }

    fn rewrite_pointer_phi_reads(
        expression: &SemanticExpression,
        plans: &IndexMap<i32, PointerPhiPlan>,
    ) -> SemanticExpression {
        let mapped = SemanticExpressionMap::map(Arc::new(expression.clone()), &|node| {
            Self::rewrite_pointer_phi_node(node, plans)
        });
        (*mapped).clone()
    }

    fn rewrite_pointer_phi_node(
        expression: Arc<SemanticExpression>,
        plans: &IndexMap<i32, PointerPhiPlan>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second: None,
            ..
        } = &expression.kind
            && let Some(base) = Self::as_local(array)
            && let Some(plan) = plans.get(&base.0)
        {
            let shifted = if SemanticConstants::try_int64(index).is_some_and(|c| c == 0) {
                plan.index_local.clone()
            } else {
                SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: Arc::new(plan.index_local.clone()),
                        right: index.clone(),
                    },
                    index.ty.clone(),
                    expression.evidence.clone(),
                )
            };
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: array.clone(),
                    index: Arc::new(shifted),
                    second: None,
                    extra_indices: match &expression.kind {
                        SemanticExpressionKind::ArrayElement { extra_indices, .. } => {
                            extra_indices.clone()
                        }
                        _ => Arc::from(Vec::new()),
                    },
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }

        expression
    }

    fn try_plan_for_branch(
        selected: &IndexMap<i32, AddressSelect>,
        block_id: i32,
    ) -> Option<AddressSelect> {
        selected
            .values()
            .find(|item| item.branch_block == block_id)
            .cloned()
    }

    fn rewrite_address_load_statement(
        statement: &SemanticStatement,
        selected: &IndexMap<i32, AddressSelect>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Arc::new(Self::rewrite_address_load(value, selected)),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Expression { value } => SemanticStatement::new(
                SemanticStatementKind::Expression {
                    value: Arc::new(Self::rewrite_address_load(value, selected)),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement::new(
                SemanticStatementKind::Return {
                    value: Some(Arc::new(Self::rewrite_address_load(value, selected))),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Return { value: None } => statement.clone(),
            _ => statement.clone(),
        }
    }

    fn rewrite_address_load(
        expression: &SemanticExpression,
        selected: &IndexMap<i32, AddressSelect>,
    ) -> SemanticExpression {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "load.unknown"
            && !arguments.is_empty()
            && let Some(local) = Self::as_local(&arguments[0])
            && (arguments.len() == 1
                || arguments.len() == 2
                    && matches!(&arguments[1].kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::I32(0) | ConstValue::I64(0))))
            && let Some(plan) = selected.get(&local.0)
        {
            return SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("ssa.select"),
                    arguments: Arc::from(vec![
                        plan.condition.clone(),
                        Self::element_at(
                            &plan.array,
                            plan.true_index,
                            &plan.element,
                            &expression.evidence,
                        ),
                        Self::element_at(
                            &plan.array,
                            plan.false_index,
                            &plan.element,
                            &expression.evidence,
                        ),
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
                plan.element.clone(),
                expression.evidence.clone(),
            );
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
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
                arguments,
            } => SemanticExpression::new(
                SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|r| Arc::new(Self::rewrite_address_load(r, selected))),
                    arguments: Self::rewrite_many(arguments, selected),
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
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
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
            } => SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Self::rewrite_many(arguments, selected),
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
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(Self::rewrite_address_load(left, selected)),
                    right: Arc::new(Self::rewrite_address_load(right, selected)),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Unary { operator, operand } => SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Arc::new(Self::rewrite_address_load(operand, selected)),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            _ => expression.clone(),
        }
    }

    fn rewrite_many(
        expressions: &[SemanticExpression],
        selected: &IndexMap<i32, AddressSelect>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::new());
        }
        Arc::from(
            expressions
                .iter()
                .map(|e| Self::rewrite_address_load(e, selected))
                .collect::<Vec<_>>(),
        )
    }

    fn element_at(
        array: &SemanticExpression,
        index: i32,
        element: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::ArrayElement {
                array: Arc::new(array.clone()),
                index: Arc::new(SemanticExpression::constant(
                    ConstValue::I64(i64::from(index)),
                    Self::int32(evidence),
                    evidence.clone(),
                )),
                second: None,
                extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
            },
            element.clone(),
            evidence.clone(),
        )
    }

    fn try_element_address(
        value: &SemanticExpression,
        fields: &dyn IInstanceFieldLookup,
    ) -> Option<(SemanticExpression, i32, TypeConstraint)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "ptr.add" | "arm64.add") || arguments.len() != 2 {
            return None;
        }
        let (left, right) = (&arguments[0], &arguments[1]);
        let (basis, offset) = if ManagedArrayType::rank_of(&right.ty) == 1
            && let Some(offset) = SemanticConstants::try_int64(left)
        {
            (right, offset)
        } else if ManagedArrayType::rank_of(&left.ty) == 1
            && let Some(offset) = SemanticConstants::try_int64(right)
        {
            (left, offset)
        } else {
            return None;
        };

        let element = ManagedArrayType::try_element(&basis.ty)?;
        let stride = ArrayAddressing::try_element_stride(&element, Some(fields), None)?;
        if stride <= 0 || offset < i64::from(ManagedArrayType::VECTOR_OFFSET) {
            return None;
        }
        let delta = offset - i64::from(ManagedArrayType::VECTOR_OFFSET);
        if delta % i64::from(stride) != 0 {
            return None;
        }
        let resolved = delta / i64::from(stride);
        if !(0..=64).contains(&resolved) {
            return None;
        }
        Some((basis.clone(), resolved as i32, element))
    }

    fn type_is_reference(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedReference { .. })
    }

    fn same_array(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    fn matching_branch(
        method: &SemanticMethod,
        blocks: &HashMap<i32, &SemanticBlock>,
        left_def: i32,
        right_def: i32,
    ) -> Option<BranchChoice> {
        let mut found: Option<BranchChoice> = None;
        for block in &method.blocks {
            let Some(last) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            else {
                continue;
            };
            let true_hit = Self::hits(blocks, *true_block, left_def, right_def);
            let false_hit = Self::hits(blocks, *false_block, left_def, right_def);
            if true_hit.is_none() || false_hit.is_none() || true_hit == false_hit {
                continue;
            }
            let join = Self::join_of(blocks, left_def, right_def);
            if found.is_some() {
                return None;
            }
            found = Some(BranchChoice {
                block_id: block.id,
                condition: (**condition).clone(),
                true_block: true_hit.unwrap(),
                false_block: false_hit.unwrap(),
                join,
            });
        }
        found
    }

    fn hits(
        blocks: &HashMap<i32, &SemanticBlock>,
        start: i32,
        left_def: i32,
        right_def: i32,
    ) -> Option<i32> {
        let mut current = start;
        for _depth in 0..6 {
            if current == left_def || current == right_def {
                return Some(current);
            }
            let block = blocks.get(&current)?;
            if block.statements.len() != 1 {
                return None;
            }
            let SemanticStatementKind::Branch { target_block } = &block.statements[0].kind else {
                return None;
            };
            current = *target_block;
        }
        None
    }

    fn join_of(
        blocks: &HashMap<i32, &SemanticBlock>,
        left_def: i32,
        right_def: i32,
    ) -> Option<i32> {
        let left = Self::only_goto(blocks, left_def);
        let right = Self::only_goto(blocks, right_def);
        match (left, right) {
            (Some(target), Some(other)) if target == other => Some(target),
            _ => None,
        }
    }

    fn only_goto(blocks: &HashMap<i32, &SemanticBlock>, id: i32) -> Option<i32> {
        let block = blocks.get(&id)?;
        let mut branch: Option<i32> = None;
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Assign { .. } => continue,
                SemanticStatementKind::Branch { target_block } if branch.is_none() => {
                    branch = Some(*target_block);
                }
                _ => return None,
            }
        }
        branch
    }

    /// <c>ptr.add(a, b)</c> 的两格不分先后，数组在哪一格都行；另一格必须是常量。
    fn base(
        first: &SemanticExpression,
        second: &SemanticExpression,
    ) -> Option<(SemanticExpression, i64)> {
        if ManagedArrayType::rank_of(&second.ty) == 1
            && let Some(from_left) = Self::const_long(first)
        {
            return Some((second.clone(), from_left));
        }
        if ManagedArrayType::rank_of(&first.ty) == 1
            && let Some(from_right) = Self::const_long(second)
        {
            return Some((first.clone(), from_right));
        }
        None
    }

    /// 游标初始化的两个操作数：<c>ptr.add(a, b)</c>，或数组类型晚于 lowering 才定下来时
    /// 留下的裸 <c>a + b</c>。
    fn cursor_operands(
        value: &SemanticExpression,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                Some((arguments[0].clone(), arguments[1].clone()))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => Some(((**left).clone(), (**right).clone())),
            _ => None,
        }
    }

    /// 游标：<c>p = ptr.add(常量, 数组)</c>，常量落在元素区之内。落在头里说明读的是
    /// <c>max_length</c> 那一档，那不是遍历。
    fn candidates(method: &SemanticMethod, fields: &dyn IInstanceFieldLookup) -> Vec<Cursor> {
        let definitions = SemanticDefinitions::collect(method);
        let mut result = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let Some((target_id, _)) = Self::as_local(target) else {
                    continue;
                };
                let Some((first, second)) = Self::cursor_operands(value) else {
                    continue;
                };
                let Some((mut array, offset)) = Self::base(&first, &second) else {
                    continue;
                };
                let Some(mut element_type) = ManagedArrayType::try_element(&array.ty) else {
                    continue;
                };
                let Some(stride) = Self::element_stride(&element_type, fields) else {
                    continue;
                };
                if stride <= 0
                    || offset < i64::from(ManagedArrayType::VECTOR_OFFSET) - i64::from(stride)
                {
                    continue;
                }
                let Some(element) = ManagedArrayType::key_of(&element_type) else {
                    continue;
                };

                // 游标基址本身可能是提前按起始下标移位后的数组指针：`x11 = ptr.add(arr, start << k); p = ptr.add(44, x11)`
                // （clang 给 `for (int i = start; i < arr.Length; i++) arr[i] = ...` 外提的起始元素指针）。
                // 只要移位步长严格等于元素体积，就解开回真正的数组并记下起始下标 `start`。
                let mut start_index: Option<SemanticExpression> = None;
                if let Some((base_id, _)) = Self::as_local(&array)
                    && let Some(base_def) = definitions.get(&base_id)
                    && let Some((real_array, scaled_start)) =
                        Self::unwrap_scaled_array_base(base_def, stride)
                    && ManagedArrayType::rank_of(&real_array.ty) == 1
                    && ManagedArrayType::try_element(&real_array.ty)
                        .is_some_and(|t| Self::element_stride(&t, fields) == Some(stride))
                {
                    array = real_array;
                    start_index = Some(scaled_start);
                }

                // TryElement 只看名字，值类型元素也给成引用；按 metadata 修正，
                // 后面「整颗元素写」才能对上 val 类型的局部。
                let reference_evidence = match &element_type {
                    TypeConstraint::ManagedReference { evidence, .. } => Some(evidence.clone()),
                    _ => None,
                };
                if let Some(evidence) = reference_evidence
                    && fields.is_value_type(&element, None) == Some(true)
                {
                    element_type = TypeConstraint::ManagedValue {
                        ty: element.clone(),
                        evidence,
                    };
                }

                result.push(Cursor {
                    id: target_id,
                    array,
                    element,
                    element_type,
                    base_offset: offset,
                    stride,
                    aliases: HashMap::new(),
                    index: None,
                    start_index,
                });
            }
        }
        result
    }

    fn unwrap_scaled_array_base(
        definition: &SemanticExpression,
        stride: i32,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        let (first, second) = Self::cursor_operands(definition)?;
        let (array, offset) = if ManagedArrayType::rank_of(&first.ty) == 1 {
            (first, second)
        } else if ManagedArrayType::rank_of(&second.ty) == 1 {
            (second, first)
        } else {
            return None;
        };

        let index = match &offset.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<" => {
                let bits = SemanticConstants::try_int64(right)?;
                if !((0..32).contains(&bits) && (1i64 << (bits as u32)) == i64::from(stride)) {
                    return None;
                }
                (**left).clone()
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*" => {
                if SemanticConstants::try_int64(right) == Some(i64::from(stride)) {
                    (**left).clone()
                } else if SemanticConstants::try_int64(left) == Some(i64::from(stride)) {
                    (**right).clone()
                } else {
                    return None;
                }
            }
            _ if stride == 1 && matches!(offset.ty, TypeConstraint::Integer { .. }) => {
                offset.clone()
            }
            _ => return None,
        };
        Some((array, index))
    }

    /// 元素宽：值类型按实例布局；引用元素是一枚指针，与 Unity 版本无关。
    /// 基元值类型没有字段表，按位宽算。`ManagedArrayType.TryElement` 只看名字，
    /// 非基元元素一律给 ManagedReference，是不是值类型要问 metadata。
    fn element_stride(
        element_type: &TypeConstraint,
        fields: &dyn IInstanceFieldLookup,
    ) -> Option<i32> {
        match element_type {
            TypeConstraint::Integer { width, .. } => Some((width / 8).max(1)),
            TypeConstraint::Float { width, .. } => Some((width / 8).max(1)),
            // 引用数组的元素是一枚指针。metadata 没标成值类型时也按 8 字节走
            // （64 位 il2cpp，2020–6000）。已经确认是值类型的仍按未装箱体积。
            TypeConstraint::ManagedReference { .. }
                if ManagedArrayType::key_of(element_type)
                    .is_some_and(|k| fields.is_value_type(&k, None) == Some(true)) =>
            {
                let key = ManagedArrayType::key_of(element_type).unwrap();
                fields.unboxed_instance_size(&key, None)
            }
            TypeConstraint::ManagedReference { .. } => Some(8),
            _ => {
                let element = ManagedArrayType::key_of(element_type)?;
                match fields.is_value_type(&element, None) {
                    Some(false) => Some(8),
                    Some(true) => fields.unboxed_instance_size(&element, None),
                    None => fields.unboxed_instance_size(&element, None),
                }
            }
        }
    }

    fn fold(
        method: &SemanticMethod,
        mut cursor: Cursor,
        fields: &dyn IInstanceFieldLookup,
    ) -> Option<SemanticMethod> {
        // 访存早被别的趟换成了下标访问时，游标只剩自己的初始化和步进，是死代码。
        if let Some(unread) = Self::drop_unread_cursor(method, &cursor) {
            return Some(unread);
        }

        // 游标可以不从元素 0 起步：`p = arr + 40` 是 a[1]。下标和游标一起起步，游标在起点元素时下标是它的初值，
        // 读到的是 下标 + (起点 − 初值) 号元素。进循环时下标被赋成一个不是常量的值，就算不出这个差：trench LeanAudioStream.OnAudioRead 的
        // `p = &data[0]` 每轮 +4，同块里唯一 +1 的是从 `this.position` 起步的 position，按 0 算就把 data[count] 写成了 data[position]。
        let raw_index = Self::index(method, &cursor)?;
        if Self::enters_with_unknown_value(method, &raw_index, &cursor) {
            return None;
        }

        let starts = Self::starts_at_cursor_start(method, &raw_index, &cursor);
        let initial = Self::initial_value(method, &raw_index);
        let index = Self::with_origin(&raw_index, &cursor, initial, starts);
        cursor.aliases = Self::aliases(method, &cursor);
        cursor.index = Some(index.clone());
        let step_temps = Self::dedicated_step_temps(method, &cursor);

        // 先认宽访存：它们的结果要在别处换成具体字段，得先收齐。
        let mut reads: HashMap<i32, WideRead> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let Some((target_id, _)) = Self::as_local(target) else {
                    continue;
                };
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &value.kind
                else {
                    continue;
                };
                if !matches!(name.as_ref(), "load.compound" | "load.unknown") {
                    continue;
                }
                if let Some(at) = Self::within(arguments, &cursor)
                    && let Some(head) = fields.find_instance_field(&cursor.element, at.1, None)
                {
                    reads.insert(
                        target_id,
                        WideRead {
                            head,
                            index: Self::shifted(&index, at.0),
                            offset: at.1,
                            width: *access_width,
                        },
                    );
                }
            }
        }

        let has_stores = method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                Self::try_element_store(statement, &cursor, &index, fields).is_some()
            })
        });
        if reads.is_empty() && !has_stores {
            return None;
        }

        let mut ordered: IndexMap<i32, Vec<SemanticStatement>> = IndexMap::new();
        for block in &method.blocks {
            ordered.insert(
                block.id,
                Self::sink_index_step(&block.statements, &cursor, &index, &reads),
            );
        }
        if !Self::reads_keep_their_index(&ordered, &raw_index, &reads) {
            return None;
        }

        let failed = Cell::new(false);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in &ordered[&block.id] {
                // 游标的初始化、步进，以及宽访存本身都不必留：使用点全换成字段访问了。
                if Self::is_cursor_definition(statement, &cursor)
                    || Self::is_wide_read(statement, &reads)
                    || Self::is_dedicated_step_temp(statement, &step_temps)
                {
                    changed = true;
                    continue;
                }

                if let Some(element_store) =
                    Self::try_element_store(statement, &cursor, &index, fields)
                {
                    changed = true;
                    statements.push(Self::substitute_statement(
                        &element_store,
                        &cursor,
                        &reads,
                        fields,
                        &failed,
                    ));
                    continue;
                }

                let next = Self::substitute_statement(statement, &cursor, &reads, fields, &failed);
                if failed.get() {
                    return None;
                }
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

        // 换完之后游标和宽读都不该再有人提；提了就说明有认不出的用法，删掉定义会让它们变成
        // 未定义的局部，比留着原样更糟。
        let live = if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        };
        if Self::mentions_method(&live, cursor.id)
            || cursor
                .aliases
                .keys()
                .any(|id| Self::mentions_method(&live, *id))
            || reads.keys().any(|id| Self::mentions_method(&live, *id))
        {
            None
        } else {
            Some(live)
        }
    }

    /// 下标：和游标步进挨着的、步长为 1 的那个递增局部。数组下标只会一格一格走，
    /// 游标一次跨一个元素宽。长度重载有时被拆到下一块直通边，所以也看推进块的
    /// 无条件后继。出现两个不同的 +1 就认不准，整段不折。
    fn index(method: &SemanticMethod, cursor: &Cursor) -> Option<SemanticExpression> {
        let definitions = SemanticDefinitions::collect(method);
        let by_id: HashMap<i32, &SemanticBlock> = method.blocks.iter().map(|b| (b.id, b)).collect();
        let mut found: Option<SemanticExpression> = None;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        for block in &method.blocks {
            if Self::block_advances_cursor(block, cursor, &definitions) {
                pending.push_back(block.id);
            }
        }

        while !pending.is_empty() && seen.len() < 8 {
            let id = pending.pop_front().unwrap();
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = by_id.get(&id) else {
                continue;
            };

            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                    continue;
                };
                let Some((target_id, _)) = Self::as_local(target) else {
                    continue;
                };
                if target_id == cursor.id {
                    continue;
                }
                let stepped = if Self::is_step(statement, target_id, 1, Some(&definitions)) {
                    (**target).clone()
                } else {
                    let Some(carried) = Self::carried_step(method, statement) else {
                        continue;
                    };
                    carried
                };

                if let Some(prev) = &found
                    && let Some(prev_id) = Self::as_local(prev).map(|l| l.0)
                    && let Some(stepped_id) = Self::as_local(&stepped).map(|l| l.0)
                    && prev_id != stepped_id
                {
                    return None;
                }
                found = Some(stepped);
            }

            if let Some(next) = Self::unconditional_target(block) {
                pending.push_back(next);
            }
        }

        match found {
            Some(value) => Some(value),
            None => Self::copied_back_index(method, cursor, &definitions),
        }
    }

    /// 推进游标的那一块以条件回跳收尾时（TrackTerrainLine.UpdateMesh：循环头先算 `t = 1 + q`，游标步进在循环尾），下标的推进
    /// 落在回边的 φ 边块里：代换之后是 `q = 1 + q`（或 `q = t`）。φ 边块只有局部的纯赋值和一条跳转，下标在这里和游标一起推进。
    /// 只认唯一的一个。
    fn copied_back_index(
        method: &SemanticMethod,
        cursor: &Cursor,
        definitions: &Definitions,
    ) -> Option<SemanticExpression> {
        let by_id: HashMap<i32, &SemanticBlock> = method.blocks.iter().map(|b| (b.id, b)).collect();
        let mut found: Option<SemanticExpression> = None;
        for advancing in method
            .blocks
            .iter()
            .filter(|b| Self::block_advances_cursor(b, cursor, definitions))
        {
            let mut successors = SemanticReachability::statement_successors(advancing);
            let mut seen_succ: HashSet<i32> = HashSet::new();
            successors.retain(|id| seen_succ.insert(*id));
            for id in successors {
                let Some(edge) = by_id.get(&id) else {
                    continue;
                };
                if !Self::is_phi_edge(edge) {
                    continue;
                }
                for statement in edge.statements.iter() {
                    let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                        continue;
                    };
                    let Some((target_id, _)) = Self::as_local(target) else {
                        continue;
                    };
                    if target_id == cursor.id {
                        continue;
                    }
                    let stepped = if Self::is_step(statement, target_id, 1, Some(definitions)) {
                        (**target).clone()
                    } else {
                        let Some(carried) = Self::carried_step(method, statement) else {
                            continue;
                        };
                        carried
                    };
                    if let Some(prev) = &found
                        && let Some(prev_id) = Self::as_local(prev).map(|l| l.0)
                        && let Some(stepped_id) = Self::as_local(&stepped).map(|l| l.0)
                        && prev_id != stepped_id
                    {
                        return None;
                    }
                    found = Some(stepped);
                }
            }
        }
        found
    }

    /// φ 边块：只有给局部的纯赋值（没有调用、构造、访存），最后一条是跳转。
    fn is_phi_edge(block: &SemanticBlock) -> bool {
        if block.statements.is_empty() {
            return false;
        }
        if !matches!(
            block.statements.last().unwrap().kind,
            SemanticStatementKind::Branch { .. }
        ) {
            return false;
        }
        block.statements[..block.statements.len() - 1]
            .iter()
            .all(|statement| {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    return false;
                };
                Self::as_local(target).is_some()
                    && !SemanticExpressionWalk::all(Some(value)).iter().any(|e| {
                        matches!(
                            e.kind,
                            SemanticExpressionKind::Call { .. }
                                | SemanticExpressionKind::NewObject { .. }
                                | SemanticExpressionKind::NewArray { .. }
                                | SemanticExpressionKind::RuntimeIntrinsic { .. }
                        )
                    })
            })
    }

    /// 下标的新旧值同时活着时（<c>for (p = n - 1, q = 0; q &lt; n; p = q++)</c>：旧值还要抄给 p），步进不是自增，
    /// 而是 <c>t = 1 + q</c>、回边上再 <c>q = t</c>（SSA 出来的 φ 抄写）。这一圈里的访存看到的下标是 q，不是 t。
    /// q 只许有常量初值和这句抄回，t 只有这一次定义；否则不算。
    fn carried_step(
        method: &SemanticMethod,
        statement: &SemanticStatement,
    ) -> Option<SemanticExpression> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let Some((next_id, _)) = Self::as_local(target) else {
            return None;
        };
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        else {
            return None;
        };
        if operator.as_ref() != "+" {
            return None;
        }
        let current: SemanticExpression = if let Some((_id, _)) = Self::as_local(left)
            && SemanticConstants::try_int64(right).is_some_and(|one| one == 1)
        {
            (**left).clone()
        } else if let Some((_id, _)) = Self::as_local(right)
            && SemanticConstants::try_int64(left).is_some_and(|one| one == 1)
        {
            (**right).clone()
        } else {
            return None;
        };
        let current_id = Self::as_local(&current)?.0;
        let _ = current_id;
        if Self::as_local(&current).is_some_and(|l| l.0 == next_id) {
            return None;
        }

        let mut copied_back = false;
        for block in &method.blocks {
            for assign in block.statements.iter() {
                let SemanticStatementKind::Assign {
                    target: written_target,
                    value: written_value,
                } = &assign.kind
                else {
                    continue;
                };
                let Some((written_id, _)) = Self::as_local(written_target) else {
                    continue;
                };
                if written_id == next_id && !std::ptr::eq(assign, statement) {
                    return None;
                }
                if written_id != current_id {
                    continue;
                }
                if let Some((source_id, _)) = Self::as_local(written_value)
                    && source_id == next_id
                {
                    copied_back = true;
                } else if SemanticConstants::try_int64(written_value).is_none() {
                    return None;
                }
            }
        }

        if copied_back { Some(current) } else { None }
    }

    fn unconditional_target(block: &SemanticBlock) -> Option<i32> {
        let mut target: Option<i32> = None;
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Branch { target_block } => {
                    target = Some(*target_block);
                }
                SemanticStatementKind::ConditionalBranch { .. }
                | SemanticStatementKind::IndirectBranch { .. } => return None,
                _ => {}
            }
        }
        target
    }

    /// 回写和抄回游标可能被分支拆到相邻块：<c>t = store_writeback(p, 8)</c> 和下标
    /// <c>i++</c> 还在同一块，<c>p = t</c> 在回边上。这块仍然在推进游标。
    fn block_advances_cursor(
        block: &SemanticBlock,
        cursor: &Cursor,
        definitions: &Definitions,
    ) -> bool {
        for statement in block.statements.iter() {
            if Self::is_step(
                statement,
                cursor.id,
                i64::from(cursor.stride),
                Some(definitions),
            ) {
                return true;
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let Some((target_id, _)) = Self::as_local(target)
                && target_id != cursor.id
                && Self::is_step_value(value, cursor.id, i64::from(cursor.stride))
            {
                return true;
            }
        }
        false
    }

    /// 递增：<c>x = 常量 + x</c>（两个操作数顺序都算），或 post-index 访存回写
    /// <c>x = store_writeback(x, 常量)</c> / <c>ptr.add</c>——都是 ARM64 后端推进游标的写法。
    /// 回写结果先落到临时局部再抄回游标（<c>t = store_writeback(p, 8); p = t</c>）也算同一步。
    fn is_step(
        statement: &SemanticStatement,
        local: i32,
        step: i64,
        definitions: Option<&Definitions>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        let Some((target_id, _)) = Self::as_local(target) else {
            return false;
        };
        if target_id != local {
            return false;
        }
        if Self::is_step_value(value, local, step) {
            return true;
        }
        let Some(copied_id) = Self::as_local(value).map(|l| l.0) else {
            return false;
        };
        let Some(definitions) = definitions else {
            return false;
        };
        definitions
            .get(&copied_id)
            .is_some_and(|defined| Self::is_step_value(defined, local, step))
    }

    fn is_step_value(value: &SemanticExpression, local: i32, step: i64) -> bool {
        match &value.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "truncate" | "cast" | "int_convert" | "uint_convert"
                ) =>
            {
                Self::is_step_value(operand, local, step)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                Self::matches(left, right, local, step) || Self::matches(right, left, local, step)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | STORE_WRITEBACK | ADDRESS_WRITEBACK
            ) && arguments.len() == 2 =>
            {
                Self::matches(&arguments[0], &arguments[1], local, step)
                    || Self::matches(&arguments[1], &arguments[0], local, step)
            }
            _ => false,
        }
    }

    /// <c>t = store_writeback(p, stride)</c> 且 t 只被抄回 p。折完元素访问后这条临时不能留，
    /// 否则 p 还出现在表达式里，整段折叠会放弃。
    fn dedicated_step_temps(method: &SemanticMethod, cursor: &Cursor) -> HashSet<i32> {
        let mut temps = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let Some((target_id, _)) = Self::as_local(target) else {
                    continue;
                };
                if target_id == cursor.id
                    || !Self::is_step_value(value, cursor.id, i64::from(cursor.stride))
                    || !Self::only_copied_onto(method, target_id, cursor.id)
                {
                    continue;
                }
                temps.insert(target_id);
            }
        }
        temps
    }

    fn only_copied_onto(method: &SemanticMethod, temp: i32, cursor: i32) -> bool {
        let mut seen = false;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if !Self::mentions_statement(statement, temp) {
                    continue;
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let Some((target_id, _)) = Self::as_local(target)
                    && let Some((source_id, _)) = Self::as_local(value)
                    && target_id == cursor
                    && source_id == temp
                {
                    seen = true;
                    continue;
                }
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let Some((defined_id, _)) = Self::as_local(target)
                    && defined_id == temp
                {
                    continue;
                }
                return false;
            }
        }
        seen
    }

    /// 游标（连同只抄回游标的回写临时）除了给自己赋值之外没人读：删掉这些赋值。
    fn drop_unread_cursor(method: &SemanticMethod, cursor: &Cursor) -> Option<SemanticMethod> {
        let temps = Self::dedicated_step_temps(method, cursor);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut kept: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                let mentions = Self::mentions_statement(statement, cursor.id)
                    || temps
                        .iter()
                        .any(|temp| Self::mentions_statement(statement, *temp));
                if !mentions {
                    kept.push(statement.clone());
                    continue;
                }

                // 只删纯地址运算：带调用的赋值删了会丢副作用。
                let has_side_effect =
                    SemanticExpressionWalk::all_statement(statement)
                        .iter()
                        .any(|expression| match &expression.kind {
                            SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::NewObject { .. } => true,
                            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                                name.as_ref().starts_with("call.")
                            }
                            _ => false,
                        });
                if (!Self::is_cursor_definition(statement, cursor)
                    && !Self::is_dedicated_step_temp(statement, &temps))
                    || has_side_effect
                {
                    return None;
                }
            }

            if kept.len() != block.statements.len() {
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

        if rewritten.is_empty() {
            None
        } else {
            Some(SemanticReachability::keep_reachable(method, &rewritten))
        }
    }

    fn is_dedicated_step_temp(statement: &SemanticStatement, temps: &HashSet<i32>) -> bool {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return false;
        };
        Self::as_local(target).is_some_and(|l| temps.contains(&l.0))
    }

    /// <c>store.unknown(v, p, disp)</c> 落在元素区里：位移正好是元素起点且值就是整颗元素
    /// （值类型局部 / 引用）时是 <c>a[i] = v</c>；否则按偏移查字段，是 <c>a[i].f = v</c>。
    fn try_element_store(
        statement: &SemanticStatement,
        cursor: &Cursor,
        index: &SemanticExpression,
        fields: &dyn IInstanceFieldLookup,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.unknown"
            || !(arguments.len() == 2 || arguments.len() == 3)
            || (*access_width > 0 && *access_width > cursor.stride)
            || !Self::as_local(&arguments[1]).is_some_and(|l| l.0 == cursor.id)
        {
            return None;
        }

        let mut displacement = 0i64;
        if arguments.len() == 3 {
            displacement = Self::const_long(&arguments[2])?;
        }

        let within = Self::field_offset(cursor, displacement)?;
        let value = arguments[0].clone();
        let element = SemanticExpression::new(
            SemanticExpressionKind::ArrayElement {
                array: Arc::new(cursor.array.clone()),
                index: Arc::new(index.clone()),
                second: None,
                extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
            },
            cursor.element_type.clone(),
            statement.evidence.clone(),
        );
        if within == 0 && Self::is_whole_element(&value, cursor) {
            return Some(SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: Arc::new(element),
                    value: Arc::new(value),
                },
                statement.evidence.clone(),
            ));
        }

        let field = fields.find_instance_field(&cursor.element, within, None)?;
        Some(SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: field.key.clone(),
                        receiver: Some(Arc::new(element)),
                        is_static: false,
                    },
                    field.ty.clone(),
                    statement.evidence.clone(),
                )),
                value: Arc::new(value),
            },
            statement.evidence.clone(),
        ))
    }

    fn is_whole_element(value: &SemanticExpression, cursor: &Cursor) -> bool {
        match &cursor.element_type {
            TypeConstraint::ManagedReference { .. } => cursor.stride == 8,
            TypeConstraint::Integer { .. } | TypeConstraint::Float { .. } => true,
            _ => {
                matches!(&value.ty, TypeConstraint::ManagedValue { ty: key, .. } if TypeKey::same_definition(key, &cursor.element))
            }
        }
    }

    /// clang 常把下标递增提到元素访问之前（<c>add x21, x21, #1</c> 在 <c>stur</c> 前面）。
    /// 那时访存处的下标已经多 1；把递增沉到本块里最后一次游标使用之后，使用点直接写
    /// <c>a[i]</c>。中间的语句都不读写下标才能挪。宽读的结果也算游标使用：宽读删掉后读挪到用处
    /// （g3 ObjectBreak.CalculateMeshCenter 的 z 先读、<c>i += 1</c> 之后才加进和里）。
    fn sink_index_step(
        statements: &[SemanticStatement],
        cursor: &Cursor,
        index: &SemanticExpression,
        reads: &HashMap<i32, WideRead>,
    ) -> Vec<SemanticStatement> {
        let Some((index_id, _)) = Self::as_local(index) else {
            return statements.to_vec();
        };

        let mut step_at: i64 = -1;
        let mut last_use: i64 = -1;
        for (position, statement) in statements.iter().enumerate() {
            if step_at < 0 && Self::is_step(statement, index_id, 1, None) {
                step_at = position as i64;
                continue;
            }
            if step_at >= 0
                && (Self::uses_cursor(statement, cursor.id)
                    || reads
                        .keys()
                        .any(|read| Self::mentions_statement(statement, *read)))
            {
                last_use = position as i64;
            }
        }

        if step_at < 0 || last_use <= step_at {
            return statements.to_vec();
        }

        for position in (step_at + 1)..=last_use {
            if Self::mentions_statement(&statements[position as usize], index_id) {
                return statements.to_vec();
            }
        }

        let mut reordered = statements.to_vec();
        let step = reordered.remove(step_at as usize);
        reordered.insert(last_use as usize, step);
        reordered
    }

    /// 宽读删掉、用处就地换成元素字段，用处看到的下标得是宽读时那一个：同一块里用处排在宽读后面、中间不改下标；
    /// 别的块里的用处要求宽读之后本块不再改下标、用处之前那一块也没改。步进沉不过去时（中间有语句读下标）就不折，
    /// 否则用处写出来的是下一个元素。
    fn reads_keep_their_index(
        blocks: &IndexMap<i32, Vec<SemanticStatement>>,
        index: &SemanticExpression,
        reads: &HashMap<i32, WideRead>,
    ) -> bool {
        let Some((index_id, _)) = Self::as_local(index) else {
            return true;
        };
        if reads.is_empty() {
            return true;
        }

        let assigns_index = |statement: &SemanticStatement| -> bool {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if Self::as_local(target).is_some_and(|l| l.0 == index_id))
        };

        let mut defined_at: HashMap<i32, (i32, usize)> = HashMap::new();
        for (id, statements) in blocks {
            for (position, statement) in statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let Some((target_id, _)) = Self::as_local(target)
                    && reads.contains_key(&target_id)
                {
                    defined_at.insert(target_id, (*id, position));
                }
            }
        }

        for (id, statements) in blocks {
            for (position, statement) in statements.iter().enumerate() {
                for (read, (block, at)) in &defined_at {
                    if (*block == *id && position == *at)
                        || !Self::mentions_statement(statement, *read)
                    {
                        continue;
                    }
                    let stepped = if *block == *id {
                        position < *at
                            || (*at + 1 < position
                                && statements[*at + 1..position].iter().any(assigns_index))
                    } else {
                        blocks[block].iter().skip(*at + 1).any(assigns_index)
                            || statements[..position].iter().any(assigns_index)
                    };
                    if stepped {
                        return false;
                    }
                }
            }
        }

        true
    }

    fn uses_cursor(statement: &SemanticStatement, cursor_id: i32) -> bool {
        let is_own_assign = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if Self::as_local(target).is_some_and(|l| l.0 == cursor_id));
        if is_own_assign {
            false
        } else {
            Self::mentions_statement(statement, cursor_id)
        }
    }

    fn mentions_statement(statement: &SemanticStatement, local: i32) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|e| matches!(&e.kind, SemanticExpressionKind::Local { id, .. } if *id == local))
    }

    fn mentions_method(method: &SemanticMethod, local: i32) -> bool {
        method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|statement| Self::mentions_statement(statement, local))
        })
    }

    fn matches(
        constant: &SemanticExpression,
        source: &SemanticExpression,
        local: i32,
        step: i64,
    ) -> bool {
        Self::as_local(source).is_some_and(|l| l.0 == local)
            && Self::const_long(constant).is_some_and(|value| value == step)
    }

    fn is_cursor_definition(statement: &SemanticStatement, cursor: &Cursor) -> bool {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return false;
        };
        Self::as_local(target)
            .is_some_and(|l| l.0 == cursor.id || cursor.aliases.contains_key(&l.0))
    }

    /// 由游标加减常数派生、只赋值一次的地址局部（TrackTerrainLine.UpdateMesh：游标停在 a[i].xOffset 上，`x9 = p - 12` 指 a[i].normal、
    /// `x8 = p + 20` 指 a[i + 1].normal，后面按它们读）→ 相对游标的位移。用到它的那几块里不能有游标步进
    /// （步进之后它指的还是上一颗），定义它的那块里步进不能在它前面。
    fn aliases(method: &SemanticMethod, cursor: &Cursor) -> HashMap<i32, i64> {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        let mut candidates: HashMap<i32, (i64, i32, usize)> = HashMap::new();
        let mut steps: HashMap<i32, usize> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let Some((target_id, _)) = Self::as_local(target) else {
                    continue;
                };
                *counts.entry(target_id).or_insert(0) += 1;
                if target_id == cursor.id {
                    steps.entry(block.id).or_insert(index);
                } else if let Some(delta) = Self::alias_delta(value, cursor.id) {
                    candidates.insert(target_id, (delta, block.id, index));
                }
            }
        }

        let mut aliases: HashMap<i32, i64> = HashMap::new();
        for (id, (delta, defined, at)) in candidates {
            if counts.get(&id).copied().unwrap_or(0) != 1
                || steps.get(&defined).is_some_and(|step| *step < at)
                || method.blocks.iter().any(|block| {
                    block.id != defined
                        && steps.contains_key(&block.id)
                        && block
                            .statements
                            .iter()
                            .any(|statement| Self::mentions_statement(statement, id))
                })
            {
                continue;
            }
            aliases.insert(id, delta);
        }
        aliases
    }

    fn alias_delta(value: &SemanticExpression, cursor: i32) -> Option<i64> {
        match &value.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if Self::as_local(left).is_some_and(|l| l.0 == cursor)
                    && let Some(plus) = Self::const_long(right)
                {
                    Some(plus)
                } else if Self::as_local(right).is_some_and(|l| l.0 == cursor)
                    && let Some(plus) = Self::const_long(left)
                {
                    Some(plus)
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" => {
                if Self::as_local(left).is_some_and(|l| l.0 == cursor)
                    && let Some(minus) = Self::const_long(right)
                {
                    Some(-minus)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn shifted(index: &SemanticExpression, shift: i64) -> SemanticExpression {
        if shift == 0 {
            index.clone()
        } else {
            SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from(if shift > 0 { "+" } else { "-" }),
                    left: Arc::new(index.clone()),
                    right: Arc::new(SemanticExpression::constant(
                        ConstValue::I64(shift.abs()),
                        index.ty.clone(),
                        index.evidence.clone(),
                    )),
                },
                index.ty.clone(),
                index.evidence.clone(),
            )
        }
    }

    fn is_wide_read(statement: &SemanticStatement, reads: &HashMap<i32, WideRead>) -> bool {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return false;
        };
        Self::as_local(target).is_some_and(|l| reads.contains_key(&l.0))
    }

    /// 访存位移换算成元素内偏移。位移是无符号写法，负数要按补码折回来。
    fn within(addressing: &[SemanticExpression], cursor: &Cursor) -> Option<(i64, i64)> {
        if !(1..=2).contains(&addressing.len()) {
            return None;
        }
        let (id, _) = Self::as_local(&addressing[0])?;
        let delta = if id != cursor.id {
            *cursor.aliases.get(&id)?
        } else {
            0
        };
        let mut displacement = 0i64;
        if addressing.len() == 2 {
            displacement = Self::const_long(&addressing[1])?;
        }
        Self::element_offset(cursor, delta + displacement)
    }

    /// 相对游标起点所在元素的（元素位移，字段偏移）。支持预增游标（<c>p = arr + 32 - stride</c>）与负位移邻元素访问（<c>arr[i - 1]</c>），
    /// 使用欧几里得下取整除法保证字段偏移始终落在 <c>[0, stride)</c>。
    fn element_offset(cursor: &Cursor, displacement: i64) -> Option<(i64, i64)> {
        if cursor.stride <= 0 {
            return None;
        }
        let into = cursor.base_offset - i64::from(ManagedArrayType::VECTOR_OFFSET) + displacement;
        if into < 0 {
            return None;
        }
        let origin = Self::floor_div(
            cursor.base_offset - i64::from(ManagedArrayType::VECTOR_OFFSET),
            i64::from(cursor.stride),
        );
        let target_element = Self::floor_div(into, i64::from(cursor.stride));
        let field_offset = into - target_element * i64::from(cursor.stride);
        Some((target_element - origin, field_offset))
    }

    /// 相对游标起点所在元素的字段偏移。起点可以是第 k 个元素（<c>arr + 32 + k*stride</c>）或预增游标（<c>arr + 32 - stride</c>），
    /// 访问不能跨到另一个元素，且最终落点必须位于数组元素区内（<c>into &gt;= 0</c>）。
    fn field_offset(cursor: &Cursor, displacement: i64) -> Option<i64> {
        if cursor.stride <= 0 {
            return None;
        }
        let into = cursor.base_offset - i64::from(ManagedArrayType::VECTOR_OFFSET) + displacement;
        if into < 0 {
            return None;
        }
        let origin = Self::floor_div(
            cursor.base_offset - i64::from(ManagedArrayType::VECTOR_OFFSET),
            i64::from(cursor.stride),
        );
        let target_element = Self::floor_div(into, i64::from(cursor.stride));
        if target_element != origin {
            return None;
        }
        Some(into - target_element * i64::from(cursor.stride))
    }

    /// 欧几里得下取整除法（负被除数向下取整，使余数始终落在 <c>[0, divisor)</c>）。
    fn floor_div(numerator: i64, divisor: i64) -> i64 {
        let q = numerator / divisor;
        let r = numerator % divisor;
        if r < 0 { q - 1 } else { q }
    }

    /// g3 ObjectBreak.CalculateMeshCenter 的 <c>for (int i = 1; i &lt; verts.Length; i++)</c>：0 号元素在循环外先读，游标 <c>p = verts + 52</c>
    /// 停在 1 号元素，下标 <c>i = 1</c> 也从 1 起。不看初值就成了 <c>verts[i + 1]</c>（<b>错码</b>）。初值认不出时按 0 算。
    /// 若游标从 <c>arr + start * stride</c> 起步且循环下标的初值正是 <c>start</c>（<c>for (int i = start; i &lt; arr.Length; i++)</c>），
    /// 两者相消，下标直接就是 <c>i</c>；若循环下标从常数 <c>c</c> 起步，则偏移回 <c>start + (i + origin - c)</c>。
    fn with_origin(
        index: &SemanticExpression,
        cursor: &Cursor,
        initial: Option<i64>,
        starts_at_cursor_start: bool,
    ) -> SemanticExpression {
        let origin = Self::floor_div(
            cursor.base_offset - i64::from(ManagedArrayType::VECTOR_OFFSET),
            i64::from(cursor.stride),
        );
        if starts_at_cursor_start {
            return Self::shifted(index, origin);
        }
        let shifted = Self::shifted(index, origin - initial.unwrap_or(0));
        match &cursor.start_index {
            Some(start) => SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(start.clone()),
                    right: Arc::new(shifted.clone()),
                },
                shifted.ty.clone(),
                shifted.evidence.clone(),
            ),
            None => shifted,
        }
    }

    fn peel_integer_casts(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        for _depth in 0..6 {
            let next = match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "sign_extend"
                            | "zero_extend"
                            | "truncate"
                            | "cast"
                            | "int_convert"
                            | "uint_convert"
                    ) =>
                {
                    Some((**operand).clone())
                }
                _ => None,
            };
            match next {
                Some(value) => current = value,
                None => break,
            }
        }
        current
    }

    /// 游标带动态起点 <c>start</c> 时，循环下标的唯一非步进初值（剥去整型扩缩之后）是否正是该 <c>start</c>。
    fn starts_at_cursor_start(
        method: &SemanticMethod,
        index: &SemanticExpression,
        cursor: &Cursor,
    ) -> bool {
        let Some(start) = &cursor.start_index else {
            return false;
        };
        let Some((id, _)) = Self::as_local(index) else {
            return false;
        };
        let target_start = Self::peel_integer_casts(start);
        let definitions = SemanticDefinitions::collect(method);
        let mut saw_init = false;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let Some((target_id, _)) = Self::as_local(target) else {
                    continue;
                };
                if target_id != id || Self::is_step(statement, id, 1, Some(&definitions)) {
                    continue;
                }
                let resolved = Self::resolved_value(value, &definitions);
                let peeled = Self::peel_integer_casts(&resolved);
                if !SemanticDefinitions::structurally_equal(
                    &Arc::new(peeled),
                    &Arc::new(target_start.clone()),
                ) {
                    return false;
                }
                saw_init = true;
            }
        }
        saw_init
    }

    fn resolved_value(value: &SemanticExpression, definitions: &Definitions) -> SemanticExpression {
        if let Some((copied_id, _)) = Self::as_local(value)
            && let Some(defined) = definitions.get(&copied_id)
        {
            (**defined).clone()
        } else {
            value.clone()
        }
    }

    /// 除了步进以外对下标的赋值里有不是常量的（`position = this.position`）：进循环时的值不知道。
    fn enters_with_unknown_value(
        method: &SemanticMethod,
        index: &SemanticExpression,
        cursor: &Cursor,
    ) -> bool {
        let Some((id, _)) = Self::as_local(index) else {
            return false;
        };
        if Self::starts_at_cursor_start(method, index, cursor) {
            return false;
        }
        let definitions = SemanticDefinitions::collect(method);
        method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    return false;
                };
                Self::as_local(target).is_some_and(|l| l.0 == id)
                    && !Self::is_step(statement, id, 1, Some(&definitions))
                    && SemanticConstants::try_int64(&Self::resolved_value(value, &definitions))
                        .is_none()
            })
        })
    }

    /// 下标进循环时的值：除了步进（<c>i = 1 + i</c>，或回边上抄回的 <c>i = t</c>）以外对它的赋值都是同一个常量时就是它，否则为 null。
    fn initial_value(method: &SemanticMethod, index: &SemanticExpression) -> Option<i64> {
        let Some((id, _)) = Self::as_local(index) else {
            return None;
        };
        let definitions = SemanticDefinitions::collect(method);
        let mut initial: Option<i64> = None;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let Some((target_id, _)) = Self::as_local(target) else {
                    continue;
                };
                if target_id != id || Self::is_step(statement, id, 1, Some(&definitions)) {
                    continue;
                }
                let resolved = Self::resolved_value(value, &definitions);
                let Some(constant) = SemanticConstants::try_int64(&resolved) else {
                    return None;
                };
                if initial.is_some_and(|other| other != constant) {
                    return None;
                }
                initial = Some(constant);
            }
        }
        initial
    }

    fn as_local(expression: &SemanticExpression) -> Option<(i32, Option<Arc<str>>)> {
        match &expression.kind {
            SemanticExpressionKind::Local {
                id, preferred_name, ..
            } => Some((*id, preferred_name.clone())),
            _ => None,
        }
    }

    fn find_assign_value(
        method: &SemanticMethod,
        stmt_ptr: usize,
    ) -> Option<Arc<SemanticExpression>> {
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if statement as *const SemanticStatement as usize == stmt_ptr
                    && let SemanticStatementKind::Assign { value, .. } = &statement.kind
                {
                    return Some(value.clone());
                }
            }
        }
        None
    }

    fn int32(evidence: &EvidenceSet) -> TypeConstraint {
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        }
    }

    fn int_constant(value: i32, evidence: &EvidenceSet) -> SemanticExpression {
        SemanticExpression::constant(
            ConstValue::I32(value),
            Self::int32(evidence),
            evidence.clone(),
        )
    }

    fn const_long(expression: &SemanticExpression) -> Option<i64> {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => Self::try_long_value(value),
            _ => None,
        }
    }

    fn try_long_value(value: &ConstValue) -> Option<i64> {
        match value {
            ConstValue::I32(v) => Some(i64::from(*v)),
            ConstValue::I64(v) => Some(*v),
            ConstValue::U32(v) => Some(i64::from(*v)),
            // 位移是无符号写的，负数按补码折回来。
            ConstValue::U64(v) => Some(*v as i64),
            _ => None,
        }
    }

    fn substitute_statement(
        statement: &SemanticStatement,
        cursor: &Cursor,
        reads: &HashMap<i32, WideRead>,
        fields: &dyn IInstanceFieldLookup,
        failed: &Cell<bool>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: Arc::new(Self::substitute_expr(target, cursor, reads, fields, failed)),
                    value: Arc::new(Self::substitute_expr(value, cursor, reads, fields, failed)),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Expression { value } => SemanticStatement::new(
                SemanticStatementKind::Expression {
                    value: Arc::new(Self::substitute_expr(value, cursor, reads, fields, failed)),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement::new(
                SemanticStatementKind::Return {
                    value: Some(Arc::new(Self::substitute_expr(
                        value, cursor, reads, fields, failed,
                    ))),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Return { value: None } => statement.clone(),
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement::new(
                SemanticStatementKind::Throw {
                    value: Arc::new(Self::substitute_expr(value, cursor, reads, fields, failed)),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement::new(
                SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Self::substitute_many(arguments, cursor, reads, fields, failed),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement::new(
                SemanticStatementKind::ConditionalBranch {
                    condition: Arc::new(Self::substitute_expr(
                        condition, cursor, reads, fields, failed,
                    )),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                statement.evidence.clone(),
            ),
            _ => statement.clone(),
        }
    }

    fn substitute_expr(
        expression: &SemanticExpression,
        cursor: &Cursor,
        reads: &HashMap<i32, WideRead>,
        fields: &dyn IInstanceFieldLookup,
        failed: &Cell<bool>,
    ) -> SemanticExpression {
        // 宽读结果的第 n 个相邻字段。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && let Some((part_id, _)) = Self::as_local(&arguments[0])
            && let Some(wide) = reads.get(&part_id)
        {
            let slot = &arguments[1];
            // 取 lane 的宽度已知时按字节算：第 k 条 lane 是读起点往后 k 个 lane 宽的那几个字节，落在打头字段里面就是它的分量
            // （TrackTerrainLine.UpdateMesh：`ldr q` 从 a[i].point 起读，4 字节的第 1 条 lane 是 point.y，不是下一个字段 normal）。
            let lane_width = if *access_width > 0 {
                *access_width
            } else {
                Self::scalar_width(&expression.ty).unwrap_or(0)
            };
            if let Some(lane) = Self::const_long(slot)
                && lane >= 0
                && wide.offset >= 0
                && lane_width > 0
            {
                let receiver = SemanticExpression::new(
                    SemanticExpressionKind::ArrayElement {
                        array: Arc::new(cursor.array.clone()),
                        index: Arc::new(wide.index.clone()),
                        second: None,
                        extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                    },
                    cursor.element_type.clone(),
                    expression.evidence.clone(),
                );
                if let Some(leaf) = InstanceOffsetFields::resolve(
                    &cursor.element,
                    wide.offset + lane * i64::from(lane_width),
                    &receiver,
                    fields,
                    None,
                    &expression.evidence,
                    None,
                ) && Self::scalar_width(&leaf.ty) == Some(lane_width)
                {
                    return leaf;
                }
            }

            // 第 0 片就是打头字段本身（FindAdjacentInstanceField 的「相邻」不含自己，问 0 只会落空）。
            let Some(delta) = Self::const_long(slot) else {
                failed.set(true);
                return expression.clone();
            };
            let adjacent = if delta == 0 {
                Some(wide.head.clone())
            } else if let Ok(delta_i32) = i32::try_from(delta) {
                fields.find_adjacent_instance_field(
                    &cursor.element,
                    &wide.head.key.name,
                    delta_i32,
                    None,
                )
            } else {
                None
            };
            let Some(adjacent) = adjacent else {
                failed.set(true);
                return expression.clone();
            };
            return Self::element_field(cursor, &wide.index, &adjacent, &expression.evidence);
        }

        // 裸用宽读结果取的就是打头那个字段。读得比它宽时把读宽与起点记进证据（`WideAccessEvidence`，和降层同一口径）：
        // `ldr x1, [cursor]` 读 8 字节的 DesignReward { int count; BombType type; }，传给 DesignReward 形参的是整颗、
        // 同宽写进别处时抄的是两个字段；只剩首字段 count 的话后一个字段悄悄丢了。
        if let Some((local_id, _)) = Self::as_local(expression)
            && let Some(head) = reads.get(&local_id)
        {
            // 读从元素起点开始、读宽覆盖整颗元素、且局部本身已定型为整颗元素值类型（如 DesignReward）：
            // 直接写成整颗数组元素 `array[i]`，绝不退化成只取首字段 `array[i].count` 丢弃其余字段。
            if head.offset == 0
                && (head.width == 0 || head.width >= cursor.stride)
                && matches!(&expression.ty, TypeConstraint::ManagedValue { ty: local_value, .. } if TypeKey::same_definition(local_value, &cursor.element))
            {
                return SemanticExpression::new(
                    SemanticExpressionKind::ArrayElement {
                        array: Arc::new(cursor.array.clone()),
                        index: Arc::new(head.index.clone()),
                        second: None,
                        extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                    },
                    cursor.element_type.clone(),
                    expression.evidence.clone(),
                );
            }

            let read = Self::element_field(cursor, &head.index, &head.head, &expression.evidence);
            if head.offset >= 0 && head.width > Self::field_width(&head.head.ty).unwrap_or(i32::MAX)
            {
                let tagged = WideAccessEvidence::tag(&read.evidence, head.width, head.offset);
                return SemanticExpression {
                    kind: read.kind.clone(),
                    ty: read.ty.clone(),
                    evidence: tagged,
                };
            }
            return read;
        }

        // 嵌在式子里、宽度正好是一个（可嵌套的）字段的读（`t.normal.z = ldr s, [x9, #8]`）：直接换成那个元素字段。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && *access_width > 0
            && let Some(current) = &cursor.index
            && let Some(at) = Self::within(arguments, cursor)
        {
            let receiver = SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: Arc::new(cursor.array.clone()),
                    index: Arc::new(Self::shifted(current, at.0)),
                    second: None,
                    extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                },
                cursor.element_type.clone(),
                expression.evidence.clone(),
            );
            if let Some(resolved) = InstanceOffsetFields::resolve(
                &cursor.element,
                at.1,
                &receiver,
                fields,
                None,
                &expression.evidence,
                None,
            ) && Self::scalar_width(&resolved.ty) == Some(*access_width)
            {
                return resolved;
            }
        }

        match &expression.kind {
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver.as_ref().map(|r| {
                        Arc::new(Self::substitute_expr(r, cursor, reads, fields, failed))
                    }),
                    is_static: *is_static,
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(Self::substitute_expr(left, cursor, reads, fields, failed)),
                    right: Arc::new(Self::substitute_expr(right, cursor, reads, fields, failed)),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Unary { operator, operand } => SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Arc::new(Self::substitute_expr(
                        operand,
                        cursor,
                        reads,
                        fields,
                        failed,
                    )),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Call {
                method,
                display_name,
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
            } => SemanticExpression::new(
                SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver.as_ref().map(|r| {
                        Arc::new(Self::substitute_expr(r, cursor, reads, fields, failed))
                    }),
                    arguments: Self::substitute_many(arguments, cursor, reads, fields, failed),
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
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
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
            } => SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Self::substitute_many(arguments, cursor, reads, fields, failed),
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
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => SemanticExpression::new(
                SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Self::substitute_many(arguments, cursor, reads, fields, failed),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::NewArray {
                element_type,
                length,
                extra_lengths,
                elements,
                raw_byte_elements,
            } => SemanticExpression::new(
                SemanticExpressionKind::NewArray {
                    element_type: element_type.clone(),
                    length: Arc::new(Self::substitute_expr(
                        length,
                        cursor,
                        reads,
                        fields,
                        failed,
                    )),
                    extra_lengths: Self::substitute_many(
                        extra_lengths,
                        cursor,
                        reads,
                        fields,
                        failed,
                    ),
                    elements: Self::substitute_many(elements, cursor, reads, fields, failed),
                    raw_byte_elements: raw_byte_elements.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: Arc::new(Self::substitute_expr(array, cursor, reads, fields, failed)),
                    index: Arc::new(Self::substitute_expr(index, cursor, reads, fields, failed)),
                    second: second.as_ref().map(|s| {
                        Arc::new(Self::substitute_expr(s, cursor, reads, fields, failed))
                    }),
                    extra_indices: extra_indices.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Await { expression: inner } => SemanticExpression::new(
                SemanticExpressionKind::Await {
                    expression: Arc::new(Self::substitute_expr(
                        inner,
                        cursor,
                        reads,
                        fields,
                        failed,
                    )),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Lambda { .. }
                if expression.body_statements().iter().any(|stmt| {
                    SemanticExpressionWalk::all_statement(stmt).iter().any(|inner| {
                        matches!(&inner.kind, SemanticExpressionKind::Local { id, .. } if *id == cursor.id || reads.contains_key(id))
                    })
                }) =>
            {
                // lambda 体是语句，这里不往里改；提到了就整段不折。
                failed.set(true);
                expression.clone()
            }
            _ => expression.clone(),
        }
    }

    fn substitute_many(
        expressions: &[SemanticExpression],
        cursor: &Cursor,
        reads: &HashMap<i32, WideRead>,
        fields: &dyn IInstanceFieldLookup,
        failed: &Cell<bool>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::new());
        }
        Arc::from(
            expressions
                .iter()
                .map(|e| Self::substitute_expr(e, cursor, reads, fields, failed))
                .collect::<Vec<_>>(),
        )
    }

    fn element_field(
        cursor: &Cursor,
        index: &SemanticExpression,
        binding: &InstanceFieldBinding,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: binding.key.clone(),
                receiver: Some(Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::ArrayElement {
                        array: Arc::new(cursor.array.clone()),
                        index: Arc::new(index.clone()),
                        second: None,
                        extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                    },
                    cursor.element_type.clone(),
                    evidence.clone(),
                ))),
                is_static: false,
            },
            binding.ty.clone(),
            evidence.clone(),
        )
    }

    fn field_width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Enum { underlying, .. } => Self::scalar_width(underlying),
            _ => Self::scalar_width(ty),
        }
    }

    fn scalar_width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Float { width, .. } if *width > 0 => Some(width / 8),
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } if *width > 0 && width % 8 == 0 => {
                Some(width / 8)
            }
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            _ => None,
        }
    }

    /// 一颗通用寄存器装得下的值类型元素：<c>p = arr + 32; v = ldr x, [p], #stride</c>。
    /// 没有旁边的 <c>i++</c> 时，游标自己就是下标（起点 0，每轮 +1）。
    /// <c>v &gt;&gt; 32</c> 是偏移 4 的字段，<c>cmp w</c> 比的是偏移 0 的字段。
    /// 步长不是元素宽、或者高半对不上字段，就整段不动。
    fn fold_packed_register(
        method: &SemanticMethod,
        cursor: &Cursor,
        fields: &dyn IInstanceFieldLookup,
    ) -> Option<SemanticMethod> {
        if !matches!(cursor.stride, 4 | 8)
            || cursor.base_offset != i64::from(ManagedArrayType::VECTOR_OFFSET)
            || fields.is_value_type(&cursor.element, None) != Some(true)
            || Self::index(method, cursor).is_some()
            || !Self::cursor_is_only_init_step_and_loads(
                method,
                cursor,
                &SemanticDefinitions::collect(method),
            )
        {
            return None;
        }

        let definitions = SemanticDefinitions::collect(method);
        let loads = Self::packed_loads(method, cursor, &definitions);
        if loads.is_empty()
            || loads
                .keys()
                .any(|id| !Self::has_interior_field_shift(method, *id, cursor, fields))
        {
            return None;
        }

        let failed = Cell::new(false);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next: SemanticStatement;
                if Self::is_cursor_init(statement, cursor) {
                    next = SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(Self::index_local(cursor, &statement.evidence)),
                            value: Arc::new(Self::int_constant(0, &statement.evidence)),
                        },
                        statement.evidence.clone(),
                    );
                    changed = true;
                } else if Self::is_step(statement, cursor.id, i64::from(cursor.stride), None) {
                    let evidence = statement.evidence.clone();
                    next = SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(Self::index_local(cursor, &evidence)),
                            value: Arc::new(SemanticExpression::new(
                                SemanticExpressionKind::Binary {
                                    operator: Arc::from("+"),
                                    left: Arc::new(Self::index_local(cursor, &evidence)),
                                    right: Arc::new(Self::int_constant(1, &evidence)),
                                },
                                Self::int32(&evidence),
                                evidence.clone(),
                            )),
                        },
                        evidence,
                    );
                    changed = true;
                } else if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let Some((target_id, _)) = Self::as_local(target)
                    && loads.contains_key(&target_id)
                    && Self::is_whole_element_load(value, cursor, &definitions)
                {
                    let mut new_target = (**target).clone();
                    new_target.ty = cursor.element_type.clone();
                    next = SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(new_target),
                            value: Arc::new(SemanticExpression::new(
                                SemanticExpressionKind::ArrayElement {
                                    array: Arc::new(cursor.array.clone()),
                                    index: Arc::new(Self::index_local(cursor, &statement.evidence)),
                                    second: None,
                                    extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                                },
                                cursor.element_type.clone(),
                                statement.evidence.clone(),
                            )),
                        },
                        statement.evidence.clone(),
                    );
                    changed = true;
                } else {
                    next =
                        Self::rewrite_packed_statement(statement, cursor, &loads, fields, &failed);
                    if failed.get() {
                        return None;
                    }
                    if next != *statement {
                        changed = true;
                    }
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

        if rewritten.is_empty() {
            return None;
        }

        let live = SemanticReachability::keep_reachable(method, &rewritten);
        let live = Self::split_mismatched_field_locals(&live);
        Some(Self::promote_float_zeros(&live))
    }

    /// 同一局部在一条臂上是 <c>item.StatValue</c>，在另一条臂上是倒计时。
    /// 把字段那次定义拆成新局部，避免浮点类型盖住整颗局部，把递减和返回一起挤掉。
    fn split_mismatched_field_locals(method: &SemanticMethod) -> SemanticMethod {
        let mut definitions: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let Some((target_id, _)) = Self::as_local(target) else {
                    continue;
                };
                definitions
                    .entry(target_id)
                    .or_default()
                    .push((**value).clone());
            }
        }

        let mut next_id = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|e| match &e.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;

        let mut changed = false;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut splits: Vec<(i32, i32, SemanticExpression)> = Vec::new();
        for block in &method.blocks {
            let mut redirect: HashMap<i32, SemanticExpression> = HashMap::new();
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut block_changed = false;
            for statement in block.statements.iter() {
                let mut current = Self::substitute_locals_statement(statement, &redirect);
                let split_fresh: Option<SemanticExpression> = (|| {
                    let SemanticStatementKind::Assign { target, value } = &current.kind else {
                        return None;
                    };
                    let (target_id, _) = Self::as_local(target)?;
                    let SemanticExpressionKind::Field { .. } = &value.kind else {
                        return None;
                    };
                    let values = definitions.get(&target_id)?;
                    if !values.iter().any(|v| {
                        !matches!(&v.kind, SemanticExpressionKind::Field { .. })
                            || !Self::type_matches(&v.ty, &value.ty)
                    }) {
                        return None;
                    }
                    // 不沿用 x8 这个寄存器名：帧恢复会把名叫 x8 的局部当成 sret。
                    let fresh = SemanticExpression::local(
                        next_id,
                        None,
                        value.ty.clone(),
                        current.evidence.clone(),
                    );
                    next_id += 1;
                    Some((target_id, fresh))
                })()
                .map(|(target_id, fresh)| {
                    redirect.insert(target_id, fresh.clone());
                    splits.push((block.id, target_id, fresh.clone()));
                    current = SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(fresh.clone()),
                            value: match &current.kind {
                                SemanticStatementKind::Assign { value, .. } => value.clone(),
                                _ => unreachable!(),
                            },
                        },
                        current.evidence.clone(),
                    );
                    block_changed = true;
                    fresh
                });
                let _ = split_fresh;
                if split_fresh.is_none()
                    && let SemanticStatementKind::Assign { target, .. } = &current.kind
                    && let Some((written_id, _)) = Self::as_local(target)
                {
                    redirect.remove(&written_id);
                }

                if current != *statement {
                    block_changed = true;
                }
                statements.push(current);
            }

            if block_changed {
                changed = true;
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

        if !splits.is_empty() {
            Self::propagate_split_uses(method, &mut rewritten, &splits);
            changed = true;
        }

        if changed {
            SemanticReachability::keep_reachable(method, &rewritten)
        } else {
            method.clone()
        }
    }

    /// 定义在这一块，读取在只有这一条前驱的后继里（直线块被拆开时）。
    /// 后继若还有别的入口，或者自己又给旧局部赋值，就停。
    fn propagate_split_uses(
        method: &SemanticMethod,
        rewritten: &mut IndexMap<i32, SemanticBlock>,
        splits: &[(i32, i32, SemanticExpression)],
    ) {
        let mut blocks: HashMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        for (id, block) in rewritten.iter() {
            blocks.insert(*id, block.clone());
        }

        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in blocks.values() {
            for successor in Self::cfg_successors(block) {
                predecessors.entry(successor).or_default().push(block.id);
            }
        }

        for (origin, old, fresh) in splits {
            let mut dominated: HashSet<i32> = HashSet::new();
            dominated.insert(*origin);
            let Some(origin_block) = blocks.get(origin) else {
                continue;
            };
            let mut queue: VecDeque<i32> = Self::cfg_successors(origin_block).into_iter().collect();
            while let Some(id) = queue.pop_front() {
                if !dominated.insert(id) {
                    continue;
                }
                let Some(block) = blocks.get(&id).cloned() else {
                    continue;
                };
                if predecessors
                    .get(&id)
                    .is_some_and(|incoming| incoming.iter().any(|p| !dominated.contains(p)))
                {
                    dominated.remove(&id);
                    continue;
                }

                let redirect: HashMap<i32, SemanticExpression> =
                    HashMap::from([(*old, fresh.clone())]);
                let mut statements: Vec<SemanticStatement> = Vec::new();
                let mut stop = false;
                let mut changed = false;
                for statement in block.statements.iter() {
                    if stop {
                        statements.push(statement.clone());
                        continue;
                    }
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && Self::as_local(target).is_some_and(|l| l.0 == *old)
                    {
                        stop = true;
                        statements.push(statement.clone());
                        continue;
                    }
                    let next = Self::substitute_locals_statement(statement, &redirect);
                    if next != *statement {
                        changed = true;
                    }
                    statements.push(next);
                }

                if changed {
                    let updated = SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    );
                    rewritten.insert(block.id, updated.clone());
                    blocks.insert(block.id, updated);
                }

                if !stop && let Some(current_block) = blocks.get(&id) {
                    for successor in Self::cfg_successors(current_block) {
                        queue.push_back(successor);
                    }
                }
            }
        }
    }

    fn cfg_successors(block: &SemanticBlock) -> Vec<i32> {
        let mut result = Vec::new();
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Branch { target_block } => {
                    result.push(*target_block);
                }
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    result.push(*true_block);
                    result.push(*false_block);
                }
                _ => {}
            }
        }
        result.extend(block.exception_successors.iter().copied());
        result
    }

    /// 返回寄存器上的 <c>movi d0, #0</c> 和浮点字段汇进同一局部。
    /// 其余定义都是整数 0 时，那些 0 就是 <c>0f</c> / <c>0d</c>，不是长整数。
    fn promote_float_zeros(method: &SemanticMethod) -> SemanticMethod {
        let mut groups: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let Some((target_id, _)) = Self::as_local(target) else {
                    continue;
                };
                groups.entry(target_id).or_default().push((**value).clone());
            }
        }

        let mut float_type: HashMap<i32, TypeConstraint> = HashMap::new();
        for (id, values) in &groups {
            let mut found: Option<TypeConstraint> = None;
            let mut ok = true;
            for value in values {
                if let TypeConstraint::Float { width, .. } = &value.ty {
                    let real = value.ty.clone();
                    found = match &found {
                        None => Some(real),
                        Some(prev) => {
                            if let TypeConstraint::Float {
                                width: prev_width, ..
                            } = prev
                                && prev_width == width
                            {
                                Some(real)
                            } else {
                                None
                            }
                        }
                    };
                    if found.is_none() {
                        ok = false;
                        break;
                    }
                } else if !Self::is_integer_zero(value) {
                    ok = false;
                    break;
                }
            }
            if ok && let Some(chosen) = found {
                float_type.insert(*id, chosen);
            }
        }

        if float_type.is_empty() {
            return method.clone();
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::promote_float_zero(statement, &float_type);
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

        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    fn promote_float_zero(
        statement: &SemanticStatement,
        float_type: &HashMap<i32, TypeConstraint>,
    ) -> SemanticStatement {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return statement.clone();
        };
        let Some((target_id, _)) = Self::as_local(target) else {
            return statement.clone();
        };
        let Some(real) = float_type.get(&target_id) else {
            return statement.clone();
        };
        let new_value = if Self::is_integer_zero(value) {
            let width = match real {
                TypeConstraint::Float { width, .. } => *width,
                _ => 0,
            };
            SemanticExpression::constant(
                if width <= 32 {
                    ConstValue::F32(0.0)
                } else {
                    ConstValue::F64(0.0)
                },
                real.clone(),
                value.evidence.clone(),
            )
        } else {
            (**value).clone()
        };
        let mut new_target = (**target).clone();
        new_target.ty = real.clone();
        SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: Arc::new(new_target),
                value: Arc::new(new_value),
            },
            statement.evidence.clone(),
        )
    }

    fn is_integer_zero(value: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(value).is_some_and(|n| n == 0)
    }

    fn type_matches(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        (matches!(left, TypeConstraint::Float { width: a, .. } if matches!(right, TypeConstraint::Float { width: b, .. } if a == b)))
            || (matches!(left, TypeConstraint::Integer { width: a, .. } if matches!(right, TypeConstraint::Integer { width: b, .. } if a == b)))
            || (matches!(left, TypeConstraint::ManagedValue { ty: a, .. } if matches!(right, TypeConstraint::ManagedValue { ty: b, .. } if TypeKey::same_definition(a, b))))
    }

    fn substitute_locals_statement(
        statement: &SemanticStatement,
        redirect: &HashMap<i32, SemanticExpression>,
    ) -> SemanticStatement {
        if redirect.is_empty() {
            return statement.clone();
        }
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Arc::new(Self::substitute_locals_expr(value, redirect)),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Expression { value } => SemanticStatement::new(
                SemanticStatementKind::Expression {
                    value: Arc::new(Self::substitute_locals_expr(value, redirect)),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement::new(
                SemanticStatementKind::Return {
                    value: Some(Arc::new(Self::substitute_locals_expr(value, redirect))),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Return { value: None } => statement.clone(),
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement::new(
                SemanticStatementKind::ConditionalBranch {
                    condition: Arc::new(Self::substitute_locals_expr(condition, redirect)),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                statement.evidence.clone(),
            ),
            _ => statement.clone(),
        }
    }

    fn substitute_locals_expr(
        expression: &SemanticExpression,
        redirect: &HashMap<i32, SemanticExpression>,
    ) -> SemanticExpression {
        if let Some((local_id, _)) = Self::as_local(expression)
            && let Some(fresh) = redirect.get(&local_id)
        {
            return fresh.clone();
        }

        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(Self::substitute_locals_expr(left, redirect)),
                    right: Arc::new(Self::substitute_locals_expr(right, redirect)),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Unary { operator, operand } => SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Arc::new(Self::substitute_locals_expr(operand, redirect)),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|r| Arc::new(Self::substitute_locals_expr(r, redirect))),
                    is_static: *is_static,
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Call {
                method,
                display_name,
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
            } => SemanticExpression::new(
                SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|r| Arc::new(Self::substitute_locals_expr(r, redirect))),
                    arguments: Self::substitute_locals_many(arguments, redirect),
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
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: Arc::new(Self::substitute_locals_expr(array, redirect)),
                    index: Arc::new(Self::substitute_locals_expr(index, redirect)),
                    second: second
                        .as_ref()
                        .map(|s| Arc::new(Self::substitute_locals_expr(s, redirect))),
                    extra_indices: extra_indices.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            _ => expression.clone(),
        }
    }

    fn substitute_locals_many(
        expressions: &[SemanticExpression],
        redirect: &HashMap<i32, SemanticExpression>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() || redirect.is_empty() {
            return Arc::from(expressions.to_vec());
        }
        Arc::from(
            expressions
                .iter()
                .map(|e| Self::substitute_locals_expr(e, redirect))
                .collect::<Vec<_>>(),
        )
    }

    fn packed_loads(
        method: &SemanticMethod,
        cursor: &Cursor,
        definitions: &Definitions,
    ) -> HashMap<i32, PackedLoad> {
        let mut loads: HashMap<i32, PackedLoad> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let Some((target_id, target_name)) = Self::as_local(target) else {
                    continue;
                };
                if target_id != cursor.id && Self::is_whole_element_load(value, cursor, definitions)
                {
                    loads.insert(
                        target_id,
                        PackedLoad {
                            id: target_id,
                            name: target_name,
                        },
                    );
                }
            }
        }
        loads
    }

    fn is_whole_element_load(
        value: &SemanticExpression,
        cursor: &Cursor,
        definitions: &Definitions,
    ) -> bool {
        if let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second: None,
            ..
        } = &value.kind
            && Self::same_cursor_array(array, &cursor.array, definitions)
            && Self::is_cursor_element_index(index, cursor)
        {
            return true;
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") {
            return false;
        }
        if arguments.len() == 1 {
            return Self::as_local(&arguments[0]).is_some_and(|l| l.0 == cursor.id);
        }
        Self::within(arguments, cursor).is_some_and(|at| at.0 == 0 && at.1 == 0)
    }

    /// <c>arr[(p - 头) / stride]</c>。头为 0 时没有减法。
    fn is_cursor_element_index(index: &SemanticExpression, cursor: &Cursor) -> bool {
        let mut current = index.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if !matches!(
                operator.as_ref(),
                "truncate" | "cast" | "int_convert" | "uint_convert"
            ) {
                break;
            }
            current = (**operand).clone();
        }

        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return false;
        };
        if operator.as_ref() != "/" || !Self::is_exact_constant(right, i64::from(cursor.stride)) {
            return false;
        }

        if cursor.base_offset == 0 {
            return Self::as_local(left).is_some_and(|l| l.0 == cursor.id);
        }

        matches!(&left.kind, SemanticExpressionKind::Binary { operator, left: inner_left, right: origin } if operator.as_ref() == "-"
            && Self::as_local(inner_left).is_some_and(|l| l.0 == cursor.id)
            && Self::is_exact_constant(origin, cursor.base_offset))
    }

    fn is_exact_constant(expression: &SemanticExpression, expected: i64) -> bool {
        Self::const_long(expression).is_some_and(|value| value == expected)
    }

    fn same_cursor_array(
        left: &SemanticExpression,
        right: &SemanticExpression,
        definitions: &Definitions,
    ) -> bool {
        let left = Self::dereference_copy(left, definitions);
        let right = Self::dereference_copy(right, definitions);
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
                    is_static: sa,
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    is_static: sb,
                },
            ) => {
                ka.name == kb.name
                    && sa == sb
                    && Self::same_array_receiver(ra.as_deref(), rb.as_deref())
            }
            _ => false,
        }
    }

    /// 局部只是 <c>arr = this.items</c> 时，和字段上的那颗数组是同一份。
    fn dereference_copy(
        expression: &SemanticExpression,
        definitions: &Definitions,
    ) -> SemanticExpression {
        if let Some((id, _)) = Self::as_local(expression)
            && let Some(defined) = definitions.get(&id)
        {
            (**defined).clone()
        } else {
            expression.clone()
        }
    }

    fn same_array_receiver(
        left: Option<&SemanticExpression>,
        right: Option<&SemanticExpression>,
    ) -> bool {
        match (left, right) {
            (None, None) => true,
            (Some(a), Some(b)) => match (&a.kind, &b.kind) {
                (
                    SemanticExpressionKind::Local { id: x, .. },
                    SemanticExpressionKind::Local { id: y, .. },
                ) => x == y,
                (
                    SemanticExpressionKind::Parameter { index: x, .. },
                    SemanticExpressionKind::Parameter { index: y, .. },
                ) => x == y,
                _ => false,
            },
            _ => false,
        }
    }

    fn cursor_is_only_init_step_and_loads(
        method: &SemanticMethod,
        cursor: &Cursor,
        definitions: &Definitions,
    ) -> bool {
        let mut init = false;
        let mut step = false;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if Self::is_cursor_init(statement, cursor) {
                    init = true;
                    continue;
                }
                if Self::is_step(statement, cursor.id, i64::from(cursor.stride), None) {
                    step = true;
                    continue;
                }
                if Self::mentions_statement(statement, cursor.id)
                    && let SemanticStatementKind::Assign { value, .. } = &statement.kind
                    && Self::is_whole_element_load(value, cursor, definitions)
                {
                    continue;
                }
                if Self::mentions_statement(statement, cursor.id) {
                    return false;
                }
            }
        }
        init && step
    }

    fn is_cursor_init(statement: &SemanticStatement, cursor: &Cursor) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        let Some((target_id, _)) = Self::as_local(target) else {
            return false;
        };
        if target_id != cursor.id {
            return false;
        }
        let Some((first, second)) = Self::cursor_operands(value) else {
            return false;
        };
        let Some((array, offset)) = Self::base(&first, &second) else {
            return false;
        };
        if offset != cursor.base_offset {
            return false;
        }
        match (&array.kind, &cursor.array.kind) {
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
                    is_static: sa,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    is_static: sb,
                    ..
                },
            ) => ka.name == kb.name && sa == sb,
            _ => false,
        }
    }

    fn has_interior_field_shift(
        method: &SemanticMethod,
        loaded: i32,
        cursor: &Cursor,
        fields: &dyn IInstanceFieldLookup,
    ) -> bool {
        method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|e| Self::shifted_field(e, loaded, cursor, fields).is_some())
            })
        })
    }

    fn shifted_field(
        expression: &SemanticExpression,
        loaded: i32,
        cursor: &Cursor,
        fields: &dyn IInstanceFieldLookup,
    ) -> Option<InstanceFieldBinding> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(
            operator.as_ref(),
            ">>u" | ">>" | "lsr" | "ushr" | "logical_shift_right"
        ) || !Self::as_local(left).is_some_and(|l| l.0 == loaded)
        {
            return None;
        }
        let bits = SemanticConstants::try_int64(right)?;
        if bits <= 0 || bits % 8 != 0 || bits >= i64::from(cursor.stride) * 8 {
            return None;
        }
        fields.find_instance_field(&cursor.element, bits / 8, None)
    }

    fn rewrite_packed_statement(
        statement: &SemanticStatement,
        cursor: &Cursor,
        loads: &HashMap<i32, PackedLoad>,
        fields: &dyn IInstanceFieldLookup,
        failed: &Cell<bool>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::rewrite_packed_assign(statement, target, value, cursor, loads, fields, failed)
            }
            SemanticStatementKind::Expression { value } => SemanticStatement::new(
                SemanticStatementKind::Expression {
                    value: Arc::new(Self::rewrite_packed_expr(
                        value, cursor, loads, fields, failed,
                    )),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement::new(
                SemanticStatementKind::Return {
                    value: Some(Arc::new(Self::rewrite_packed_expr(
                        value, cursor, loads, fields, failed,
                    ))),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Return { value: None } => statement.clone(),
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement::new(
                SemanticStatementKind::Throw {
                    value: Arc::new(Self::rewrite_packed_expr(
                        value, cursor, loads, fields, failed,
                    )),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement::new(
                SemanticStatementKind::ConditionalBranch {
                    condition: Arc::new(Self::rewrite_packed_expr(
                        condition, cursor, loads, fields, failed,
                    )),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement::new(
                SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Self::rewrite_packed_many(arguments, cursor, loads, fields, failed),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                statement.evidence.clone(),
            ),
            _ => statement.clone(),
        }
    }

    fn rewrite_packed_assign(
        statement: &SemanticStatement,
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        cursor: &Cursor,
        loads: &HashMap<i32, PackedLoad>,
        fields: &dyn IInstanceFieldLookup,
        failed: &Cell<bool>,
    ) -> SemanticStatement {
        let original_value = (**value).clone();
        let new_value = Self::rewrite_packed_expr(value, cursor, loads, fields, failed);
        let mut new_target = Self::rewrite_packed_expr(target, cursor, loads, fields, failed);
        if new_value != original_value
            && let Some(_) = Self::as_local(&new_target)
            && matches!(new_value.kind, SemanticExpressionKind::Field { .. })
        {
            new_target.ty = new_value.ty.clone();
        }
        SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: Arc::new(new_target),
                value: Arc::new(new_value),
            },
            statement.evidence.clone(),
        )
    }

    fn rewrite_packed_expr(
        expression: &SemanticExpression,
        cursor: &Cursor,
        loads: &HashMap<i32, PackedLoad>,
        fields: &dyn IInstanceFieldLookup,
        failed: &Cell<bool>,
    ) -> SemanticExpression {
        if let Some((local_id, _)) = Self::as_local(expression)
            && loads.contains_key(&local_id)
        {
            failed.set(true);
            return expression.clone();
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        {
            if let Some((shifted_id, _)) = Self::as_local(left)
                && let Some(load) = loads.get(&shifted_id)
                && let Some(shifted_field) =
                    Self::shifted_field(expression, shifted_id, cursor, fields)
            {
                return Self::packed_field(load, cursor, &shifted_field, &expression.evidence);
            }

            if matches!(
                operator.as_ref(),
                "==" | "!=" | "<" | "<=" | ">" | ">=" | "compare"
            ) {
                let (packed, other, on_left) = Self::packed_side(left, right, loads);
                if let Some(packed) = packed
                    && let Some(head) = fields.find_instance_field(&cursor.element, 0, None)
                    && Self::is_low_half(&other, &head, fields)
                {
                    let field = Arc::new(Self::packed_field(
                        &packed,
                        cursor,
                        &head,
                        &expression.evidence,
                    ));
                    let rewritten_other = Arc::new(Self::rewrite_packed_expr(
                        &other, cursor, loads, fields, failed,
                    ));
                    return SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: if on_left {
                                field.clone()
                            } else {
                                rewritten_other.clone()
                            },
                            right: if on_left { rewritten_other } else { field },
                        },
                        expression.ty.clone(),
                        expression.evidence.clone(),
                    );
                }
            }

            return SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(Self::rewrite_packed_expr(
                        left, cursor, loads, fields, failed,
                    )),
                    right: Arc::new(Self::rewrite_packed_expr(
                        right, cursor, loads, fields, failed,
                    )),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            );
        }

        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && operator.as_ref() == "truncate"
            && let Some((truncated_id, _)) = Self::as_local(operand)
            && let Some(truncated_load) = loads.get(&truncated_id)
            && let TypeConstraint::Integer { width, .. } = &expression.ty
            && let Some(low) = fields.find_instance_field(&cursor.element, 0, None)
            && Self::truncate_matches(&low, *width, fields)
        {
            return Self::packed_field(truncated_load, cursor, &low, &expression.evidence);
        }

        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } => SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Arc::new(Self::rewrite_packed_expr(
                        operand, cursor, loads, fields, failed,
                    )),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver.as_ref().map(|r| {
                        Arc::new(Self::rewrite_packed_expr(r, cursor, loads, fields, failed))
                    }),
                    is_static: *is_static,
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Call {
                method,
                display_name,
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
            } => SemanticExpression::new(
                SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver.as_ref().map(|r| {
                        Arc::new(Self::rewrite_packed_expr(r, cursor, loads, fields, failed))
                    }),
                    arguments: Self::rewrite_packed_many(arguments, cursor, loads, fields, failed),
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
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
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
            } => SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Self::rewrite_packed_many(arguments, cursor, loads, fields, failed),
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
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: Arc::new(Self::rewrite_packed_expr(
                        array, cursor, loads, fields, failed,
                    )),
                    index: Arc::new(Self::rewrite_packed_expr(
                        index, cursor, loads, fields, failed,
                    )),
                    second: second.as_ref().map(|s| {
                        Arc::new(Self::rewrite_packed_expr(s, cursor, loads, fields, failed))
                    }),
                    extra_indices: extra_indices.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            _ => Self::mentioning_packed(expression, loads, failed),
        }
    }

    /// 没往下走的节点里若还点名打包值，就不能把游标删成下标。
    fn mentioning_packed(
        expression: &SemanticExpression,
        loads: &HashMap<i32, PackedLoad>,
        failed: &Cell<bool>,
    ) -> SemanticExpression {
        let arc = Arc::new(expression.clone());
        if SemanticExpressionWalk::all(Some(&arc))
            .iter()
            .any(|inner| matches!(&inner.kind, SemanticExpressionKind::Local { id, .. } if loads.contains_key(id)))
        {
            failed.set(true);
        }
        expression.clone()
    }

    fn rewrite_packed_many(
        expressions: &[SemanticExpression],
        cursor: &Cursor,
        loads: &HashMap<i32, PackedLoad>,
        fields: &dyn IInstanceFieldLookup,
        failed: &Cell<bool>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::new());
        }
        Arc::from(
            expressions
                .iter()
                .map(|e| Self::rewrite_packed_expr(e, cursor, loads, fields, failed))
                .collect::<Vec<_>>(),
        )
    }

    fn packed_side(
        left: &SemanticExpression,
        right: &SemanticExpression,
        loads: &HashMap<i32, PackedLoad>,
    ) -> (Option<PackedLoad>, SemanticExpression, bool) {
        if let Some((left_id, _)) = Self::as_local(left)
            && let Some(left_load) = loads.get(&left_id)
        {
            return (Some(left_load.clone()), right.clone(), true);
        }
        if let Some((right_id, _)) = Self::as_local(right)
            && let Some(right_load) = loads.get(&right_id)
        {
            return (Some(right_load.clone()), left.clone(), false);
        }
        (None, left.clone(), false)
    }

    fn is_low_half(
        other: &SemanticExpression,
        head: &InstanceFieldBinding,
        fields: &dyn IInstanceFieldLookup,
    ) -> bool {
        let mut head_bits = Self::field_bits(&head.ty);
        if let TypeConstraint::ManagedValue { ty: head_key, .. } = &head.ty {
            let Some(size) = fields.unboxed_instance_size(head_key, None) else {
                return false;
            };
            if !(1..=4).contains(&size) {
                return false;
            }
            head_bits = size * 8;
        }

        if !matches!(head_bits, 8 | 16 | 32) {
            return false;
        }

        if let TypeConstraint::Integer { width, .. } = &other.ty
            && *width > 0
        {
            return *width <= head_bits;
        }
        if matches!(other.ty, TypeConstraint::Enum { .. }) {
            return true;
        }
        if let TypeConstraint::ManagedValue { ty: key, .. } = &other.ty
            && let TypeConstraint::ManagedValue { ty: head_type, .. } = &head.ty
            && TypeKey::same_definition(key, head_type)
        {
            return true;
        }

        SemanticConstants::try_int64(other).is_some_and(|constant| {
            constant >= -(1i64 << ((head_bits - 1) as u32))
                && constant < (1i64 << ((head_bits - 1) as u32))
        })
    }

    /// <c>cmp w</c> 降成 <c>truncate</c>。低字段是枚举时类型是值类型而不是
    /// <c>Integer</c>，宽度要按未装箱大小算，算不出就按截断宽度本身（4 字节枚举）。
    fn truncate_matches(
        field: &InstanceFieldBinding,
        width: i32,
        fields: &dyn IInstanceFieldLookup,
    ) -> bool {
        if Self::field_bits(&field.ty) == width {
            return true;
        }
        let TypeConstraint::ManagedValue { ty: key, .. } = &field.ty else {
            return false;
        };
        if let Some(bytes) = fields.unboxed_instance_size(key, None) {
            return bytes * 8 == width;
        }
        matches!(width, 8 | 16 | 32)
    }

    fn field_bits(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => *width,
            TypeConstraint::Float { width, .. } if *width > 0 => *width,
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => *width,
                _ => 0,
            },
            _ => 0,
        }
    }

    fn packed_field(
        load: &PackedLoad,
        cursor: &Cursor,
        binding: &InstanceFieldBinding,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: binding.key.clone(),
                receiver: Some(Arc::new(SemanticExpression::local(
                    load.id,
                    load.name.clone(),
                    cursor.element_type.clone(),
                    evidence.clone(),
                ))),
                is_static: false,
            },
            binding.ty.clone(),
            evidence.clone(),
        )
    }

    fn index_local(cursor: &Cursor, evidence: &EvidenceSet) -> SemanticExpression {
        SemanticExpression::local(
            cursor.id,
            Some(Arc::from("i")),
            Self::int32(evidence),
            evidence.clone(),
        )
    }
}
