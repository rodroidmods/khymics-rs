//! Port of `Khymics.Decompiler/Semantics/InductionPointerFolding.cs`.
//!
//! 强度削减的逆（LLVM LSR 的反方向）。循环里指针 p 与下标 i 同步前进：进循环前 `p = arr + c0`、`i = n0`，
//! 循环里每轮各前进一次（`p += s`、`i += t`，两处都支配回边），别处都不赋值。于是在循环里某一点，
//! 若这一轮 p 已前进 a 次、i 已前进 b 次（各为 0 或 1），就有 `p = arr + c0 + (s / t)·(i − n0) + s·(a − b)`。
//! arr 是数组、s / t 正是元素体积时，经 p 加常数位移的读写就是 `arr[i + d]` 上的某一格：d 与格内位移由
//! `c0 + 位移 − 数组头 − 体积·n0 + s·(a − b)` 按元素体积拆出，格内位移再按元素布局落到字段上。
//! 只认包住前进的最内层循环（自身没有内层循环，可以嵌在外层循环里、有几条回边）；p 与下标的初值在同一层循环里。
//! 判据只用 IR 结构（赋值次数、回边、支配、自然循环体）与 metadata 布局（元素体积、字段位移 / 宽度）。
//!
//! NOTE(port): C# 的 `IL2CPP_TRACE_INDUCTION` 调试打印未移植（无语义效果）；
//! C# `IAnalystCatalog` 在 Rust 里由 `IInstanceFieldLookup` 承担（`is_value_type` /
//! `unboxed_instance_size` / `value_type_instance_fields`），字段宽度由字段类型按元素体积算出。

use std::cell::{Cell, RefCell};
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::address_form::AddressForm;
use super::semantic_cfg::SemanticCfg;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_dump::SemanticDump;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

pub struct InductionPointerFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 强度削减的逆：循环里指针 p 与下标 i 同步前进时，经 p 的读写折成 arr[i + d]。
pub struct InductionPointerFolding;

impl InductionPointerFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        apply_result(method, lookup).method
    }
}

/// <summary>il2cpp 数组对象头（klass、monitor、bounds、max_length）之后才是元素：2020–6000 的 64 位都是 32 字节。</summary>
const ARRAY_HEADER: i64 = 32;

type Assignments = IndexMap<i32, Vec<Assignment>>;
type Blocks = IndexMap<i32, SemanticBlock>;
type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

#[derive(Clone, Debug)]
struct Assignment {
    block: i32,
    index: i32,
    value: Arc<SemanticExpression>,
}

fn same_assignment(left: &Assignment, right: &Assignment) -> bool {
    left.block == right.block && left.index == right.index
}

#[derive(Clone)]
struct Induction {
    array: Option<Arc<SemanticExpression>>,
    element: Option<TypeConstraint>,
    element_size: i64,
    start: i64,
    stride: i64,
    counter: Arc<SemanticExpression>,
    counter_start: i64,
    header: i32,
    pointer_step: Assignment,
    counter_step: Assignment,
    pointer_init: Assignment,
    temporary: Option<Assignment>,
    synthesized: bool,
    increment: i64,
    offset: bool,
    counter_increment: i64,
    index_shift: Option<Arc<SemanticExpression>>,
    captured_from: Option<Arc<SemanticExpression>>,
}

/// 一个计数器：循环外置常数初值、循环里每轮前进同样多（`Counters`）。
#[derive(Clone)]
struct Counter {
    local: Arc<SemanticExpression>,
    start: i64,
    increment: i64,
    header: i32,
    enclosing: i32,
    step: Assignment,
}

#[derive(Clone)]
struct NaturalLoop {
    header: i32,
    latches: Vec<i32>,
    body: HashSet<i32>,
}

fn const_of(expression: &SemanticExpression) -> Option<i64> {
    SemanticConstants::try_int64(expression)
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn is_local(expression: &SemanticExpression) -> bool {
    matches!(expression.kind, SemanticExpressionKind::Local { .. })
}

fn binary_expr(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence,
    ))
}

fn constant_expr(value: i64, ty: TypeConstraint, evidence: EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::constant(
        ConstValue::I64(value),
        ty,
        evidence,
    ))
}

fn integer64(evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width: 64,
        signedness: Signedness::Signed,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

/// C# 私有静态 `Constant(long, EvidenceSet)`。
fn constant64(value: i64, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    constant_expr(value, integer64(evidence), evidence.clone())
}

fn assign_statement(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign { target, value },
        evidence,
    }
}

pub fn apply_result(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> InductionPointerFoldingResult {
    let Some(lookup) = lookup else {
        return InductionPointerFoldingResult { method, folded: 0 };
    };

    // 被 ref/out 传参、取址(&x) 或被 Lambda 捕获改写的局部不可视作纯归纳指针或纯归纳计数器。
    let mut externally_mutated: IndexSet<i32> =
        SemanticDefinitions::by_ref_arguments(&method, None);
    for node in method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .flat_map(SemanticExpressionWalk::all_statement)
    {
        match &node.kind {
            SemanticExpressionKind::AddressOf { target }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                if let Some(id) = local_id_of(target) {
                    externally_mutated.insert(id);
                }
            }
            SemanticExpressionKind::Lambda { .. } => {
                let body = node.body_statements();
                if !body.is_empty() {
                    for statement in body {
                        for captured in SemanticExpressionWalk::all_statement(statement) {
                            if let Some(id) = local_id_of(&captured) {
                                externally_mutated.insert(id);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut assignments: Assignments = IndexMap::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let Some(id) = local_id_of(target)
            {
                assignments.entry(id).or_default().push(Assignment {
                    block: block.id,
                    index: index as i32,
                    value: value.clone(),
                });
            }
        }
    }

    for id in &externally_mutated {
        assignments.shift_remove(id);
    }

    let blocks: Blocks = method
        .blocks
        .iter()
        .map(|block| (block.id, block.clone()))
        .collect();
    let cfg = SemanticCfg::build(&method, None);
    let dominators = SemanticDominators::compute(&method);
    let exception_targets: HashSet<i32> = method
        .blocks
        .iter()
        .flat_map(|block| block.exception_successors.iter().copied())
        .collect();
    let loops: Vec<NaturalLoop> = natural_loops(&blocks, &dominators)
        .into_iter()
        .filter(|natural| {
            !natural.body.iter().any(|id| exception_targets.contains(id))
                && !natural.body.iter().any(|id| {
                    let normal = cfg.predecessors_of(*id, false);
                    cfg.predecessors_of(*id, true)
                        .iter()
                        .any(|pred| !normal.contains(pred))
                })
        })
        .collect();
    let definitions = SemanticDefinitions::collect(&method);
    let context = method.method.declaring_type.clone();
    let mut inductions: IndexMap<i32, Induction> = IndexMap::new();
    let mut next_local: i32 = method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .flat_map(SemanticExpressionWalk::all_statement)
        .filter_map(|node| local_id_of(&node))
        .max()
        .unwrap_or(0)
        + 1;
    for (pointer, list) in &assignments {
        if list.len() == 2
            && let Some(found) = try_induction(
                *pointer,
                list,
                &assignments,
                &blocks,
                &dominators,
                &loops,
                lookup,
                &context,
                &definitions,
                &mut next_local,
            )
            .or_else(|| {
                try_offset_induction(
                    *pointer,
                    list,
                    &assignments,
                    &blocks,
                    &dominators,
                    &loops,
                    &definitions,
                )
            })
        {
            inductions.insert(*pointer, found);
        }
    }

    if inductions.is_empty() {
        return InductionPointerFoldingResult { method, folded: 0 };
    }

    let holders: IndexMap<i32, Assignment> = assignments
        .iter()
        .filter(|(_, list)| list.len() == 1 && offset_use(&list[0].value).is_some())
        .map(|(id, list)| (*id, list[0].clone()))
        .collect();
    let derived = derived_holders(&assignments, &holders);
    let joined = joined_holders(&assignments, &holders, &derived);
    let single: IndexMap<i32, Assignment> = assignments
        .iter()
        .filter(|(_, list)| list.len() == 1)
        .map(|(id, list)| (*id, list[0].clone()))
        .collect();
    let counters = counters(&assignments, &blocks, &dominators, &loops);
    let folding = Folding {
        inductions,
        holders,
        derived,
        joined,
        single,
        counters,
        loops,
        dominators,
        blocks: blocks.clone(),
        lookup,
        context,
        folded: Cell::new(0),
        used: RefCell::new(HashSet::new()),
        sunk: RefCell::new(IndexMap::new()),
        reach_cache: RefCell::new(IndexMap::new()),
    };
    let mut built: IndexMap<i32, (Vec<SemanticStatement>, bool)> = IndexMap::new();
    // 合成下标的落点（初值之后、p 的每次前进之后）：按块记在改写后语句表里的位置，用到了才插。
    let mut insertions: IndexMap<i32, Vec<(usize, i32, i32)>> = IndexMap::new();
    for block in &method.blocks {
        let mut changed = false;
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
        for (index, statement) in block.statements.iter().enumerate() {
            let next = folding.rewrite(statement, block.id, index as i32);
            let next_count = next.len();
            changed |= next_count != 1 || next[0] != *statement;
            statements.extend(next.iter().cloned());
            for (pointer, induction) in &folding.inductions {
                let init = &induction.pointer_init;
                let is_init = init.block == block.id && init.index == index as i32;
                let is_step = induction.pointer_step.block == block.id
                    && induction.pointer_step.index == index as i32;
                if !is_init && !is_step {
                    continue;
                }
                let points = insertions.entry(block.id).or_default();
                if is_init && induction.captured_from.is_some() {
                    // 数组的快照排在 p 的初值那句之前（p 的初值就在这一点读那个数组）。
                    points.push((statements.len() - next_count, *pointer, 0));
                }
                if induction.synthesized {
                    points.push((statements.len(), *pointer, if is_init { 1 } else { 2 }));
                }
            }
        }
        built.insert(block.id, (statements, changed));
    }

    for (block_id, mut points) in insertions {
        // 同一位置上：数组快照（0）在前、下标置 0（1）/ 前进（2）在后；从后往前插，位置不乱。
        points.sort_by(|left, right| right.0.cmp(&left.0).then(right.2.cmp(&left.2)));
        let Some((statements, changed)) = built.get_mut(&block_id) else {
            continue;
        };
        for (position, pointer, slot) in points {
            let is_used = folding.used.borrow().contains(&pointer);
            if !is_used {
                continue;
            }
            let induction = &folding.inductions[&pointer];
            let inserted = if slot == 0 {
                let array = induction.array.clone().expect("captured array");
                let evidence = array.evidence.clone();
                assign_statement(
                    array,
                    induction.captured_from.clone().expect("captured from"),
                    evidence,
                )
            } else {
                let counter = induction.counter.clone();
                let evidence = counter.evidence.clone();
                let value = if slot == 1 {
                    constant_expr(0, counter.ty.clone(), evidence.clone())
                } else {
                    binary_expr(
                        "+",
                        counter.clone(),
                        constant_expr(induction.increment, counter.ty.clone(), evidence.clone()),
                        counter.ty.clone(),
                        evidence.clone(),
                    )
                };
                assign_statement(counter, value, evidence)
            };
            statements.insert(position, inserted);
            *changed = true;
        }
    }

    // 汇合之后那次写按路下沉到各前驱：放在前驱的跳转之前（合成下标都已插好，它们在写之前）。
    {
        let sunk = folding.sunk.borrow().clone();
        for (block_id, sunk_statements) in sunk {
            if let Some((statements, changed)) = built.get_mut(&block_id) {
                let insert_at = statements.len().saturating_sub(1);
                for (offset, statement) in sunk_statements.into_iter().enumerate() {
                    statements.insert(insert_at + offset, statement);
                }
                *changed = true;
            }
        }
    }

    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for (block_id, (statements, changed)) in built {
        if changed {
            rewritten.insert(
                block_id,
                SemanticBlock::with_exception_successors(
                    block_id,
                    statements,
                    blocks[&block_id].exception_successors.clone(),
                ),
            );
        }
    }

    let folded = folding.folded.get();
    if folded == 0 {
        InductionPointerFoldingResult { method, folded: 0 }
    } else {
        InductionPointerFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }
}

/// p 的两次赋值一次在循环外（`arr + c0`）、一次在循环里（`p + s`）；某个下标 i 也只赋两次
/// （循环外一个常数、循环里 `i + t`）。循环只有一条回边、里面没有内层循环，两次前进都支配回边。
#[allow(clippy::too_many_arguments)]
fn try_induction(
    pointer: i32,
    list: &[Assignment],
    assignments: &Assignments,
    blocks: &Blocks,
    dominators: &SemanticDominators,
    loops: &[NaturalLoop],
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    definitions: &Definitions,
    next_local: &mut i32,
) -> Option<Induction> {
    let step = list
        .iter()
        .find(|item| {
            advance(item, pointer, assignments, dominators).is_some_and(|(s, _, _)| s != 0)
        })
        .cloned();
    let init = list
        .iter()
        .find(|item| {
            step.as_ref()
                .is_none_or(|found| !same_assignment(item, found))
        })
        .cloned();

    // 初值也可以停在一个符号下标上（`p = (arr + 32) + (n0 << 2)`、计数器同样从 n0 起步：从中间某格往后扫，g2 StaticShadowMap
    // RedistributeTileCentersEvenly）：那时 p − 体积·i 照样不变，等于从 arr + c 起、下标从 0 起（下面配计数器时核对 n0）。
    // 也可以从外层的游标起步（`OuterCursorBases`）：每个和它同步的外层计数器各给一个候选，计数器从哪个起步就用哪个。
    let symbolic: Vec<(Arc<SemanticExpression>, i64, Arc<SemanticExpression>, i64)> = match &init {
        None => Vec::new(),
        Some(init) if array_base(&init.value).is_some() => Vec::new(),
        Some(init) => match symbolic_base(init, assignments) {
            Some(direct) => vec![direct],
            None => outer_cursor_bases(
                init,
                assignments,
                blocks,
                dominators,
                loops,
                lookup,
                context,
            ),
        },
    };
    // 初值是一般的仿射式（Cinemachine SplineHelpers 倒着扫：`p = ctrl1 + ((long)(n − 3) << 4) + 48`，计数器从 n − 3 起每轮 −1）：
    // 进循环时 p − 体积·i 是「数组 + 常数」，常数就是起点。数组取初值里系数为 1 的那个托管数组原子；每个计数器候选在下面按
    // AddressForm 核对两次初值的差（与 Related 同一种代数），上面两种只认整颗形状的写法都是它的特例。
    let mut affine_array: Option<Arc<SemanticExpression>> = None;
    let mut affine_key: Option<String> = None;
    let affine_init = match &init {
        Some(init) if array_base(&init.value).is_none() && symbolic.is_empty() => {
            Some(AddressForm::of(&init.value, definitions))
        }
        _ => None,
    };
    if let Some(affine) = &affine_init {
        for (key, coefficient) in affine.terms.iter() {
            if *coefficient == 1
                && let Some(atom) = affine.atoms.get(key)
                && !matches!(atom.ty, TypeConstraint::ManagedByRef { .. })
                && ManagedArrayType::is_single_dimensional(&atom.ty)
                && ManagedArrayType::try_element(&atom.ty).is_some()
            {
                affine_array = Some(atom.clone());
                affine_key = Some(key.clone());
                break;
            }
        }
    }

    let (step, init) = (step?, init?);
    let (stride, temporary, copies) = advance(&step, pointer, assignments, dominators)?;
    let natural = innermost_loop(step.block, loops)?;
    let header = natural.header;
    let latches = natural.latches.clone();
    if !inside(
        temporary.as_ref(),
        &copies,
        &step,
        header,
        dominators,
        blocks,
    ) || !outside(init.block, header, dominators)
        || !latches
            .iter()
            .all(|latch| dominators.dominates(step.block, *latch))
    {
        return None;
    }
    let (array, start) = if !symbolic.is_empty() {
        (symbolic[0].0.clone(), symbolic[0].1)
    } else if let Some(pair) = array_base(&init.value) {
        pair
    } else if let Some(affine_array) = &affine_array {
        (affine_array.clone(), 0)
    } else {
        return None;
    };
    if !(invariant(&array, header, assignments, dominators) || pure(&array))
        || matches!(array.ty, TypeConstraint::ManagedByRef { .. })
        || !ManagedArrayType::is_single_dimensional(&array.ty)
    {
        return None;
    }
    let declared = ManagedArrayType::try_element(&array.ty)?;
    let element = normalize(&declared, lookup, context);
    let size = element_size(&element, lookup, context);
    if size <= 0 {
        return None;
    }

    for (counter, counter_list) in assignments.iter() {
        if *counter == pointer || counter_list.len() != 2 {
            continue;
        }
        let counter_step = counter_list
            .iter()
            .find(|item| {
                advance(item, *counter, assignments, dominators).is_some_and(|(s, _, _)| s != 0)
            })
            .cloned();
        let counter_init = counter_list
            .iter()
            .find(|item| {
                counter_step
                    .as_ref()
                    .is_none_or(|found| !same_assignment(item, found))
            })
            .cloned();
        let mut counter_start = 0i64;
        let matched: i32 = match &counter_init {
            None => -1,
            Some(counter_init) => symbolic
                .iter()
                .position(|from| {
                    from.3 == size
                        && ((local_id_of(&counter_init.value) == local_id_of(&from.2)
                            && local_id_of(&from.2).is_some()
                            && (unchanged_local(
                                local_id_of(&from.2).unwrap(),
                                &init,
                                counter_init,
                                blocks,
                            ) || unchanged_local(
                                local_id_of(&from.2).unwrap(),
                                counter_init,
                                &init,
                                blocks,
                            )))
                        // 初值里的下标就是这个计数器本身（`j = n - 1; q = &a[0].z + j·12`，两端往中间走的交换）：计数器先置初值、
                        // 支配 p 的初值，两者都在循环外同一层，p 的初值读到的就是计数器的初值。
                        || (local_id_of(&from.2) == Some(*counter)
                            && precedes(counter_init, &init, dominators)))
                })
                .map(|position| position as i32)
                .unwrap_or(-1),
        };
        let mut affine_start: Option<i64> = None;
        if let (Some(affine), Some(counter_init), Some(key)) =
            (&affine_init, &counter_init, &affine_key)
        {
            let counter_form = AddressForm::of(&counter_init.value, definitions);
            let residual = affine.minus(&counter_form.times(size));
            if residual.terms.len() == 1
                && residual.terms.get(key) == Some(&1)
                && affine
                    .atoms
                    .iter()
                    .filter(|(atom_key, _)| atom_key.as_str() != key.as_str())
                    .map(|(_, atom)| atom.clone())
                    .chain(counter_form.atoms.values().cloned())
                    .all(|atom| {
                        same_value_between(
                            &atom,
                            &init,
                            counter_init,
                            *counter,
                            blocks,
                            dominators,
                            definitions,
                        )
                    })
            {
                affine_start = Some(residual.constant);
            }
        }

        let Some(counter_step) = counter_step else {
            continue;
        };
        let Some(counter_init) = counter_init else {
            continue;
        };
        let Some((increment, counter_temporary, counter_copies)) =
            advance(&counter_step, *counter, assignments, dominators)
        else {
            continue;
        };
        if !symbolic.is_empty() {
            if matched < 0 {
                continue;
            }
        } else if affine_init.is_some() {
            if affine_start.is_none() {
                continue;
            }
        } else {
            match const_of(&counter_init.value) {
                Some(value) => counter_start = value,
                None => continue,
            }
        }
        let counter_local = match &blocks
            .get(&counter_step.block)
            .and_then(|block| block.statements.get(counter_step.index as usize))
            .map(|statement| &statement.kind)
        {
            Some(SemanticStatementKind::Assign { target, .. }) if is_local(target) => {
                target.clone()
            }
            _ => continue,
        };
        if stride != increment * size
            || !inside(
                counter_temporary.as_ref(),
                &counter_copies,
                &counter_step,
                header,
                dominators,
                blocks,
            )
            || !outside(counter_init.block, header, dominators)
            || enclosing_header(counter_init.block, loops) != enclosing_header(init.block, loops)
            || !dominators.dominates(header, counter_step.block)
            || !same_level(counter_step.block, header, loops)
            || !latches
                .iter()
                .all(|latch| dominators.dominates(counter_step.block, *latch))
        {
            continue;
        }

        return Some(captured(
            Induction {
                array: Some(array.clone()),
                element: Some(element.clone()),
                element_size: size,
                start: if matched >= 0 {
                    symbolic[matched as usize].1
                } else {
                    affine_start.unwrap_or(start)
                },
                stride,
                counter: counter_local,
                counter_start,
                header,
                pointer_step: step.clone(),
                counter_step: counter_step.clone(),
                pointer_init: init.clone(),
                temporary: temporary.clone(),
                synthesized: false,
                increment: 0,
                offset: false,
                counter_increment: 0,
                index_shift: None,
                captured_from: None,
            },
            header,
            assignments,
            dominators,
            next_local,
        ));
    }

    // 没有同步前进的现成下标：合成一个。它在 p 的初值之后置 0、紧跟 p 的每次前进加 s / 体积，
    // 两者在循环里任何一点的进度都相同，于是 p = arr + c0 + 体积·i 恒成立——i 就是元素下标。
    // 初值停在符号下标上时合成的下标说不出从哪起，不合成。
    if stride % size != 0 || !symbolic.is_empty() || affine_init.is_some() {
        return None;
    }
    let evidence = init.value.evidence.clone();
    let synthesized = Arc::new(SemanticExpression::local(
        {
            let id = *next_local;
            *next_local += 1;
            id
        },
        None,
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        evidence,
    ));
    Some(captured(
        Induction {
            array: Some(array),
            element: Some(element),
            element_size: size,
            start,
            stride,
            counter: synthesized,
            counter_start: 0,
            header,
            pointer_step: step.clone(),
            counter_step: step,
            pointer_init: init,
            temporary,
            synthesized: true,
            increment: stride / size,
            offset: false,
            counter_increment: 0,
            index_shift: None,
            captured_from: None,
        },
        header,
        assignments,
        dominators,
        next_local,
    ))
}

/// 整数偏移的归纳量：循环外 `v = c0`，循环里 `v += s`（支配回边，可经拆 φ 的临时量、可为负），且有一个同步前进的现成下标
/// （循环外置初值、循环里 `i += t`，s 是 t 的整数倍）。两个初值都是常数，或两者差 s / t 倍加常数（`Related`）。
/// 数组与元素体积留到使用点（`arr + v`）再定。
fn try_offset_induction(
    offset_id: i32,
    list: &[Assignment],
    assignments: &Assignments,
    blocks: &Blocks,
    dominators: &SemanticDominators,
    loops: &[NaturalLoop],
    definitions: &Definitions,
) -> Option<Induction> {
    let step = list
        .iter()
        .find(|item| {
            advance(item, offset_id, assignments, dominators).is_some_and(|(s, _, _)| s != 0)
        })
        .cloned();
    let init = list
        .iter()
        .find(|item| {
            step.as_ref()
                .is_none_or(|found| !same_assignment(item, found))
        })
        .cloned();
    let (step, init) = (step?, init?);
    let (stride, temporary, copies) = advance(&step, offset_id, assignments, dominators)?;
    let natural = innermost_loop(step.block, loops)?;
    let header = natural.header;
    let latches = natural.latches.clone();
    if !inside(
        temporary.as_ref(),
        &copies,
        &step,
        header,
        dominators,
        blocks,
    ) || !outside(init.block, header, dominators)
        || !latches
            .iter()
            .all(|latch| dominators.dominates(step.block, *latch))
    {
        return None;
    }

    let constant_start = const_of(&init.value);
    let mut start = constant_start.unwrap_or(0);

    for (counter, counter_list) in assignments.iter() {
        if *counter == offset_id || counter_list.len() != 2 {
            continue;
        }
        let counter_step = counter_list
            .iter()
            .find(|item| {
                advance(item, *counter, assignments, dominators).is_some_and(|(s, _, _)| s != 0)
            })
            .cloned();
        let counter_init = counter_list
            .iter()
            .find(|item| {
                counter_step
                    .as_ref()
                    .is_none_or(|found| !same_assignment(item, found))
            })
            .cloned();
        let (Some(counter_step), Some(counter_init)) = (counter_step, counter_init) else {
            continue;
        };
        let Some((increment, counter_temporary, counter_copies)) =
            advance(&counter_step, *counter, assignments, dominators)
        else {
            continue;
        };
        let counter_local = match &blocks
            .get(&counter_step.block)
            .and_then(|block| block.statements.get(counter_step.index as usize))
            .map(|statement| &statement.kind)
        {
            Some(SemanticStatementKind::Assign { target, .. }) if is_local(target) => {
                target.clone()
            }
            _ => continue,
        };
        if increment == 0
            || stride % increment != 0
            || !inside(
                counter_temporary.as_ref(),
                &counter_copies,
                &counter_step,
                header,
                dominators,
                blocks,
            )
            || !outside(counter_init.block, header, dominators)
            || enclosing_header(counter_init.block, loops) != enclosing_header(init.block, loops)
            || !dominators.dominates(header, counter_step.block)
            || !same_level(counter_step.block, header, loops)
            || !latches
                .iter()
                .all(|latch| dominators.dominates(counter_step.block, *latch))
        {
            continue;
        }

        // 两个初值都是常数；或两个初值之间差 (s / t) 倍加一个常数（`Related`）：
        // 两种都让 v = c0 + (s / t)·(i − n0) 在进循环时成立。
        // 差里还有 (s / t) 整数倍的不变量时（g3 Dreamteck Spline.Break：`v = at * 72 + 32`，下标 i 从 0 起，v 每轮 +72），
        // 那几倍就是下标上的平移：v = c0 + (s / t)·(i + 平移)，`arr + v` 是 `arr[i + at]`。以前留成 `memcpy(t, points + v, 72)`。
        let (counter_start, shift) = match (constant_start, const_of(&counter_init.value)) {
            (Some(_), Some(counter_start)) => (counter_start, None),
            _ => {
                let scale = stride / increment;
                let mut found_start: Option<i64> = None;
                let mut found_shift: Option<Arc<SemanticExpression>> = None;
                if let Some(constant) = related(
                    &init,
                    &counter_init,
                    &counter_local,
                    scale,
                    definitions,
                    blocks,
                    dominators,
                ) {
                    found_start = Some(constant);
                } else if let Some(outer) = outer_lockstep_difference(
                    &init,
                    &counter_init,
                    scale,
                    assignments,
                    blocks,
                    dominators,
                    loops,
                ) {
                    found_start = Some(outer);
                } else if let Some((shifted, remainder)) = scaled_shift(
                    &init,
                    &counter_init,
                    *counter,
                    scale,
                    definitions,
                    blocks,
                    dominators,
                ) {
                    found_start = Some(remainder);
                    found_shift = Some(shifted);
                }
                let Some(found_start_value) = found_start else {
                    continue;
                };
                start = found_start_value;
                (0, found_shift)
            }
        };

        return Some(Induction {
            array: None,
            element: None,
            element_size: 0,
            start,
            stride,
            counter: counter_local,
            counter_start,
            header,
            pointer_step: step.clone(),
            counter_step,
            pointer_init: init.clone(),
            temporary: temporary.clone(),
            synthesized: false,
            increment: 0,
            offset: true,
            counter_increment: increment,
            index_shift: shift,
            captured_from: None,
        });
    }
    None
}

/// 数组基址在循环里会变（字段读）时换成在 p 的初值处读进来的新局部。
fn captured(
    mut induction: Induction,
    header: i32,
    assignments: &Assignments,
    dominators: &SemanticDominators,
    next_local: &mut i32,
) -> Induction {
    let array = induction.array.clone().expect("non-offset induction array");
    if invariant(&array, header, assignments, dominators) {
        return induction;
    }
    let id = *next_local;
    *next_local += 1;
    let captured_local = Arc::new(SemanticExpression::local(
        id,
        None,
        array.ty.clone(),
        array.evidence.clone(),
    ));
    induction.array = Some(captured_local);
    induction.captured_from = Some(array);
    induction
}

/// 只赋一次、值是某个持有者（`h = arr + v`）加减常数的局部：记下它落在哪个持有者上、差多少。
/// 链可以接好几层（`q = h - 300; r = q + 8`）。
fn derived_holders(
    assignments: &Assignments,
    holders: &IndexMap<i32, Assignment>,
) -> IndexMap<i32, (Arc<SemanticExpression>, i64)> {
    let mut derived: IndexMap<i32, (Arc<SemanticExpression>, i64)> = IndexMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (local, list) in assignments.iter() {
            if list.len() != 1 || holders.contains_key(local) || derived.contains_key(local) {
                continue;
            }
            let Some((basis, extra)) = sum(&list[0].value) else {
                continue;
            };
            let Some(from) = local_id_of(&basis) else {
                continue;
            };
            if from == *local {
                continue;
            }
            if holders.contains_key(&from) {
                derived.insert(*local, (basis, extra));
                changed = true;
            } else if let Some(through) = derived.get(&from).cloned() {
                derived.insert(*local, (through.0, through.1 + extra));
                changed = true;
            }
        }
    }
    derived
}

/// 赋值不止一次、每一次都是某个持有者（或直接按下标算出的 `arr + i·体积`）加减常数的局部
/// （几条路各算一次 `q = h_k + 32` 再汇合）：记下每一次落在哪个基上、差多少。
/// 使用点按每一路各算一遍（`Folding` 里的 Agreed）。
fn joined_holders(
    assignments: &Assignments,
    holders: &IndexMap<i32, Assignment>,
    derived: &IndexMap<i32, (Arc<SemanticExpression>, i64)>,
) -> IndexMap<i32, Vec<(Arc<SemanticExpression>, i64, Assignment)>> {
    let mut joined: IndexMap<i32, Vec<(Arc<SemanticExpression>, i64, Assignment)>> =
        IndexMap::new();
    for (local, list) in assignments.iter() {
        if list.len() < 2 || holders.contains_key(local) || derived.contains_key(local) {
            continue;
        }
        let mut routes: Vec<(Arc<SemanticExpression>, i64, Assignment)> = Vec::new();
        let mut complete = true;
        for definition in list {
            let Some((basis, extra)) = sum(&definition.value) else {
                complete = false;
                break;
            };
            let Some(from) = local_id_of(&basis) else {
                complete = false;
                break;
            };
            if from == *local {
                complete = false;
                break;
            }
            if holders.contains_key(&from)
                || assignments.get(&from).is_some_and(|base_list| {
                    base_list.len() == 1 && scaled_index(&base_list[0].value).is_some()
                })
            {
                routes.push((basis, extra, definition.clone()));
            } else if let Some(through) = derived.get(&from) {
                routes.push((through.0.clone(), through.1 + extra, definition.clone()));
            } else {
                complete = false;
                break;
            }
        }
        if complete && routes.len() == list.len() {
            joined.insert(*local, routes);
        }
    }
    joined
}

/// `arr + i·c`（加法或 `ptr.add`，乘法两侧顺序不限），arr 是托管数组：返回 arr、i 与 c。
fn scaled_index(
    value: &Arc<SemanticExpression>,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, i64)> {
    let pair: Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = match &value.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" || operator.as_ref() == "add" => {
            Some((left.clone(), right.clone()))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
            Some((arguments[0].clone().into(), arguments[1].clone().into()))
        }
        _ => None,
    };
    let (left, right) = pair?;
    for (array, product) in [(left.clone(), right.clone()), (right, left)] {
        if !matches!(array.ty, TypeConstraint::ManagedByRef { .. })
            && ManagedArrayType::is_single_dimensional(&array.ty)
            && ManagedArrayType::try_element(&array.ty).is_some()
            && let SemanticExpressionKind::Binary {
                operator,
                left: times_left,
                right: times_right,
            } = &product.kind
            && (operator.as_ref() == "*" || operator.as_ref() == "mul")
        {
            if let Some(scale) = const_of(times_right) {
                return Some((array.clone(), times_left.clone(), scale));
            }
            if let Some(scale) = const_of(times_left) {
                return Some((array.clone(), times_right.clone(), scale));
            }
        }
    }
    None
}

/// 只赋两次的局部里，那些循环外置常数、循环里每轮前进一次（前进支配每个尾块）的：初值、步长、循环头都相同、
/// 又在同一层循环里置初值的两个计数器，在循环里进度相同的任何一点都相等（`Folding` 里比对几路地址时用）。
fn counters(
    assignments: &Assignments,
    blocks: &Blocks,
    dominators: &SemanticDominators,
    loops: &[NaturalLoop],
) -> IndexMap<i32, Counter> {
    let mut result: IndexMap<i32, Counter> = IndexMap::new();
    for (local, list) in assignments.iter() {
        if list.len() != 2 {
            continue;
        }
        let step = list
            .iter()
            .find(|item| {
                advance(item, *local, assignments, dominators).is_some_and(|(s, _, _)| s != 0)
            })
            .cloned();
        let init = list
            .iter()
            .find(|item| {
                step.as_ref()
                    .is_none_or(|found| !same_assignment(item, found))
            })
            .cloned();
        let (Some(step), Some(init)) = (step, init) else {
            continue;
        };
        let Some((increment, temporary, copies)) = advance(&step, *local, assignments, dominators)
        else {
            continue;
        };
        let Some(start) = const_of(&init.value) else {
            continue;
        };
        let Some(natural) = innermost_loop(step.block, loops) else {
            continue;
        };
        let header = natural.header;
        let latches = natural.latches.clone();
        let target = match &blocks
            .get(&step.block)
            .and_then(|block| block.statements.get(step.index as usize))
            .map(|statement| &statement.kind)
        {
            Some(SemanticStatementKind::Assign { target, .. }) if is_local(target) => {
                target.clone()
            }
            _ => continue,
        };
        if !inside(
            temporary.as_ref(),
            &copies,
            &step,
            header,
            dominators,
            blocks,
        ) || !outside(init.block, header, dominators)
            || !latches
                .iter()
                .all(|latch| dominators.dominates(step.block, *latch))
        {
            continue;
        }
        result.insert(
            *local,
            Counter {
                local: target,
                start,
                increment,
                header,
                enclosing: enclosing_header(init.block, loops),
                step,
            },
        );
    }
    result
}

/// 没有副作用、读它不改变任何状态的表达式：局部、形参、常数、字段链（接收者也纯）。
fn pure(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Constant { .. } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => pure(receiver),
        SemanticExpressionKind::Field { receiver: None, .. } => true,
        _ => false,
    }
}

/// 自然循环：回边（尾块 → 头块，头块支配尾块）按头块归组，循环体是头块加上从各尾块逆着走、不经过头块能到的块。
fn natural_loops(blocks: &Blocks, dominators: &SemanticDominators) -> Vec<NaturalLoop> {
    let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
    let mut latches: IndexMap<i32, Vec<i32>> = IndexMap::new();
    for block in blocks.values() {
        for successor in SemanticReachability::successors(block) {
            predecessors.entry(successor).or_default().push(block.id);
            if dominators.dominates(successor, block.id) {
                latches.entry(successor).or_default().push(block.id);
            }
        }
    }
    let mut loops = Vec::new();
    for (header, tails) in latches {
        let mut body: HashSet<i32> = HashSet::from([header]);
        let mut pending: Vec<i32> = tails.clone();
        while let Some(current) = pending.pop() {
            if !body.insert(current) {
                continue;
            }
            if let Some(preds) = predecessors.get(&current) {
                pending.extend(preds.iter().copied());
            }
        }
        loops.push(NaturalLoop {
            header,
            latches: tails,
            body,
        });
    }
    loops
}

/// 包住这一块的最内层循环（可归约图里循环体互相嵌套，取体最小的那个）。头块可以有几条回边（`continue`），前进要支配每一个尾块。
/// 体里可以还有内层循环：这一块（前进所在）不在任何内层循环里，每轮恰好执行一次；内层循环里的点一轮里会走过多次，
/// 可那时 p 和下标都不动，关系照样成立（进度按支配 / 可达算，从前进那块不经回边走不进内层循环里在它之前的块）。
/// 下标的前进也得在这一层（`SameLevel`），否则内层循环会让它一轮里前进多次。
fn innermost_loop<'a>(inside_block: i32, loops: &'a [NaturalLoop]) -> Option<&'a NaturalLoop> {
    loops
        .iter()
        .filter(|natural| natural.body.contains(&inside_block))
        .min_by_key(|natural| natural.body.len())
}

/// 这一块直接在头为 `header` 的那层循环里（不在它的内层循环里）。
fn same_level(block: i32, header: i32, loops: &[NaturalLoop]) -> bool {
    enclosing_header(block, loops) == header
}

/// 包住这一块的最内层循环的头块（不在任何循环里为 -1）。p 与下标的初值得在同一层：外层每一轮都重新置一次的那个
/// 与只在进外层之前置一次的那个，到了外层第二轮就不再同步。
fn enclosing_header(block: i32, loops: &[NaturalLoop]) -> i32 {
    loops
        .iter()
        .filter(|natural| natural.body.contains(&block))
        .min_by_key(|natural| natural.body.len())
        .map(|natural| natural.header)
        .unwrap_or(-1)
}

/// 在循环外：支配循环头，循环头不支配它。
fn outside(block: i32, header: i32, dominators: &SemanticDominators) -> bool {
    block != header && dominators.dominates(block, header) && !dominators.dominates(header, block)
}

/// 一次前进（步长可正可负）。拆 φ 会留下两种拷贝，都还是每轮前进一次：
/// `v = v + s`；新值先放进只赋一次的临时量：`t = v + s; …; v = t`，t 的定义先于这次拷贝；
/// 旧值先拷进临时量：`t = v; …; v = t + s`，t 的每次定义都是 v 的拷贝。
/// 临时量是不是这一轮的值由调用方按循环头核对（`Inside`）。
fn advance(
    item: &Assignment,
    local: i32,
    assignments: &Assignments,
    dominators: &SemanticDominators,
) -> Option<(i64, Option<Assignment>, Vec<Assignment>)> {
    if let Some(direct) = step(&item.value, local) {
        return Some((direct, None, Vec::new()));
    }
    if let Some(temporary) = local_id_of(&item.value)
        && temporary != local
        && let Some(definitions) = assignments.get(&temporary)
        && definitions.len() == 1
        && let Some(through) = step(&definitions[0].value, local)
        && precedes(&definitions[0], item, dominators)
    {
        return Some((through, Some(definitions[0].clone()), Vec::new()));
    }
    let (operand, addend) = sum(&item.value)?;
    let old = local_id_of(&operand)?;
    if old == local {
        return None;
    }
    let copies = assignments.get(&old)?;
    if copies
        .iter()
        .all(|copy| local_id_of(&copy.value) == Some(local))
    {
        Some((addend, None, copies.clone()))
    } else {
        None
    }
}

/// 经临时量的前进，临时量得是这一轮的值：
/// 新值临时量在循环里算出（头块支配它；在循环外算出的 t 每轮都是同一个值，`v = t` 不是前进）；
/// 旧值临时量则要每轮从循环头走到这次前进都经过某次 `t = v`（去掉那几处之后从头块走不到前进；
/// 循环外的拷贝挡不住循环里的路），v 只在这次前进时改变，那一刻 t 就是本轮的 v。
fn inside(
    temporary: Option<&Assignment>,
    copies: &[Assignment],
    step_assignment: &Assignment,
    header: i32,
    dominators: &SemanticDominators,
    blocks: &Blocks,
) -> bool {
    if let Some(temporary) = temporary {
        return dominators.dominates(header, temporary.block);
    }
    if copies.is_empty() {
        return true;
    }
    let mut first_copy: IndexMap<i32, i32> = IndexMap::new();
    for copy in copies {
        let entry = first_copy.entry(copy.block).or_insert(copy.index);
        *entry = (*entry).min(copy.index);
    }
    let cuts = |block: i32| -> bool {
        first_copy
            .get(&block)
            .is_some_and(|at| block != step_assignment.block || *at < step_assignment.index)
    };
    if cuts(header) || header == step_assignment.block {
        return cuts(header);
    }
    let mut seen: HashSet<i32> = HashSet::from([header]);
    let mut pending: Vec<i32> = vec![header];
    while let Some(current) = pending.pop() {
        let Some(block) = blocks.get(&current) else {
            continue;
        };
        for successor in SemanticReachability::successors(block) {
            if successor == header || !dominators.dominates(header, successor) || cuts(successor) {
                continue;
            }
            if successor == step_assignment.block {
                return false;
            }
            if seen.insert(successor) {
                pending.push(successor);
            }
        }
    }
    true
}

/// `first` 在 `second` 之前执行：同块看先后，不同块看支配。
fn precedes(first: &Assignment, second: &Assignment, dominators: &SemanticDominators) -> bool {
    if first.block == second.block {
        first.index < second.index
    } else {
        dominators.dominates(first.block, second.block)
    }
}

/// 偏移与下标的初值差 m 倍加常数（v₀ = m·i₀ + c）时的 c，按线性形（`AddressForm`）逐项比对：
/// v 的初值直接按下标算出（`v = i << 4`），下标先置了初值；
/// 两边从同一批值线性算出（`i = id; v = (id + 2·id) << 2`）。原子只能是形参或单赋值局部：
/// 它们在两次置初值时是同一个值；字段读、调用、多次赋值的局部在两处可能不同。
fn related(
    offset_init: &Assignment,
    counter_init: &Assignment,
    counter: &Arc<SemanticExpression>,
    scale: i64,
    definitions: &Definitions,
    blocks: &Blocks,
    dominators: &SemanticDominators,
) -> Option<i64> {
    let offset_form = AddressForm::of(&offset_init.value, definitions);
    let counter_key = AddressForm::atom_key(counter);
    if let Some(direct) = offset_form.terms.get(&counter_key) {
        return if offset_form.terms.len() == 1
            && *direct == scale
            && precedes(counter_init, offset_init, dominators)
        {
            Some(offset_form.constant)
        } else {
            None
        };
    }
    let start_form = AddressForm::of(&counter_init.value, definitions);
    let constant = offset_form.try_distance(&start_form.times(scale))?;
    let counter_id = local_id_of(counter).unwrap_or(-1);
    if offset_form
        .atoms
        .values()
        .chain(start_form.atoms.values())
        .all(|atom| {
            same_value_between(
                atom,
                offset_init,
                counter_init,
                counter_id,
                blocks,
                dominators,
                definitions,
            )
        })
    {
        Some(constant)
    } else {
        None
    }
}

/// 内层的偏移与计数器从外层两颗同步前进的归纳量起步（`v = W; i = K`，外层里 W 每轮 +s、K 每轮 +t，s = scale·t）：
/// ootii ActorController.ProcessGrounding 的 `for (i …) for (j = i + 1 …)`，内层字节偏移从外层的 12·i 起、计数器从 i + 1 起。
/// 外层里 W = w0 + s·(n + a_W)、K = k0 + t·(n + a_K)，W − scale·K 恒等于 w0 − scale·k0 + s·(a_W − a_K)（a 是这一轮到读它那一点前进的次数），
/// 进内层时就是 v − scale·i 的常数，与 `Related` 给的同一种。W、K 的认法与外层游标相同（`OuterCursorBases`）。
fn outer_lockstep_difference(
    offset_init: &Assignment,
    counter_init: &Assignment,
    scale: i64,
    assignments: &Assignments,
    blocks: &Blocks,
    dominators: &SemanticDominators,
    loops: &[NaturalLoop],
) -> Option<i64> {
    // 循环外一次常数初值、循环里每轮前进一次（支配每个尾块）的局部：初值、步长、前进那句、初值那句、循环头。
    fn outer_induction(
        local: i32,
        assignments: &Assignments,
        blocks: &Blocks,
        dominators: &SemanticDominators,
        loops: &[NaturalLoop],
    ) -> Option<(i64, i64, Assignment, Assignment, i32)> {
        let list = assignments.get(&local)?;
        if list.len() != 2 {
            return None;
        }
        let step_assignment = list
            .iter()
            .find(|item| {
                advance(item, local, assignments, dominators).is_some_and(|(s, _, _)| s != 0)
            })
            .cloned()?;
        let origin = list
            .iter()
            .find(|item| !same_assignment(item, &step_assignment))
            .cloned()?;
        let (stride, temporary, copies) =
            advance(&step_assignment, local, assignments, dominators)?;
        let natural = innermost_loop(step_assignment.block, loops)?;
        let loop_header = natural.header;
        let latches = natural.latches.clone();
        if !inside(
            temporary.as_ref(),
            &copies,
            &step_assignment,
            loop_header,
            dominators,
            blocks,
        ) || !outside(origin.block, loop_header, dominators)
            || !latches
                .iter()
                .all(|latch| dominators.dominates(step_assignment.block, *latch))
        {
            return None;
        }
        let start = const_of(&origin.value)?;
        Some((start, stride, step_assignment, origin, loop_header))
    }

    let outer_offset = local_id_of(&offset_init.value)?;
    let outer_counter = local_id_of(&counter_init.value)?;
    if outer_offset == outer_counter {
        return None;
    }
    let (offset_start, offset_stride, offset_step, offset_origin, header) =
        outer_induction(outer_offset, assignments, blocks, dominators, loops)?;
    let (counter_start, counter_stride, counter_step, counter_origin, counter_header) =
        outer_induction(outer_counter, assignments, blocks, dominators, loops)?;
    if counter_header != header
        || offset_stride != scale * counter_stride
        || enclosing_header(offset_origin.block, loops)
            != enclosing_header(counter_origin.block, loops)
        || !dominators.dominates(header, offset_init.block)
        || !dominators.dominates(header, counter_init.block)
        || !same_level(offset_init.block, header, loops)
        || !same_level(counter_init.block, header, loops)
    {
        return None;
    }
    let offset_advanced =
        progress_assignment(&offset_step, offset_init, dominators, header, blocks)?;
    let counter_advanced =
        progress_assignment(&counter_step, counter_init, dominators, header, blocks)?;
    Some(
        offset_start - scale * counter_start
            + offset_stride * (i64::from(offset_advanced) - i64::from(counter_advanced)),
    )
}

/// 偏移初值减去 scale 倍的下标初值之后，剩下的项系数都能被 scale 整除、原子都不会变（全方法没被赋值的形参、只赋一次的局部）：
/// 返回 Σ(系数 / scale)·原子 与剩下的常数。全是常数的情形归 `Related`，这里不收。
fn scaled_shift(
    offset_init: &Assignment,
    counter_init: &Assignment,
    counter: i32,
    scale: i64,
    definitions: &Definitions,
    blocks: &Blocks,
    dominators: &SemanticDominators,
) -> Option<(Arc<SemanticExpression>, i64)> {
    if scale <= 0 {
        return None;
    }
    let offset_form = AddressForm::of(&offset_init.value, definitions);
    let counter_form = AddressForm::of(&counter_init.value, definitions);
    let residual = offset_form.minus(&counter_form.times(scale));
    if residual.terms.is_empty() {
        return None;
    }
    // 被抵消掉的原子只需在两次初值之间保持同值；留进平移式的原子要在整个循环里保持不变。
    let cancelled_ok = offset_form
        .atoms
        .iter()
        .filter(|(key, _)| !residual.terms.contains_key(key.as_str()))
        .map(|(_, atom)| atom.clone())
        .chain(
            counter_form
                .atoms
                .iter()
                .filter(|(key, _)| !residual.terms.contains_key(key.as_str()))
                .map(|(_, atom)| atom.clone()),
        )
        .all(|atom| {
            same_value_between(
                &atom,
                offset_init,
                counter_init,
                counter,
                blocks,
                dominators,
                definitions,
            )
        });
    if !cancelled_ok {
        return None;
    }

    let mut shift: Option<Arc<SemanticExpression>> = None;
    for (key, coefficient) in residual.terms.iter() {
        let atom = residual.atoms.get(key)?;
        if *coefficient % scale != 0 || !matches!(atom.ty, TypeConstraint::Integer { .. }) {
            return None;
        }
        let kept = match &atom.kind {
            SemanticExpressionKind::Local { id, .. } => definitions.contains_key(id),
            SemanticExpressionKind::Parameter { index, .. } => {
                !assigned_parameter_index(*index, blocks)
            }
            _ => false,
        };
        if !kept {
            return None;
        }
        let factor = *coefficient / scale;
        let term = if factor == 1 {
            atom.clone()
        } else {
            binary_expr(
                "*",
                atom.clone(),
                constant_expr(factor, atom.ty.clone(), atom.evidence.clone()),
                atom.ty.clone(),
                atom.evidence.clone(),
            )
        };
        shift = Some(match shift {
            None => term,
            Some(existing) => {
                let ty = existing.ty.clone();
                let evidence = atom.evidence.clone();
                binary_expr("+", existing, term, ty, evidence)
            }
        });
    }
    Some((shift?, residual.constant))
}

/// 原子 `atom` 在两次初值点 `first`、`second` 读到的是同一个值：
/// 全方法未赋值的形参、单赋值局部、或其中一处支配另一处且两者之间所有 CFG 路径上均无对该局部的赋值。
/// 相比要求「全方法仅赋一次」，能覆盖前一个循环汇出的 φ 局部（如压缩写回下标 `num2` 传进清尾循环）。
fn same_value_between(
    atom: &Arc<SemanticExpression>,
    first: &Assignment,
    second: &Assignment,
    counter: i32,
    blocks: &Blocks,
    dominators: &SemanticDominators,
    definitions: &Definitions,
) -> bool {
    match &atom.kind {
        SemanticExpressionKind::Parameter { index, .. } => {
            return !assigned_parameter_index(*index, blocks);
        }
        SemanticExpressionKind::Local { id, .. } => {
            let id = *id;
            if definitions.contains_key(&id) {
                return true;
            }
            if id == counter && precedes(second, first, dominators) {
                return true;
            }
            let (earlier, later) = if precedes(first, second, dominators) {
                (first, second)
            } else if precedes(second, first, dominators) {
                (second, first)
            } else {
                return false;
            };
            if earlier.block == later.block {
                let Some(block) = blocks.get(&earlier.block) else {
                    return false;
                };
                for index in (earlier.index + 1)..later.index {
                    if index < 0 || index as usize >= block.statements.len() {
                        continue;
                    }
                    if assigns_local(&block.statements[index as usize], id) {
                        return false;
                    }
                }
                return true;
            }
            let Some(earlier_block) = blocks.get(&earlier.block) else {
                return false;
            };
            let Some(later_block) = blocks.get(&later.block) else {
                return false;
            };
            for statement in earlier_block
                .statements
                .iter()
                .skip((earlier.index + 1).max(0) as usize)
            {
                if assigns_local(statement, id) {
                    return false;
                }
            }
            for statement in later_block
                .statements
                .iter()
                .take(later.index.max(0) as usize)
            {
                if assigns_local(statement, id) {
                    return false;
                }
            }

            let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
            for block in blocks.values() {
                for successor in successor_ids(block) {
                    predecessors.entry(successor).or_default().push(block.id);
                }
            }
            let mut visited: HashSet<i32> = HashSet::new();
            let mut queue: VecDeque<i32> = VecDeque::new();
            if let Some(direct_preds) = predecessors.get(&later.block) {
                for pred in direct_preds {
                    if *pred != earlier.block && visited.insert(*pred) {
                        queue.push_back(*pred);
                    }
                }
            }
            while let Some(current) = queue.pop_front() {
                if current == later.block {
                    // 若存在不经 earlier.Block 绕回 later.Block 的环，则 later.Index 及之后的写也会在下一圈到达 later.Index。
                    for statement in later_block
                        .statements
                        .iter()
                        .skip(later.index.max(0) as usize)
                    {
                        if assigns_local(statement, id) {
                            return false;
                        }
                    }
                } else if let Some(mid_block) = blocks.get(&current) {
                    for statement in mid_block.statements.iter() {
                        if assigns_local(statement, id) {
                            return false;
                        }
                    }
                }
                if let Some(preds) = predecessors.get(&current) {
                    for pred in preds {
                        if *pred != earlier.block && visited.insert(*pred) {
                            queue.push_back(*pred);
                        }
                    }
                }
            }
            true
        }
        _ => false,
    }
}

fn assigns_local(statement: &SemanticStatement, target_id: i32) -> bool {
    match &statement.kind {
        SemanticStatementKind::Assign { target, .. } => local_id_of(target) == Some(target_id),
        _ => false,
    }
}

fn successor_ids(block: &SemanticBlock) -> Vec<i32> {
    let mut result: Vec<i32> = block.exception_successors.iter().copied().collect();
    match block.statements.last().map(|statement| &statement.kind) {
        Some(SemanticStatementKind::Branch { target_block }) => {
            result.push(*target_block);
        }
        Some(SemanticStatementKind::ConditionalBranch {
            true_block,
            false_block,
            ..
        }) => {
            result.push(*true_block);
            result.push(*false_block);
        }
        _ => {}
    }
    result
}

fn assigned_parameter_index(index: i32, blocks: &Blocks) -> bool {
    blocks.values().flat_map(|block| block.statements.iter()).any(|statement| {
        matches!(
            &statement.kind,
            SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Parameter { index: written, .. } if *written == index)
        )
    })
}

/// `x + 常数` / `ptr.add(常数, x)` 里 x 是 `local` 本身时的步长。
fn step(value: &Arc<SemanticExpression>, local: i32) -> Option<i64> {
    let (operand, addend) = sum(value)?;
    if local_id_of(&operand) == Some(local) {
        Some(addend)
    } else {
        None
    }
}

fn sum(value: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, i64)> {
    match &value.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" || operator.as_ref() == "add" => {
            if let Some(constant) = const_of(right) {
                Some((left.clone(), constant))
            } else if let Some(constant) = const_of(left) {
                Some((right.clone(), constant))
            } else {
                None
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "-" || operator.as_ref() == "sub" => {
            const_of(right).map(|constant| (left.clone(), -constant))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if (name.as_ref() == "ptr.add" || name.as_ref() == "arm64.add")
            && arguments.len() == 2 =>
        {
            if let Some(constant) = const_of(&arguments[0]) {
                Some((arguments[1].clone().into(), constant))
            } else {
                const_of(&arguments[1]).map(|constant| (arguments[0].clone().into(), constant))
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if (name.as_ref() == "ptr.subtract" || name.as_ref() == "arm64.sub")
            && arguments.len() == 2 =>
        {
            const_of(&arguments[1]).map(|constant| (arguments[0].clone().into(), -constant))
        }
        // 前 / 后变址访存的回写值（`str s0, [p], #4` 之后的 p）：基址 + 立即数。
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
        ) && arguments.len() == 2 =>
        {
            const_of(&arguments[1]).map(|constant| (arguments[0].clone().into(), constant))
        }
        _ => None,
    }
}

/// `arr + v`（`ptr.add` 或加法，顺序不限）：v 是一个局部（不是数组），arr 是托管数组。
fn offset_use(
    value: &Arc<SemanticExpression>,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    let pair: Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = match &value.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
            Some((arguments[0].clone().into(), arguments[1].clone().into()))
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" || operator.as_ref() == "add" => {
            Some((left.clone(), right.clone()))
        }
        _ => None,
    };
    let (left, right) = pair?;
    let is_offset = |expr: &Arc<SemanticExpression>| {
        is_local(expr) && ManagedArrayType::try_element(&expr.ty).is_none()
    };
    let is_array =
        |expr: &Arc<SemanticExpression>| ManagedArrayType::try_element(&expr.ty).is_some();
    if is_offset(&left) && is_array(&right) {
        Some((right, left))
    } else if is_offset(&right) && is_array(&left) {
        Some((left, right))
    } else {
        None
    }
}

/// `base + (n0 << k)` / `base + n0·s`（顺序不限）：n0 是局部，base 是 `arr + c`，或定义是 `arr + c` 的局部
/// （提到循环外的数据指针 `x26 = 32 + arr`）。那个局部只赋一次，或者它自己也是游标、在同一块里紧挨着先置了初值
/// （`p = &a[0].z; q = p + j·12`：tr LTUtility.reverse 两端往中间走，q 从 p 的初值算出）。
fn symbolic_base(
    init: &Assignment,
    assignments: &Assignments,
) -> Option<(Arc<SemanticExpression>, i64, Arc<SemanticExpression>, i64)> {
    let pair: Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = match &init.value.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" || operator.as_ref() == "add" => {
            Some((left.clone(), right.clone()))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
            Some((arguments[0].clone().into(), arguments[1].clone().into()))
        }
        _ => None,
    };
    let (left, right) = pair?;
    for (basis, scaled) in [(left.clone(), right.clone()), (right, left)] {
        let Some((index, scale)) = scaled_local(&scaled) else {
            continue;
        };
        let base = array_base(&basis).or_else(|| {
            let holder_id = local_id_of(&basis)?;
            let defined = assignments.get(&holder_id)?;
            if defined.len() == 1 {
                array_base(&defined[0].value)
            } else {
                defined
                    .iter()
                    .rev()
                    .find(|definition| {
                        definition.block == init.block && definition.index < init.index
                    })
                    .and_then(|near| array_base(&near.value))
            }
        });
        if let Some((array, start)) = base {
            return Some((array, start, index, scale));
        }
    }
    None
}

/// 内层游标从外层游标起步：`q = p; j = k; while (…) { …; q -= 44; j--; }`，p、k 是外层循环里同步前进的游标与计数器
/// （ootii RaycastExt.Sort 的插入排序：外层 `p = &a[0]`、`k = 2` 每轮各进一格，内层从 `&a[k − 2]` 往回扫）。
/// 外层里 p = arr + c0 + s·(n + aₚ)、k = k0 + t·(n + aₖ)（n 是外层已走完的轮数，aₚ / aₖ 是这一轮到起步那一点各前进了几次），
/// s = t·体积时 p = arr + (c0 − 体积·k0 + s·(aₚ − aₖ)) + 体积·k：与 `SymbolicBase` 同一种初值，内层计数器从 k 起步时成立。
/// p 的认法与 `TryInduction` 相同（循环外 `arr + c0`、循环里每轮前进一次）；起步那一点在外层这一层（不在别的内层循环里），
/// 每个前进要么在它之前、要么在它之后（支配），这一轮的进度才说得清。每个和 p 同步的外层计数器各给一个候选。
fn outer_cursor_bases(
    init: &Assignment,
    assignments: &Assignments,
    blocks: &Blocks,
    dominators: &SemanticDominators,
    loops: &[NaturalLoop],
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Vec<(Arc<SemanticExpression>, i64, Arc<SemanticExpression>, i64)> {
    let mut found = Vec::new();
    let Some(outer) = local_id_of(&init.value) else {
        return found;
    };
    let Some(outer_list) = assignments.get(&outer) else {
        return found;
    };
    if outer_list.len() != 2 {
        return found;
    }
    let step_assignment = outer_list
        .iter()
        .find(|item| advance(item, outer, assignments, dominators).is_some_and(|(s, _, _)| s != 0))
        .cloned();
    let start_assignment = outer_list
        .iter()
        .find(|item| {
            step_assignment
                .as_ref()
                .is_none_or(|found| !same_assignment(item, found))
        })
        .cloned();
    let (Some(step_assignment), Some(start_assignment)) = (step_assignment, start_assignment)
    else {
        return found;
    };
    let Some((stride, temporary, copies)) =
        advance(&step_assignment, outer, assignments, dominators)
    else {
        return found;
    };
    let Some(natural) = innermost_loop(step_assignment.block, loops) else {
        return found;
    };
    let header = natural.header;
    let latches = natural.latches.clone();
    let Some((array, origin)) = array_base(&start_assignment.value) else {
        return found;
    };
    let declared = match ManagedArrayType::try_element(&array.ty) {
        Some(declared) => declared,
        None => return found,
    };
    let element = normalize(&declared, lookup, context);
    let size = element_size(&element, lookup, context);
    if !inside(
        temporary.as_ref(),
        &copies,
        &step_assignment,
        header,
        dominators,
        blocks,
    ) || !outside(start_assignment.block, header, dominators)
        || !latches
            .iter()
            .all(|latch| dominators.dominates(step_assignment.block, *latch))
        || !(invariant(&array, header, assignments, dominators) || pure(&array))
        || size <= 0
        || !dominators.dominates(header, init.block)
        || !same_level(init.block, header, loops)
    {
        return found;
    }
    let Some(pointer_advanced) =
        progress_assignment(&step_assignment, init, dominators, header, blocks)
    else {
        return found;
    };

    for (counter, counter_list) in assignments.iter() {
        if *counter == outer || counter_list.len() != 2 {
            continue;
        }
        let counter_step = counter_list
            .iter()
            .find(|item| {
                advance(item, *counter, assignments, dominators).is_some_and(|(s, _, _)| s != 0)
            })
            .cloned();
        let counter_init = counter_list
            .iter()
            .find(|item| {
                counter_step
                    .as_ref()
                    .is_none_or(|found| !same_assignment(item, found))
            })
            .cloned();
        let (Some(counter_step), Some(counter_init)) = (counter_step, counter_init) else {
            continue;
        };
        let Some((increment, counter_temporary, counter_copies)) =
            advance(&counter_step, *counter, assignments, dominators)
        else {
            continue;
        };
        let Some(counter_start) = const_of(&counter_init.value) else {
            continue;
        };
        let Some(counter_advanced) =
            progress_assignment(&counter_step, init, dominators, header, blocks)
        else {
            continue;
        };
        let counter_local = match &blocks
            .get(&counter_step.block)
            .and_then(|block| block.statements.get(counter_step.index as usize))
            .map(|statement| &statement.kind)
        {
            Some(SemanticStatementKind::Assign { target, .. }) if is_local(target) => {
                target.clone()
            }
            _ => continue,
        };
        if stride != increment * size
            || !inside(
                counter_temporary.as_ref(),
                &counter_copies,
                &counter_step,
                header,
                dominators,
                blocks,
            )
            || !outside(counter_init.block, header, dominators)
            || enclosing_header(counter_init.block, loops)
                != enclosing_header(start_assignment.block, loops)
            || !same_level(counter_step.block, header, loops)
            || !latches
                .iter()
                .all(|latch| dominators.dominates(counter_step.block, *latch))
        {
            continue;
        }
        found.push((
            array.clone(),
            origin - size * counter_start
                + stride * (i64::from(pointer_advanced) - i64::from(counter_advanced)),
            counter_local,
            size,
        ));
    }
    found
}

/// 这一轮里一次前进在 `point` 之前执行了几次：前进在它之前（同块靠前或支配它）为 1；从前进那句不经循环头走不到它
/// （它在前进之前，或在前进走不到的一臂上：ProcessGrounding 的内层起步在 `if (i + 1 < n)` 里，外层的前进在 if 之后）为 0；说不清为 null。
/// 两处都在同一层循环里（不在内层循环里），一轮里各只经过一次。
fn progress_assignment(
    advance_assignment: &Assignment,
    point: &Assignment,
    dominators: &SemanticDominators,
    header: i32,
    blocks: &Blocks,
) -> Option<i32> {
    if precedes(advance_assignment, point, dominators) {
        return Some(1);
    }
    if precedes(point, advance_assignment, dominators) {
        return Some(0);
    }
    // 从前进那句往后、不经循环头能不能走到这一点。
    if advance_assignment.block == point.block {
        return if point.index > advance_assignment.index {
            None
        } else {
            Some(0)
        };
    }
    let mut seen: HashSet<i32> = HashSet::from([advance_assignment.block]);
    let mut pending: Vec<i32> = vec![advance_assignment.block];
    while let Some(current) = pending.pop() {
        let block = blocks.get(&current)?;
        for successor in SemanticReachability::successors(block) {
            if successor == point.block {
                return None;
            }
            if successor != header && seen.insert(successor) {
                pending.push(successor);
            }
        }
    }
    Some(0)
}

/// `n << k` / `n * s` / `s * n` 里的局部 n（剥掉只改宽度的扩展）与倍数。
fn scaled_local(value: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, i64)> {
    match &value.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "<<" => {
            let amount = const_of(right)?;
            if !(0..32).contains(&amount) {
                return None;
            }
            let shifted = widened(left)?;
            Some((shifted, 1i64 << amount))
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "*" || operator.as_ref() == "mul" => {
            if let Some(times) = const_of(right) {
                let multiplied = widened(left)?;
                Some((multiplied, times))
            } else if let Some(times) = const_of(left) {
                let multiplied = widened(right)?;
                Some((multiplied, times))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn widened(value: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    match &value.kind {
        SemanticExpressionKind::Local { .. } => Some(value.clone()),
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(operator.as_ref(), "sign_extend" | "zero_extend") && is_local(operand) =>
        {
            Some(operand.clone())
        }
        _ => None,
    }
}

/// 从 `from` 那次赋值之后顺着无条件跳转走到 `to` 那次赋值，路上没有给局部 `local` 赋值：
/// 两处读到的是同一个值。路上碰到条件分支、返回或走了 8 块还没到，都不算。
fn unchanged_local(local: i32, from: &Assignment, to: &Assignment, blocks: &Blocks) -> bool {
    let mut block_id = from.block;
    let mut index = from.index + 1;
    for _hop in 0..8 {
        let Some(block) = blocks.get(&block_id) else {
            return false;
        };
        let mut jumped = false;
        while index >= 0 && (index as usize) < block.statements.len() {
            if block_id == to.block && index == to.index {
                return true;
            }
            match &block.statements[index as usize].kind {
                SemanticStatementKind::Assign { target, .. }
                    if local_id_of(target) == Some(local) =>
                {
                    return false;
                }
                SemanticStatementKind::Branch { target_block } => {
                    block_id = *target_block;
                    jumped = true;
                    break;
                }
                SemanticStatementKind::ConditionalBranch { .. }
                | SemanticStatementKind::Return { .. }
                | SemanticStatementKind::IndirectBranch { .. } => {
                    return false;
                }
                _ => {}
            }
            index += 1;
        }
        if !jumped {
            return false;
        }
        index = 0;
    }
    false
}

/// `arr + c0`，arr 的类型是托管数组。
fn array_base(value: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, i64)> {
    let (operand, start) = sum(value)?;
    if ManagedArrayType::try_element(&operand.ty).is_some() {
        Some((operand, start))
    } else {
        None
    }
}

/// 数组基址在循环里不变：形参、或只赋一次且定义在循环外的局部。
fn invariant(
    array: &Arc<SemanticExpression>,
    header: i32,
    assignments: &Assignments,
    dominators: &SemanticDominators,
) -> bool {
    match &array.kind {
        SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Local { id, .. } => assignments
            .get(id)
            .is_some_and(|list| list.len() == 1 && outside(list[0].block, header, dominators)),
        _ => false,
    }
}

/// 数组类型名只说出元素的类型键；是不是值类型要问 metadata。
fn normalize(
    element: &TypeConstraint,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> TypeConstraint {
    if let TypeConstraint::ManagedReference {
        ty: Some(key),
        evidence,
    } = element
        && lookup.is_value_type(key, Some(context)) == Some(true)
    {
        TypeConstraint::ManagedValue {
            ty: key.clone(),
            evidence: evidence.clone(),
        }
    } else {
        element.clone()
    }
}

fn element_size(
    element: &TypeConstraint,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> i64 {
    match element {
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
        TypeConstraint::Integer { width: 1, .. } => 1,
        TypeConstraint::Integer { width, .. } => i64::from(width / 8),
        TypeConstraint::Float { width, .. } => i64::from(width / 8),
        TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
            TypeConstraint::Integer { width, .. } => i64::from(width / 8),
            _ => 0,
        },
        TypeConstraint::ManagedValue { ty, .. } => {
            let size = lookup.unboxed_instance_size(ty, Some(context));
            match size {
                Some(size) if size > 0 => i64::from(size),
                _ => primitive_value_size(ty),
            }
        }
        _ => 0,
    }
}

/// Rust 侧 `unboxed_instance_size` 对基元值类型答不出时的布局兜底（与元素体积表一致）。
fn primitive_value_size(key: &TypeKey) -> i64 {
    if key.namespace.as_ref() != "System" {
        return 0;
    }
    match key.name.as_ref() {
        "Boolean" | "Byte" | "SByte" => 1,
        "Char" | "Int16" | "UInt16" => 2,
        "Int32" | "UInt32" | "Single" => 4,
        "Int64" | "UInt64" | "Double" | "IntPtr" | "UIntPtr" => 8,
        "Decimal" => 16,
        _ => 0,
    }
}

struct Folding<'a> {
    inductions: IndexMap<i32, Induction>,
    holders: IndexMap<i32, Assignment>,
    derived: IndexMap<i32, (Arc<SemanticExpression>, i64)>,
    joined: IndexMap<i32, Vec<(Arc<SemanticExpression>, i64, Assignment)>>,
    single: IndexMap<i32, Assignment>,
    counters: IndexMap<i32, Counter>,
    loops: Vec<NaturalLoop>,
    dominators: SemanticDominators,
    blocks: Blocks,
    lookup: &'a dyn IInstanceFieldLookup,
    context: TypeKey,
    folded: Cell<i32>,
    used: RefCell<HashSet<i32>>,
    sunk: RefCell<IndexMap<i32, Vec<SemanticStatement>>>,
    reach_cache: RefCell<IndexMap<(i32, i32), HashSet<i32>>>,
}

impl<'a> Folding<'a> {
    fn rewrite(
        &self,
        statement: &SemanticStatement,
        block: i32,
        index: i32,
    ) -> Vec<SemanticStatement> {
        if let Some(closed) = self.copied_cursor(statement, block, index) {
            self.folded.set(self.folded.get() + 1);
            return vec![closed];
        }

        let count = Cell::new(0i32);
        let mapped = SemanticExpressionMap::map_statement(statement, &|expression| {
            // 读：位移与宽度正好是元素本身或元素布局里的一个字段时写成它。
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && matches!(name.as_ref(), "load.unknown" | "load.compound")
                && (arguments.len() == 1 || arguments.len() == 2)
                && let Some((element, within)) = self.address(&arguments[..], block, index, false)
                && let Some(source) = self
                    .load(&expression, &element, within)
                    .or_else(|| self.readdressed_load(&expression, &element, within))
            {
                count.set(count.get() + 1);
                return source;
            }

            // 前面已按「数组 + 常数下标」认出、数组却还是地址和的元素（`(arr + v)[k]`）：
            // 它在 arr + v + 头 + k·体积 那一格，同一套地址算法。
            if let SemanticExpressionKind::ArrayElement {
                array: through,
                index: subscript_expr,
                second: None,
                extra_indices,
                ..
            } = &expression.kind
                && extra_indices.is_empty()
                && (offset_use(through).is_some()
                    || matches!(&through.kind, SemanticExpressionKind::Local { id, .. } if self.holders.contains_key(id)))
                && let Some(subscript) = const_of(subscript_expr)
                && let Some(declared) = ManagedArrayType::try_element(&through.ty)
            {
                let size = element_size(
                    &normalize(&declared, self.lookup, &self.context),
                    self.lookup,
                    &self.context,
                );
                if size > 0
                    && let Some((target, within)) = self.address(
                        &[
                            (**through).clone(),
                            (*constant64(ARRAY_HEADER + subscript * size, &expression.evidence))
                                .clone(),
                        ],
                        block,
                        index,
                        false,
                    )
                    && within == 0
                {
                    count.set(count.get() + 1);
                    return target;
                }
            }

            // 值类型的实例方法 / 属性以元素地址作 this（`Keyframe.get_inTangent(&keys[i])`），
            // 字段访问以元素地址作接收者：地址恰在某一格的起点（格内位移 0）、那一格正是方法 / 字段所属的值类型时，就是这一格。
            if let SemanticExpressionKind::Call {
                method,
                receiver: Some(receiver),
                ..
            } = &expression.kind
                && let Some(callee) = method.as_ref()
            {
                let declaring = expression
                    .declaring_instance()
                    .unwrap_or_else(|| callee.declaring_type.clone());
                if let Some(self_element) = self.element(receiver, &declaring, block, index) {
                    count.set(count.get() + 1);
                    return Arc::new(with_call_receiver(&expression, self_element));
                }
            }

            if let SemanticExpressionKind::Field {
                key,
                receiver: Some(owner),
                is_static,
            } = &expression.kind
                && let Some(holder) = self.element(owner, &key.declaring_type, block, index)
            {
                count.set(count.get() + 1);
                return Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: Some(holder),
                        is_static: *is_static,
                    },
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ));
            }

            // 元素地址作 ref / out 实参：clang 把 `float.TryParse(s, style, culture, out values[i])` 里的 &values[i]
            // 强度削减成与 i 同步前进的指针。形参声明是 T 的 byref、地址恰在某一格 T 上时，实参就是那一格（发射按形参写 out / ref）。
            if let SemanticExpressionKind::Call {
                parameter_types, ..
            } = &expression.kind
                && !parameter_types.is_empty()
                && let Some(by_ref_arguments) = self.by_ref_arguments(&expression, block, index)
            {
                count.set(count.get() + 1);
                return Arc::new(with_call_arguments(&expression, by_ref_arguments));
            }

            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "call.memcpy"
                && arguments.len() >= 3
                && let Some(copy_arguments) = self.copy_addresses(&expression, block, index)
            {
                count.set(count.get() + 1);
                return Arc::new(with_intrinsic_arguments(&expression, copy_arguments));
            }

            expression
        });

        if let SemanticStatementKind::StoreIntrinsic { name, .. } = &mapped.kind
            && matches!(name.as_ref(), "store.unknown" | "store.compound")
            && let Some(replaced) = self.store(&mapped, block, index)
        {
            self.folded.set(self.folded.get() + count.get() + 1);
            return replaced;
        }

        if let SemanticStatementKind::StoreIntrinsic { name, .. } = &mapped.kind
            && matches!(name.as_ref(), "store.unknown" | "store.compound")
            && index == 0
            && self.sink(&mapped, block)
        {
            self.folded.set(self.folded.get() + count.get() + 1);
            return Vec::new();
        }

        self.folded.set(self.folded.get() + count.get());
        vec![if count.get() == 0 {
            statement.clone()
        } else {
            mapped
        }]
    }

    /// 编译器把几个分支里各自的一次写合并到汇合之后（`str s0, [x8, #4]`，x8 在各前驱里指向不同的格）：
    /// 这次写是汇合块的第一句、每个前驱都无条件跳到这里、各自给地址局部赋过一次值时，把写按路放回各前驱的末尾——
    /// 写之前什么都没执行，挪过去不改变任何先后。每一路都得单独认出那一格，否则不动。
    fn sink(&self, store: &SemanticStatement, block: i32) -> bool {
        let (arguments, _access_width, evidence) = match &store.kind {
            SemanticStatementKind::StoreIntrinsic {
                arguments,
                access_width,
                ..
            } => (arguments.clone(), *access_width, store.evidence.clone()),
            _ => return false,
        };
        let Some(address_start) = address_start(&store) else {
            return false;
        };
        let Some(joined_id) = local_id_of(&arguments[address_start]) else {
            return false;
        };
        let Some(routes) = self.joined.get(&joined_id).cloned() else {
            return false;
        };
        let mut displacement = 0i64;
        if arguments.len() - address_start == 2 {
            match const_of(&arguments[arguments.len() - 1]) {
                Some(value) => displacement = value,
                None => return false,
            }
        }
        let incoming: Vec<i32> = self
            .blocks
            .values()
            .filter(|candidate| SemanticReachability::successors(candidate).contains(&block))
            .map(|candidate| candidate.id)
            .collect();
        if incoming.len() < 2 || incoming.len() != routes.len() {
            return false;
        }
        let mut plan: Vec<(i32, Vec<SemanticStatement>)> = Vec::new();
        for predecessor in &incoming {
            let Some(pred_block) = self.blocks.get(predecessor) else {
                return false;
            };
            let statements = &pred_block.statements;
            if routes
                .iter()
                .filter(|route| route.2.block == *predecessor)
                .count()
                != 1
                || statements.is_empty()
                || !matches!(
                    statements.last().map(|statement| &statement.kind),
                    Some(SemanticStatementKind::Branch { target_block }) if *target_block == block
                )
            {
                return false;
            }
            let Some((element, within)) = self.route(
                &routes,
                displacement,
                *predecessor,
                statements.len() as i32 - 1,
                Some(*predecessor),
            ) else {
                return false;
            };
            let Some(assigns) = self.store_into(store, address_start, &element, within) else {
                return false;
            };
            let _ = &evidence;
            plan.push((*predecessor, assigns));
        }
        {
            let mut sunk = self.sunk.borrow_mut();
            for (predecessor, assigns) in plan {
                sunk.entry(predecessor).or_default().extend(assigns);
            }
        }
        true
    }

    /// byref 形参上的实参换成它指着的那一格：格的宽度取形参指向的类型（基元按宽度，值类型按 metadata 体积，引用 8 字节），
    /// 落到的那一格类型也得正是它。一个都换不了时返回 null。
    fn by_ref_arguments(
        &self,
        call: &Arc<SemanticExpression>,
        block: i32,
        index: i32,
    ) -> Option<Arc<[SemanticExpression]>> {
        let (arguments, parameter_types) = match &call.kind {
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => (arguments.clone(), parameter_types.clone()),
            _ => return None,
        };
        let mut rewritten: Option<Vec<SemanticExpression>> = None;
        let limit = arguments.len().min(parameter_types.len());
        for position in 0..limit {
            let pointee = match &parameter_types[position] {
                TypeConstraint::ManagedByRef {
                    ty: Some(pointee), ..
                } => pointee.clone(),
                _ => continue,
            };
            let Some((element, within)) =
                self.address(&[arguments[position].clone()], block, index, false)
            else {
                continue;
            };
            let width = element_size(
                &normalize(
                    &ManagedArrayType::constraint_of(&pointee, &call.evidence),
                    self.lookup,
                    &self.context,
                ),
                self.lookup,
                &self.context,
            );
            if width <= 0 {
                continue;
            }
            let Some(slot) = self.slot(&element, within, width, &call.evidence) else {
                continue;
            };
            let Some(held) = ManagedArrayType::key_of(&slot.ty) else {
                continue;
            };
            if !TypeKey::same_definition(&held, &pointee) {
                continue;
            }
            rewritten.get_or_insert_with(|| arguments.to_vec())[position] = (*slot).clone();
        }
        rewritten.map(Arc::from)
    }

    /// 地址 `address` 恰是某一格 `ty` 值的起点时的那一格（含基元与枚举值类型，如 `skills[i].ToString()`）。
    fn element(
        &self,
        address: &Arc<SemanticExpression>,
        ty: &TypeKey,
        block: i32,
        index: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if ManagedArrayType::try_element(&address.ty).is_none() {
            return None;
        }
        let (element, within) = self.address(&[(**address).clone()], block, index, false)?;
        if within != 0
            || !matches!(
                element.ty,
                TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Enum { .. }
            )
        {
            return None;
        }
        let held = ManagedArrayType::key_of(&element.ty)?;
        if TypeKey::same_definition(&held, ty) {
            Some(element)
        } else {
            None
        }
    }

    /// 读：位移与宽度正好是元素本身或元素布局里的一个字段时写成它；对不上不动。宽度取自指令；
    /// 降层之后重建过的读没带宽度时，按读出值已定的标量类型（f32 是 4 字节……）。
    fn load(
        &self,
        load: &Arc<SemanticExpression>,
        element: &Arc<SemanticExpression>,
        within: i64,
    ) -> Option<Arc<SemanticExpression>> {
        let access_width = match &load.kind {
            SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } => *access_width,
            _ => 0,
        };
        let width = if access_width > 0 {
            i64::from(access_width)
        } else {
            i64::from(Self::scalar_width(&load.ty))
        };
        if width <= 0 {
            return None;
        }
        self.slot(element, within, width, &load.evidence)
    }

    fn scalar_width(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Float { width, .. } if *width == 32 || *width == 64 => width / 8,
            TypeConstraint::Integer { width, .. } if matches!(*width, 8 | 16 | 32 | 64) => {
                width / 8
            }
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            _ => 0,
        }
    }

    /// 写：单值写对上一个字段就是那次赋值；成对写（stp）按 lane 宽（指令总宽 / 路数）逐路对上相邻字段，
    /// 拆成逐字段赋值。任何一路对不上都不动。
    fn store(
        &self,
        store: &SemanticStatement,
        block: i32,
        index: i32,
    ) -> Option<Vec<SemanticStatement>> {
        let address_start = address_start(store)?;
        let arguments = match &store.kind {
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments.clone(),
            _ => return None,
        };
        let (element, within) = self.address(&arguments[address_start..], block, index, false)?;
        self.store_into(store, address_start, &element, within)
            .or_else(|| self.readdressed(store, address_start, &element, within))
    }

    /// 认出了落在哪一格、却折不成逐字段赋值的写（一次写跨好几个字段：tr LeanAudio 的 `str q0, [p], #28` 把 Keyframe 开头四个 float
    /// 整段写下，值是源那几个字节的寄存器像；`str x9, [p, #16]` 一次写 m_WeightedMode 与 m_InWeight）：地址换成规范的元素地址
    /// `arr + i·体积`、位移 `32 + 格内位移`，与 memcpy 两端同一种写法（`CopyAddresses`）。游标从此不再被用到，
    /// 按叶子字段切宽写交给语义阶段末尾的 SliceLeftoverStores。写得整段落在这一格里。
    fn readdressed(
        &self,
        store: &SemanticStatement,
        address_start: usize,
        element: &Arc<SemanticExpression>,
        within: i64,
    ) -> Option<Vec<SemanticStatement>> {
        let (name, arguments, access_width, value_count, zero_from) = match &store.kind {
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => (
                name.clone(),
                arguments.clone(),
                *access_width,
                *value_count,
                *zero_from,
            ),
            _ => return None,
        };
        let (cell_array, cell_index) = match &element.kind {
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second: None,
                extra_indices,
            } if extra_indices.is_empty() => (array.clone(), index.clone()),
            _ => return None,
        };
        let declared = ManagedArrayType::try_element(&cell_array.ty)?;
        let size = element_size(
            &normalize(&declared, self.lookup, &self.context),
            self.lookup,
            &self.context,
        );
        if size <= 0 || access_width <= 0 || within < 0 || within + i64::from(access_width) > size {
            return None;
        }
        let evidence = store.evidence.clone();
        let integer = integer64(&evidence);
        let address = binary_expr(
            "+",
            cell_array,
            binary_expr(
                "*",
                cell_index,
                constant_expr(size, integer.clone(), evidence.clone()),
                integer.clone(),
                evidence.clone(),
            ),
            arguments[address_start].ty.clone(),
            evidence.clone(),
        );
        let mut new_arguments: Vec<SemanticExpression> = arguments[..address_start].to_vec();
        new_arguments.push((*address).clone());
        new_arguments.push((*constant64(ARRAY_HEADER + within, &evidence)).clone());
        Some(vec![SemanticStatement {
            kind: SemanticStatementKind::StoreIntrinsic {
                name,
                arguments: Arc::from(new_arguments),
                access_width,
                value_count,
                zero_from,
            },
            evidence,
        }])
    }

    /// 认出了落在哪一格、却对不上单个字段的读（一次读跨好几个字段：ootii RaycastExt.Sort 经游标 `ldp q1, q2, [p]` 整段搬 RaycastHit 的前 32 字节、
    /// `ldur q0, [p, #28]` 搬后 16 字节）：地址换成规范的元素地址，与 `Readdressed` 的写同一种写法。游标从此不再被这一句用到，
    /// 整颗元素经栈上临时格的拷贝（`t = a[j]; a[j + 1] = t`）交给后面按地址认值类型拷贝的趟。读得整段落在这一格里。
    fn readdressed_load(
        &self,
        load: &Arc<SemanticExpression>,
        element: &Arc<SemanticExpression>,
        within: i64,
    ) -> Option<Arc<SemanticExpression>> {
        let (cell_array, cell_index) = match &element.kind {
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second: None,
                extra_indices,
            } if extra_indices.is_empty() => (array.clone(), index.clone()),
            _ => return None,
        };
        let declared = ManagedArrayType::try_element(&cell_array.ty)?;
        let size = element_size(
            &normalize(&declared, self.lookup, &self.context),
            self.lookup,
            &self.context,
        );
        let (access_width, arguments) = match &load.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                access_width,
                arguments,
                ..
            } if !arguments.is_empty() => (*access_width, arguments.clone()),
            _ => return None,
        };
        if size <= 0 || access_width <= 0 || within < 0 || within + i64::from(access_width) > size {
            return None;
        }
        let evidence = load.evidence.clone();
        let integer = integer64(&evidence);
        let address = binary_expr(
            "+",
            cell_array,
            binary_expr(
                "*",
                cell_index,
                constant_expr(size, integer.clone(), evidence.clone()),
                integer.clone(),
                evidence.clone(),
            ),
            arguments[0].ty.clone(),
            evidence.clone(),
        );
        Some(Arc::new(with_intrinsic_arguments(
            load,
            Arc::from(vec![
                (*address).clone(),
                (*constant64(ARRAY_HEADER + within, &evidence)).clone(),
            ]),
        )))
    }

    fn store_into(
        &self,
        store: &SemanticStatement,
        address_start: usize,
        element: &Arc<SemanticExpression>,
        within: i64,
    ) -> Option<Vec<SemanticStatement>> {
        let (arguments, access_width) = match &store.kind {
            SemanticStatementKind::StoreIntrinsic {
                arguments,
                access_width,
                ..
            } => (arguments.clone(), *access_width),
            _ => return None,
        };
        if address_start == 0 || address_start > arguments.len() {
            return None;
        }
        let values = &arguments[..address_start];
        let lane_width = access_width / values.len() as i32;
        let mut assigns: Vec<SemanticStatement> = Vec::with_capacity(values.len());
        for (lane, value) in values.iter().enumerate() {
            let destination = match self.slot(
                element,
                within + lane as i64 * i64::from(lane_width),
                i64::from(lane_width),
                &store.evidence,
            ) {
                Some(destination) => destination,
                None => {
                    return if values.len() == 1 {
                        self.leading(
                            element,
                            within,
                            lane_width,
                            &Arc::new(value.clone()),
                            &store.evidence,
                        )
                    } else {
                        None
                    };
                }
            };
            assigns.push(assign_statement(
                destination,
                Arc::new(value.clone()),
                store.evidence.clone(),
            ));
        }
        Some(assigns)
    }

    /// 一颗整值只写了寄存器里的前几个字节（tr LTUtility.reverse 的 `stur d1, [q, #-8]` 把左端 Vector3 的 xy 写到右端、z 另写一次）：
    /// 值与目的那一格是同一个值类型、从格首写起时，就是落在这几个字节里的各字段逐个赋值。有字段跨过写宽就不动。
    fn leading(
        &self,
        element: &Arc<SemanticExpression>,
        within: i64,
        width: i32,
        value: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Option<Vec<SemanticStatement>> {
        let value_type = match &value.ty {
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            _ => return None,
        };
        let size = element_size(&value.ty, self.lookup, &self.context);
        if size <= 0 || i64::from(width) >= size {
            return None;
        }
        let destination = self.slot(element, within, size, evidence)?;
        let held = match &destination.ty {
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            _ => return None,
        };
        if !TypeKey::same_definition(&held, &value_type) {
            return None;
        }
        let fields = self
            .lookup
            .value_type_instance_fields(&value_type, Some(&self.context))?;
        let mut assigns = Vec::new();
        for field in fields.iter() {
            let field_width = self.field_width(&field.ty);
            let offset = i64::from(field.offset);
            if field_width <= 0 || offset >= i64::from(width) {
                continue;
            }
            if offset + field_width > i64::from(width) {
                return None;
            }
            let dest_field = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: Some(destination.clone()),
                    is_static: false,
                },
                field.ty.clone(),
                evidence.clone(),
            ));
            let value_field = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: Some(value.clone()),
                    is_static: false,
                },
                field.ty.clone(),
                evidence.clone(),
            ));
            assigns.push(assign_statement(dest_field, value_field, evidence.clone()));
        }
        if assigns.is_empty() {
            None
        } else {
            Some(assigns)
        }
    }

    fn field_width(&self, ty: &TypeConstraint) -> i64 {
        element_size(
            &normalize(ty, self.lookup, &self.context),
            self.lookup,
            &self.context,
        )
    }

    /// 访存地址实参（指针，或指针 ± 常数，再加可选的常数位移）→ arr[i + d] 与格内位移。
    fn address(
        &self,
        parts: &[SemanticExpression],
        block: i32,
        index: i32,
        same_round: bool,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        if parts.is_empty() {
            return None;
        }
        let mut displacement = 0i64;
        let mut pointer = Arc::new(parts[0].clone());
        let mut scaled_extra: Option<Arc<SemanticExpression>> = None;
        if parts.len() == 2 {
            if let Some(value) = const_of(&parts[1]) {
                displacement = value;
            } else {
                // 寄存器位移的读（`ldr x, [arr, xv]`）：第二路是字节位移，地址就是 arr + v。
                pointer = Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("ptr.add"),
                        arguments: Arc::from(vec![parts[0].clone(), parts[1].clone()]),
                        access: None,
                        is_slot_address: false,
                        access_width: 0,
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::new()),
                        argument_registers: Arc::from(Vec::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    parts[0].ty.clone(),
                    parts[0].evidence.clone(),
                ));
                displacement = 0;
                // 游标再加按元素体积放大的下标（ObjectBreak.SetupMeshBreaks：外层 p = cols + 40、每轮 += 8，内层
                // `ldr x1, [p, j, lsl #3]`）：是 p 那一格之后的第 j 格。
                if let Some(cursor_id) = local_id_of(&parts[0])
                    && let Some(cursor) = self.inductions.get(&cursor_id)
                    && !cursor.offset
                    && let Some(further) = scaled_by(&parts[1], cursor.element_size)
                {
                    pointer = Arc::new(parts[0].clone());
                    scaled_extra = Some(further);
                }
            }
        } else if parts.len() != 1 {
            return None;
        }

        if let Some((operand, extra)) = sum(&pointer)
            && (is_local(&operand) || offset_use(&operand).is_some())
        {
            pointer = operand;
            displacement += extra;
        }

        // 持有者再加减常数存进另一个局部（`q = h - 300`）：就是 h 上的位移。
        if let Some(derived_id) = local_id_of(&pointer)
            && let Some(link) = self.derived.get(&derived_id).cloned()
        {
            pointer = link.0;
            displacement += link.1;
        }

        // 几条路各自 `q = h_k + c_k` 再汇合：按每一路的持有者各算一遍，落在同一格同一位移上才是它。
        if let Some(joined_id) = local_id_of(&pointer)
            && let Some(routes) = self.joined.get(&joined_id).cloned()
        {
            return self.agreed(&routes, displacement, block, index);
        }

        // `arr + v`：v 是整数偏移的归纳量，数组取自这里。地址先存进一个只赋值一次的局部再用时，
        // 偏移按那次赋值那一点的进度算（局部里是那一刻的 arr + v），下标仍按使用点。
        let (mut point_block, mut point_index) = (block, index);
        if let Some(holder_id) = local_id_of(&pointer)
            && let Some(holder) = self.holders.get(&holder_id)
        {
            pointer = holder.value.clone();
            point_block = holder.block;
            point_index = holder.index;
        }

        // 经临时量前进（`t = p + s; …; p = t`）时，汇合后的读常经 t 而不经 p（g2 TerrainGLBExporter.WriteVector3Buffer：
        // 回边块里 `p = t; x = load(t, -8)`）。t 就是 t 赋值那一点的 p 加 s：同持有者一样，前进按那一点算、下标按使用点。
        // t 得是这一轮算出的（从那一点不经循环头走得到使用点），否则差一轮。
        let mut through_temporary = false;
        if let Some(stepped_id) = local_id_of(&pointer)
            && let Some((step_cursor, stride, at)) = self.stepped(stepped_id)
        {
            pointer = step_cursor;
            displacement += stride;
            point_block = at.block;
            point_index = at.index;
            through_temporary = true;
        }

        let mut used: Option<Arc<SemanticExpression>> = None;
        if let Some((offset_array, offset_local)) = offset_use(&pointer) {
            used = Some(offset_array.clone());
            pointer = offset_local;
            // 数组那一侧是循环外先加了常数存进去的局部（`x27 = arr + 52`，ootii ProcessGrounding 的内层从第 1 格的 z 起算）：按那个数组加位移算。
            if let Some(used_id) = local_id_of(&used.clone().unwrap())
                && let Some(used_definition) = self.single.get(&used_id)
                && let Some((used_array, used_start)) = array_base(&used_definition.value)
            {
                used = Some(used_array);
                displacement += used_start;
            }
        }

        let local_id = local_id_of(&pointer)?;
        let mut induction = self.inductions.get(&local_id)?.clone();
        if !self.dominators.dominates(induction.header, block)
            || !self.dominators.dominates(induction.header, point_block)
        {
            return None;
        }
        if let Some(used_array) = &used
            && (point_block, point_index) != (block, index)
            && !self.stable(used_array)
            && !self.unchanged_expr(used_array, point_block, point_index, block, index)
        {
            return None;
        }
        let pointer_advanced = self.progress(
            &induction.pointer_step,
            induction.header,
            point_block,
            point_index,
        )?;
        let counter_advanced =
            self.progress(&induction.counter_step, induction.header, block, index)?;

        // 汇合的那几路：取地址那一点要在使用点的同一轮里（不经回边就走得到），否则进度的差不止一轮。
        if (same_round || through_temporary)
            && (point_block, point_index) != (block, index)
            && !(if point_block == block {
                point_index < index
            } else {
                self.reach(point_block, induction.header).contains(&block)
            })
        {
            return None;
        }

        if induction.offset {
            let used_array = used.clone()?;
            let declared = ManagedArrayType::try_element(&used_array.ty)?;
            let used_element = normalize(&declared, self.lookup, &self.context);
            let used_size = element_size(&used_element, self.lookup, &self.context);
            if used_size <= 0 || induction.stride != induction.counter_increment * used_size {
                return None;
            }
            induction.array = Some(used_array);
            induction.element = Some(used_element);
            induction.element_size = used_size;
        } else if used.is_some() {
            return None;
        }

        self.used.borrow_mut().insert(local_id);

        let relative = induction.start + displacement
            - ARRAY_HEADER
            - induction.element_size * induction.counter_start
            + induction.stride * (i64::from(pointer_advanced) - i64::from(counter_advanced));
        let delta = relative.div_euclid(induction.element_size);
        let within = relative - delta * induction.element_size;
        let evidence = induction.counter.evidence.clone();
        let mut subscript = if delta == 0 {
            induction.counter.clone()
        } else {
            binary_expr(
                if delta > 0 { "+" } else { "-" },
                induction.counter.clone(),
                constant_expr(delta.abs(), induction.counter.ty.clone(), evidence.clone()),
                induction.counter.ty.clone(),
                evidence.clone(),
            )
        };
        if let Some(extra) = scaled_extra {
            subscript = binary_expr(
                "+",
                subscript,
                extra,
                induction.counter.ty.clone(),
                evidence.clone(),
            );
        }
        if let Some(index_shift) = &induction.index_shift {
            subscript = binary_expr(
                "+",
                subscript,
                index_shift.clone(),
                induction.counter.ty.clone(),
                evidence.clone(),
            );
        }

        Some((
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: induction.array.clone()?,
                    index: subscript,
                    second: None,
                    extra_indices: Arc::from(Vec::new()),
                },
                induction.element.clone()?,
                evidence,
            )),
            within,
        ))
    }

    /// 游标（或游标加常数）原样抄进另一个局部：几条臂各选一个字段地址、汇合后只读 / 写一次（内联的 `knot[i][axis]`：
    /// LLVM 把各 case 的字段读合成「先选地址再读」，case 0 那一臂直接用强度削减出来的游标）。抄的那一点游标就是
    /// `arr + 下标·体积 + 头 + 格内位移`，按这一点的进度写成这个封闭式——值完全相同；后面认地址 φ / 元素的层才看得懂这一臂，
    /// 游标自己没人用了就随前进的那几句一起删掉（LSR 的逆变换对游标的每一处使用都成立，不只读写）。
    /// 游标自己的初值 / 前进 / 经临时量前进的那几句不动。
    fn copied_cursor(
        &self,
        statement: &SemanticStatement,
        block: i32,
        index: i32,
    ) -> Option<SemanticStatement> {
        let (target, copied) = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => (target.clone(), value.clone()),
            _ => return None,
        };
        let target_id = local_id_of(&target)?;
        let summed = sum(&copied)
            .map(|(operand, _)| operand)
            .unwrap_or_else(|| copied.clone());
        let cursor_id = local_id_of(&summed)?;
        if cursor_id == target_id {
            return None;
        }
        let induction = self.inductions.get(&cursor_id)?;
        if induction.offset {
            return None;
        }
        if let Some(temporary) = &induction.temporary
            && temporary.block == block
            && temporary.index == index
        {
            return None;
        }
        let (element, within) = self.address(&[(*copied).clone()], block, index, false)?;
        let (cell_array, cell_index) = match &element.kind {
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second: None,
                extra_indices,
            } if extra_indices.is_empty() => (array.clone(), index.clone()),
            _ => return None,
        };
        let declared = ManagedArrayType::try_element(&cell_array.ty)?;
        let size = element_size(
            &normalize(&declared, self.lookup, &self.context),
            self.lookup,
            &self.context,
        );
        if size <= 0 {
            return None;
        }
        let evidence = statement.evidence.clone();
        let integer = integer64(&evidence);
        let start = binary_expr(
            "+",
            cell_array,
            binary_expr(
                "*",
                cell_index,
                constant_expr(size, integer.clone(), evidence.clone()),
                integer.clone(),
                evidence.clone(),
            ),
            copied.ty.clone(),
            evidence.clone(),
        );
        let value = binary_expr(
            "+",
            start,
            constant_expr(ARRAY_HEADER + within, integer, evidence.clone()),
            copied.ty.clone(),
            evidence.clone(),
        );
        Some(assign_statement(target, value, evidence))
    }

    /// `il2cpp_codegen_memcpy(目的, 源, 体积)` 的源 / 目的恰在某一格的起点：写回成「数组 + 下标 × 体积 + 头」，交给值类型拷贝折叠按元素收
    /// （g3 Dreamteck Spline.Break：`memcpy(&t, points + v, 72)`，v 从 `at·72 + 32` 起每轮 +72，是 `points[i + at]`）。
    fn copy_addresses(
        &self,
        copy: &Arc<SemanticExpression>,
        block: i32,
        index: i32,
    ) -> Option<Arc<[SemanticExpression]>> {
        let arguments = match &copy.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments.clone(),
            _ => return None,
        };
        let mut rewritten: Option<Vec<SemanticExpression>> = None;
        for position in 0..2 {
            if position >= arguments.len() {
                continue;
            }
            let Some((element, within)) =
                self.address(&[arguments[position].clone()], block, index, false)
            else {
                continue;
            };
            if within != 0 {
                continue;
            }
            let (cell_array, cell_index) = match &element.kind {
                SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second: None,
                    extra_indices,
                } if extra_indices.is_empty() => (array.clone(), index.clone()),
                _ => continue,
            };
            let Some(declared) = ManagedArrayType::try_element(&cell_array.ty) else {
                continue;
            };
            let size = element_size(
                &normalize(&declared, self.lookup, &self.context),
                self.lookup,
                &self.context,
            );
            if size <= 0 {
                continue;
            }
            let evidence = copy.evidence.clone();
            let integer = integer64(&evidence);
            let rewritten_arg = binary_expr(
                "+",
                binary_expr(
                    "+",
                    cell_array,
                    binary_expr(
                        "*",
                        cell_index,
                        constant_expr(size, integer.clone(), evidence.clone()),
                        integer.clone(),
                        evidence.clone(),
                    ),
                    arguments[position].ty.clone(),
                    evidence.clone(),
                ),
                constant_expr(ARRAY_HEADER, integer, evidence.clone()),
                arguments[position].ty.clone(),
                evidence,
            );
            rewritten.get_or_insert_with(|| arguments.to_vec())[position] =
                (*rewritten_arg).clone();
        }
        rewritten.map(Arc::from)
    }

    /// 比对用：把计数器换成与它等价的那一个（初值、步长、循环头、置初值的那层都相同，在这一点进度也相同），
    /// 两路分别用了 x23、x22 这样同步前进的两个下标时也能认出是同一格。
    fn canonical(
        &self,
        expression: &Arc<SemanticExpression>,
        block: i32,
        index: i32,
    ) -> Arc<SemanticExpression> {
        SemanticExpressionMap::map(expression.clone(), &|node| {
            let Some(id) = local_id_of(&node) else {
                return node;
            };
            let Some(counter) = self.counters.get(&id) else {
                return node;
            };
            let Some(advanced) = self.progress(&counter.step, counter.header, block, index) else {
                return node;
            };
            let representative = self
                .counters
                .values()
                .filter(|other| {
                    other.start == counter.start
                        && other.increment == counter.increment
                        && other.header == counter.header
                        && other.enclosing == counter.enclosing
                        && self.progress(&other.step, other.header, block, index) == Some(advanced)
                })
                .min_by_key(|other| local_id_of(&other.local).unwrap_or(i32::MAX));
            match representative {
                Some(rep) => rep.local.clone(),
                None => node,
            }
        })
    }

    fn agreed(
        &self,
        routes: &[(Arc<SemanticExpression>, i64, Assignment)],
        displacement: i64,
        block: i32,
        index: i32,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        self.route(routes, displacement, block, index, None)
    }

    /// 一路（或几路一致时那一格）：`only` 不为空时只算从那个前驱进来的那一路，在那个前驱的末尾算。
    fn route(
        &self,
        routes: &[(Arc<SemanticExpression>, i64, Assignment)],
        displacement: i64,
        block: i32,
        index: i32,
        only: Option<i32>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let mut agreed: Option<(Arc<SemanticExpression>, i64)> = None;
        let mut shape: Option<String> = None;
        for (basis, extra, definition) in routes {
            if only.is_some_and(|predecessor| definition.block != predecessor) {
                continue;
            }
            let basis_id = local_id_of(basis)?;
            let resolved = match self.single.get(&basis_id) {
                Some(base_definition) => match scaled_index(&base_definition.value) {
                    Some((array, subscript, scale)) => self.indexed(
                        &array,
                        &subscript,
                        scale,
                        displacement + *extra,
                        base_definition,
                        block,
                        index,
                    ),
                    None => self.address(
                        &[
                            (**basis).clone(),
                            (*constant64(displacement + *extra, &basis.evidence)).clone(),
                        ],
                        block,
                        index,
                        true,
                    ),
                },
                None => self.address(
                    &[
                        (**basis).clone(),
                        (*constant64(displacement + *extra, &basis.evidence)).clone(),
                    ],
                    block,
                    index,
                    true,
                ),
            };
            let (element, within) = resolved?;
            let key = format!(
                "{}@{}",
                SemanticDump::expression(&self.canonical(&element, block, index)),
                within
            );
            match &shape {
                None => {
                    shape = Some(key);
                    agreed = Some((element, within));
                }
                Some(existing) if *existing != key => return None,
                _ => {}
            }
        }
        agreed
    }

    /// 直接按下标算出的地址 `arr + i·c`（c 正是元素体积）再加位移：那一格就是 `arr[i + d]`。
    /// 数组与下标都得在取地址那一点到使用点之间没变（`Unchanged`，下标里的局部也算在内）。
    fn indexed(
        &self,
        array: &Arc<SemanticExpression>,
        subscript: &Arc<SemanticExpression>,
        scale: i64,
        displacement: i64,
        definition: &Assignment,
        block: i32,
        index: i32,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let declared = ManagedArrayType::try_element(&array.ty)?;
        let element_ty = normalize(&declared, self.lookup, &self.context);
        let size = element_size(&element_ty, self.lookup, &self.context);
        if size <= 0
            || scale != size
            || !self.unchanged_expr(array, definition.block, definition.index, block, index)
            || !self.unchanged_expr(subscript, definition.block, definition.index, block, index)
        {
            return None;
        }
        let relative = displacement - ARRAY_HEADER;
        let delta = relative.div_euclid(size);
        let evidence = subscript.evidence.clone();
        let shifted = if delta == 0 {
            subscript.clone()
        } else {
            binary_expr(
                if delta > 0 { "+" } else { "-" },
                subscript.clone(),
                constant_expr(delta.abs(), subscript.ty.clone(), evidence.clone()),
                subscript.ty.clone(),
                evidence.clone(),
            )
        };
        Some((
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: array.clone(),
                    index: shifted,
                    second: None,
                    extra_indices: Arc::from(Vec::new()),
                },
                element_ty,
                evidence,
            )),
            relative - delta * size,
        ))
    }

    /// 数组是字段读（`textInfo.characterInfo`）：从取地址那一点到使用点的每条路上
    /// 只给别的局部赋纯值、只做无副作用的分支、只写不可能是这次读的存储（没有调用、分配、经指针的写，
    /// 也没改写这次字段读用到的局部；写数组元素不会改到对象字段，写别的字段也不会），
    /// 两处读到的是同一颗。越界检查另一侧抛异常的那条路走不到使用点，不在其中；
    /// 取地址那一点不支配使用点（几条路汇合）时，只看从它出发的那些路。
    fn unchanged_expr(
        &self,
        array: &Arc<SemanticExpression>,
        from_block: i32,
        from_index: i32,
        to_block: i32,
        to_index: i32,
    ) -> bool {
        if !pure(array) || (from_block == to_block && from_index >= to_index) {
            return false;
        }
        let walked = SemanticExpressionWalk::all(Some(array));
        let read: HashSet<i32> = walked.iter().filter_map(|node| local_id_of(node)).collect();
        let fields_read: HashSet<FieldKey> = walked
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Field { key, .. } => Some(key.clone()),
                _ => None,
            })
            .collect();
        let reads_elements = walked
            .iter()
            .any(|node| matches!(node.kind, SemanticExpressionKind::ArrayElement { .. }));
        fn holds_element(receiver: Option<&Arc<SemanticExpression>>) -> bool {
            match receiver {
                Some(expr) => match &expr.kind {
                    SemanticExpressionKind::ArrayElement { .. } => true,
                    SemanticExpressionKind::Field {
                        receiver: inner, ..
                    } => holds_element(inner.as_ref()),
                    _ => false,
                },
                None => false,
            }
        }
        let aliases = |target: &SemanticExpression| -> bool {
            match &target.kind {
                SemanticExpressionKind::ArrayElement { .. } => reads_elements,
                SemanticExpressionKind::Field { key, receiver, .. }
                    if holds_element(receiver.as_ref()) =>
                {
                    reads_elements
                }
                SemanticExpressionKind::Field { key, .. } => fields_read.contains(key),
                _ => true,
            }
        };
        let quiet = |statement: &SemanticStatement| -> bool {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    if let Some(target_id) = local_id_of(target) {
                        !read.contains(&target_id) && !effects(value)
                    } else {
                        !aliases(target) && !effects(target) && !effects(value)
                    }
                }
                SemanticStatementKind::ConditionalBranch { condition, .. } => !effects(condition),
                SemanticStatementKind::Branch { .. } => true,
                _ => false,
            }
        };

        if from_block == to_block {
            let Some(block) = self.blocks.get(&from_block) else {
                return false;
            };
            return block
                .statements
                .iter()
                .skip((from_index + 1).max(0) as usize)
                .take((to_index - from_index - 1).max(0) as usize)
                .all(|statement| quiet(statement));
        }
        let Some(from) = self.blocks.get(&from_block) else {
            return false;
        };
        let Some(to) = self.blocks.get(&to_block) else {
            return false;
        };
        if !from
            .statements
            .iter()
            .skip((from_index + 1).max(0) as usize)
            .all(|statement| quiet(statement))
            || !to
                .statements
                .iter()
                .take(to_index.max(0) as usize)
                .all(|statement| quiet(statement))
        {
            return false;
        }

        // 两点在同一个循环里时只看这一轮：不跨过循环头（跨过去就是下一轮，取地址那一点会再走一遍或被别的路覆盖）。
        let header = self
            .loops
            .iter()
            .filter(|natural| natural.body.contains(&to_block))
            .min_by_key(|natural| natural.body.len())
            .filter(|natural| natural.body.contains(&from_block) && natural.header != from_block)
            .map(|natural| natural.header)
            .unwrap_or(-1);
        if header == to_block {
            return false;
        }

        // 从取地址的块出发能到、又能走到使用块的那些块（都不经过取地址的块）：它们就是两点之间的每条路。
        let blocks = &self.blocks;
        let forward = self.walk(from_block, from_block, header, &|current| {
            blocks
                .get(&current)
                .map(|block| SemanticReachability::successors(block))
                .unwrap_or_default()
        });
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in self.blocks.values() {
            for successor in SemanticReachability::successors(block) {
                predecessors.entry(successor).or_default().push(block.id);
            }
        }
        let backward = self.walk(to_block, from_block, header, &|current| {
            predecessors.get(&current).cloned().unwrap_or_default()
        });
        forward
            .intersection(&backward)
            .filter(|candidate| **candidate != to_block)
            .all(|candidate| {
                self.blocks
                    .get(candidate)
                    .is_some_and(|block| block.statements.iter().all(|s| quiet(s)))
            })
    }

    fn walk<F>(&self, start: i32, stop: i32, header: i32, next: &F) -> HashSet<i32>
    where
        F: Fn(i32) -> Vec<i32>,
    {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![start];
        while let Some(current) = pending.pop() {
            for neighbour in next(current) {
                if neighbour != stop
                    && neighbour != header
                    && self.blocks.contains_key(&neighbour)
                    && seen.insert(neighbour)
                {
                    pending.push(neighbour);
                }
            }
        }
        seen
    }

    /// 数组在取地址那一点与使用点是同一颗：形参，或只赋值一次的局部（SSA 值）。
    fn stable(&self, array: &Arc<SemanticExpression>) -> bool {
        match &array.kind {
            SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Local { id, .. } => {
                !self.inductions.contains_key(id) && self.assignments_count(*id) <= 1
            }
            _ => false,
        }
    }

    fn assignments_count(&self, local: i32) -> i32 {
        self.blocks
            .values()
            .map(|block| {
                block
                    .statements
                    .iter()
                    .filter(|statement| assigns_local(statement, local))
                    .count() as i32
            })
            .sum()
    }

    /// 这一轮里这次前进在本点之前执行了没有：同块看先后；前进所在块支配本块 → 1（这一轮走到本点必经过它）；
    /// 不经回边从前进所在块走不到本块 → 0（这一轮里它只会在本点之后）；两样都不是 → 说不清。
    fn progress(
        &self,
        step_assignment: &Assignment,
        header: i32,
        block: i32,
        index: i32,
    ) -> Option<i32> {
        if step_assignment.block == block {
            return if step_assignment.index < index {
                Some(1)
            } else if index < step_assignment.index {
                Some(0)
            } else {
                None
            };
        }
        if self.dominators.dominates(step_assignment.block, block) {
            Some(1)
        } else if !self.reach(step_assignment.block, header).contains(&block) {
            Some(0)
        } else {
            None
        }
    }

    /// 从 `from` 出发、不走回到循环头的边，在循环体里能到的块。
    fn reach(&self, from: i32, header: i32) -> HashSet<i32> {
        if let Some(cached) = self.reach_cache.borrow().get(&(from, header)) {
            return cached.clone();
        }
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![from];
        while let Some(current) = pending.pop() {
            let Some(block) = self.blocks.get(&current) else {
                continue;
            };
            for successor in SemanticReachability::successors(block) {
                if successor != header
                    && self.dominators.dominates(header, successor)
                    && seen.insert(successor)
                {
                    pending.push(successor);
                }
            }
        }
        self.reach_cache
            .borrow_mut()
            .insert((from, header), seen.clone());
        seen
    }

    /// 局部 `local` 是某个游标前进用的临时量 t（`t = p + s`）时：游标 p、步长 s、t 的那次赋值。
    fn stepped(&self, local: i32) -> Option<(Arc<SemanticExpression>, i64, Assignment)> {
        for (pointer, induction) in self.inductions.iter() {
            let Some(at) = induction.temporary.as_ref() else {
                continue;
            };
            if induction.offset {
                continue;
            }
            let temporary_target = match &self
                .blocks
                .get(&at.block)
                .and_then(|block| block.statements.get(at.index as usize))
                .map(|statement| &statement.kind)
            {
                Some(SemanticStatementKind::Assign { target, .. }) => target.clone(),
                _ => continue,
            };
            if local_id_of(&temporary_target) != Some(local) {
                continue;
            }
            let cursor = match &self
                .blocks
                .get(&induction.pointer_step.block)
                .and_then(|block| block.statements.get(induction.pointer_step.index as usize))
                .map(|statement| &statement.kind)
            {
                Some(SemanticStatementKind::Assign { target, .. }) => target.clone(),
                _ => continue,
            };
            if local_id_of(&cursor) == Some(*pointer) {
                return Some((cursor, induction.stride, at.clone()));
            }
        }
        None
    }

    /// 元素上位移 `within`、宽度 `width`（0 表示不限）的那一格：元素本身或逐层下钻的字段。
    fn slot(
        &self,
        element: &Arc<SemanticExpression>,
        within_in: i64,
        width: i64,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = element.clone();
        let mut ty = element.ty.clone();
        let mut size = element_size(&ty, self.lookup, &self.context);
        let mut within = within_in;
        for _depth in 0..6 {
            if within == 0 && (width == 0 || width == size) {
                return Some(current);
            }
            let owner = match &ty {
                TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                _ => return None,
            };
            let fields = self
                .lookup
                .value_type_instance_fields(&owner, Some(&self.context))?;
            let field = fields.iter().find(|candidate| {
                let field_width = self.field_width(&candidate.ty);
                field_width > 0
                    && i64::from(candidate.offset) <= within
                    && within < i64::from(candidate.offset) + field_width
            })?;
            let field_width = self.field_width(&field.ty);
            current = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: Some(current),
                    is_static: false,
                },
                field.ty.clone(),
                evidence.clone(),
            ));
            within -= i64::from(field.offset);
            ty = normalize(&field.ty, self.lookup, &self.context);
            size = field_width;
        }
        None
    }
}

/// `j << k` / `j * s`（放大倍数正是 `size`）里的 j；体积 1 时整数位移本身。
fn scaled_by(offset: &SemanticExpression, size: i64) -> Option<Arc<SemanticExpression>> {
    match &offset.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "<<" => {
            let bits = const_of(right)?;
            if (0..32).contains(&bits) && (1i64 << bits) == size {
                Some(left.clone())
            } else {
                None
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "*" || operator.as_ref() == "mul" => {
            if const_of(right) == Some(size) {
                Some(left.clone())
            } else if const_of(left) == Some(size) {
                Some(right.clone())
            } else {
                None
            }
        }
        _ if size == 1 && matches!(offset.ty, TypeConstraint::Integer { .. }) => {
            Some(Arc::new(offset.clone()))
        }
        _ => None,
    }
}

fn effects(value: &Arc<SemanticExpression>) -> bool {
    SemanticExpressionWalk::all(Some(value))
        .iter()
        .any(|item| match &item.kind {
            SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::Lambda { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.as_ref().starts_with("call.") || name.as_ref().starts_with("store.")
            }
            _ => false,
        })
}

/// 地址实参从哪一个起：最后一个（位移）是常数时基址在它前面。值的路数要能整除指令宽度。
fn address_start(store: &SemanticStatement) -> Option<usize> {
    let (arguments, access_width) = match &store.kind {
        SemanticStatementKind::StoreIntrinsic {
            arguments,
            access_width,
            ..
        } => (arguments, *access_width),
        _ => return None,
    };
    let has_displacement =
        arguments.len() >= 3 && const_of(&arguments[arguments.len() - 1]).is_some();
    let start = if has_displacement {
        arguments.len() - 2
    } else {
        arguments.len().saturating_sub(1)
    };
    if start >= 1 && access_width > 0 && access_width % start as i32 == 0 {
        Some(start)
    } else {
        None
    }
}

fn with_call_receiver(
    expression: &SemanticExpression,
    receiver: Arc<SemanticExpression>,
) -> SemanticExpression {
    match &expression.kind {
        SemanticExpressionKind::Call {
            method,
            display_name,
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
        } => SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: Some(receiver),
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
            expression.ty.clone(),
            expression.evidence.clone(),
        ),
        _ => expression.clone(),
    }
}

fn with_call_arguments(
    expression: &SemanticExpression,
    arguments: Arc<[SemanticExpression]>,
) -> SemanticExpression {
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
            ..
        } => SemanticExpression::new(
            SemanticExpressionKind::Call {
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
            expression.ty.clone(),
            expression.evidence.clone(),
        ),
        _ => expression.clone(),
    }
}

fn with_intrinsic_arguments(
    expression: &SemanticExpression,
    arguments: Arc<[SemanticExpression]>,
) -> SemanticExpression {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
            ..
        } => SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments,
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
        _ => expression.clone(),
    }
}
