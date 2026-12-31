//! Port of `Khymics.Decompiler/Structuring/StructuredValueWebSplitPass.cs` (1229 lines):
//! 值类型局部按定义网拆开。LLVM 的栈着色让生命期不重叠的结构体局部共用一个栈槽，帧变量恢复一槽一个局部：
//! PathfindingArrowHandler 的 `t` 先装方向（三个字段写，当 LookRotation 的实参），后来整颗换成 rotation 的拷贝（当 Slerp 的实参），
//! 两段之间没有任何数据流，却是同一个变量——方法头一句 `Quaternion t = default`，后一段也内联不掉。
//!
//! 按到达定义把每次读连到能到达它的那些写（并查集）：整颗赋值、`out` 实参是新值的开始（for 头里重述的初值不是，见 `StructuredForInitializers`）；字段写、`ref` 实参、
//! 以它为接收者的实例调用是在原值上改（既读又写，同一张网）；条件里短路的那一侧、`?:` 的两臂只是可能发生。
//! 量得出 metadata 布局时到达定义按字段记：直接字段写 `v.f = x` 只盖掉 f 那一格，读 `v.f` 只连 f 那一格的写；整块当另一个值类型 U 的
//! 形参读（按值或 in 引用，栈着色共用的槽当 Vector3 传）只读到 U 的体积盖住的那几格。RotationTowardsObjectSequence 的槽每圈先装方向
//! x / y / z 当 LookRotation 的 Vector3 实参，再逐字段抄进 rotation 的 x / y / z / w 当 Slerp 的实参：上一圈留下的 w 那个方向实参读不到，
//! 两段是两张网。没人读的字段写（死写）不另起一张网，跟着它盖掉的那张。
//! 每张网一个局部（含方法入口那次隐式清零的那张保留原编号）。值不变：每次读看到的仍是同一组写。
//! 体里有 goto / 标签 / 分派器时整个不动；局部出现在 try、lambda、foreach / using / catch 的声明里时这个局部不动。
//!
//! NOTE(port): 两处与 C# 对象身份相关的机制按 Rust 形状落地——
//! 1. C# 定义以「出现处的表达式对象」为键（`ReferenceEqualityComparer`）。Rust 侧先用
//!    `StructuredExpressionMap::map_block` 把候选局部的每次出现换成独立的 `Arc`，
//!    此后所有分析按 `&SemanticExpression` 的指针（`ptr`）在同一棵 distinctified 树上走
//!    （自带 by-ref 子表达式枚举 `children_refs`，不使用核心 walk 的 `wrap_all` 临时克隆），
//!    最终改名也走自带 by-ref 重写（`rw_stmt`/`rw_semantic`/`rw_expr`）。
//! 2. `StructuredForInitializers.Restated` 已由兄弟模块 `structured_for_initializers`
//!    落地，本文件直接调用其 `restated`（地址集口径与本文件的 `stmt_ptr_of` 一致）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ByRefDirection, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use crate::semantics::semantic_resolvers::{IInstanceFieldLookup, ValueTypeField};
use crate::semantics::semantic_value_stability::SemanticValueStability;

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk as TreeWalk;
use super::structured_for_initializers::StructuredForInitializers;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredValueWebSplitPass`（`IStructuredResugaringPass`，非 IControlFlowRewrite）。
pub struct StructuredValueWebSplitPass;

impl IStructuredResugaringPass for StructuredValueWebSplitPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if unstructured(&body) {
            return body;
        }

        let candidates = candidates(&body);
        if candidates.is_empty() {
            return body;
        }

        // 每次出现一个独立的对象：按出现处记网，共用实例会把两处混成一处。
        let distinct = StructuredExpressionMap::map_block(
            &body,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && candidates.contains(id)
                {
                    Arc::new((*expression).clone())
                } else {
                    expression
                }
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        let mut next = StructuredLocalNumbering::new(&distinct);
        let mut renames: HashMap<usize, i32> = HashMap::new();
        let mut initialized: Vec<(SemanticExpression, Option<Layout>)> = Vec::new();
        let layouts = layouts(&distinct, &candidates, context.field_lookup.clone());
        let restated = StructuredForInitializers::restated(&distinct);
        let mut sorted: Vec<i32> = candidates.iter().copied().collect();
        sorted.sort_unstable();
        for id in sorted {
            let layout = layouts.get(&id).cloned();
            let mut webs = Webs::new(id, layout.clone(), &restated);
            if !webs.analyse(&distinct) {
                continue;
            }
            let mut classes: HashMap<usize, i32> = HashMap::new();
            for (_, _, web) in &webs.occurrences {
                classes.entry(*web).or_insert(-1);
            }
            if classes.len() <= 1 {
                continue;
            }

            // 入口那张网（以及第一张）保留原编号，其余各取新号。
            let keep = webs.entry_class();
            let occurrences = webs.occurrences.clone();
            for (occurrence, occurrence_ptr, web) in occurrences {
                if web != keep {
                    let Some(assigned_cell) = classes.get(&web).copied() else {
                        continue;
                    };
                    let assigned = if assigned_cell < 0 {
                        let Some(fresh) = next.allocate(id) else {
                            break;
                        };
                        classes.insert(web, fresh);
                        if !webs.has_whole_definition(web) {
                            initialized.push((with_local_id(&occurrence, fresh), layout.clone()));
                        }
                        fresh
                    } else {
                        assigned_cell
                    };
                    renames.insert(occurrence_ptr, assigned);
                }
            }
        }

        if renames.is_empty() {
            return Box::new(distinct);
        }

        let mut split = rw_stmt(&distinct, &renames);
        for (local, layout) in &initialized {
            split = match layout
                .as_ref()
                .and_then(|layout_ref| scalar(&split, local, layout_ref, &mut next))
            {
                Some(scalar_block) => scalar_block,
                None => initialize(&split, local, "Default"),
            };
        }

        Box::new(split)
    }
}

fn with_local_id(expression: &SemanticExpression, id: i32) -> SemanticExpression {
    let mut owned = expression.clone();
    if let SemanticExpressionKind::Local { id: local_id, .. } = &mut owned.kind {
        *local_id = id;
    }
    owned
}

fn ptr_of(expression: &SemanticExpression) -> usize {
    expression as *const SemanticExpression as usize
}

fn stmt_ptr_of(statement: &StructuredStatement) -> usize {
    statement as *const StructuredStatement as usize
}

/// <summary>
/// 只有字段写、所有出现又都是同一个字段的网（Slingshot：forward2 的槽在 if 两臂各写 x、之后只读 x——一枚 float 借了 Vector3 的槽）：
/// 那就是这个字段类型（metadata 布局）的一个局部，不是只用一个字段的结构体，也不用先清零。
/// </summary>
fn scalar(
    body: &StructuredStatement,
    local: &SemanticExpression,
    layout: &Layout,
    next: &mut StructuredLocalNumbering,
) -> Option<StructuredStatement> {
    let local_id = match &local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return None,
    };
    let mut occurrences = 0;
    let mut accesses = 0;
    let mut field: Option<FieldKey> = None;
    for expression in TreeWalk::all(body) {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && *id == local_id
        {
            occurrences += 1;
        }
        if let SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            key,
        } = &expression.kind
            && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
        {
            accesses += 1;
            if let Some(seen) = &field
                && !(seen.name == key.name
                    && TypeKey::same_definition(&seen.declaring_type, &key.declaring_type))
            {
                return None;
            }
            field = Some(key.clone());
        }
    }

    let key = field?;
    if accesses != occurrences {
        return None;
    }
    let ty = layout.field_type(&key)?;
    let fresh = next.allocate(local_id)?;
    let scalar_expr = SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id: fresh,
            preferred_name: Some(key.name.clone()),
            ssa_identity: 0,
        },
        ty,
        evidence: local.evidence.clone(),
    };
    let replaced = StructuredExpressionMap::map_block(
        body,
        &|expression: Arc<SemanticExpression>| {
            if let SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } = &expression.kind
                && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                Arc::new(scalar_expr.clone())
            } else {
                expression
            }
        },
        None::<&fn(&SemanticStatement) -> SemanticStatement>,
    );

    // 首次赋值常在 if 的一臂里：声明（不带初值）放在包住它所有出现的最近块里，不靠之后的作用域修补（lambda 体里补不上）。
    Some(initialize(&replaced, &scalar_expr, "Uninitialized"))
}

/// <summary>
/// 只有字段写、没有整颗定义的网（按字段的到达定义拆出来的新局部）：发射器只认整颗赋值、out 实参这类定义，读会写成「未定义局部值」。
/// 在包住它所有出现的最近那个块里、第一次出现的那句之前补 <c>v = default</c>。这张网的读只读到它自己的字段写，别的字段读不到，
/// 清零不改值；落进循环体也一样——读若能被上一圈的写到达，循环前到达的写也会到达它，那就不是只有字段写的网。
/// </summary>
fn initialize(
    block: &StructuredStatement,
    local: &SemanticExpression,
    initial: &str,
) -> StructuredStatement {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return block.clone();
    };
    let local_id = match &local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return block.clone(),
    };
    let holding: Vec<usize> = statements
        .iter()
        .enumerate()
        .filter(|(_, statement)| mentions(statement, local_id))
        .map(|(index, _)| index)
        .collect();
    if holding.is_empty() {
        return block.clone();
    }

    let first = holding[0];
    if holding.len() == 1
        && let Some(inner) = descend(&statements[first], local, initial)
    {
        let mut rebuilt: Vec<StructuredStatement> = statements.iter().cloned().collect();
        rebuilt[first] = inner;
        return StructuredStatement::Block {
            statements: Arc::from(rebuilt),
            evidence: evidence.clone(),
        };
    }

    let zero = StructuredStatement::Semantic {
        statement: SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(local.clone()),
                value: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from(initial),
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
                    ty: local.ty.clone(),
                    evidence: local.evidence.clone(),
                }),
            },
            evidence: local.evidence.clone(),
        },
        evidence: local.evidence.clone(),
    };
    let mut rebuilt: Vec<StructuredStatement> = statements.iter().cloned().collect();
    rebuilt.insert(first, zero);
    StructuredStatement::Block {
        statements: Arc::from(rebuilt),
        evidence: evidence.clone(),
    }
}

/// <summary>出现全在这一句的某一个子块里（条件、步进这些头部不提它）时，改到那个子块里去补。</summary>
fn descend(
    statement: &StructuredStatement,
    local: &SemanticExpression,
    initial: &str,
) -> Option<StructuredStatement> {
    let local_id = match &local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return None,
    };
    fn in_expr(expression: Option<&SemanticExpression>, local_id: i32) -> bool {
        match expression {
            Some(expr) => all_refs(expr)
                .into_iter()
                .any(|item| matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)),
            None => false,
        }
    }
    fn in_block(block: Option<&StructuredStatement>, local_id: i32) -> bool {
        match block {
            Some(block_stmt) => mentions(block_stmt, local_id),
            None => false,
        }
    }

    match statement {
        StructuredStatement::Block { .. } => Some(initialize(statement, local, initial)),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } if !in_expr(Some(condition), local_id)
            && in_block(Some(then), local_id) != in_block(otherwise.as_deref(), local_id) =>
        {
            if in_block(Some(then), local_id) {
                Some(StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(initialize(then, local, initial)),
                    otherwise: otherwise.clone(),
                    evidence: evidence.clone(),
                })
            } else {
                let otherwise_stmt = otherwise.as_deref()?;
                Some(StructuredStatement::If {
                    condition: condition.clone(),
                    then: then.clone(),
                    otherwise: Some(Box::new(initialize(otherwise_stmt, local, initial))),
                    evidence: evidence.clone(),
                })
            }
        }
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } if !in_expr(Some(condition), local_id) => Some(StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(initialize(body, local, initial)),
            evidence: evidence.clone(),
        }),
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } if !in_expr(Some(condition), local_id) => Some(StructuredStatement::DoWhile {
            body: Box::new(initialize(body, local, initial)),
            condition: condition.clone(),
            evidence: evidence.clone(),
        }),
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            evidence,
            extra_initializers,
            extra_iterators,
        } if !mentions(
            &StructuredStatement::Semantic {
                statement: initializer.clone(),
                evidence: evidence.clone(),
            },
            local_id,
        ) && !in_expr(Some(condition), local_id)
            && !mentions(
                &StructuredStatement::Semantic {
                    statement: iterator.clone(),
                    evidence: evidence.clone(),
                },
                local_id,
            ) =>
        {
            Some(StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(initialize(body, local, initial)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            })
        }
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            evidence,
            typed_item,
        } if !in_expr(item.as_deref(), local_id) && !in_expr(Some(collection), local_id) => {
            Some(StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(initialize(body, local, initial)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            })
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } if !in_expr(Some(resource), local_id) && !in_expr(Some(initializer), local_id) => {
            Some(StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(initialize(body, local, initial)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            })
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } if !in_expr(Some(selector), local_id)
            && !cases.iter().any(|item| {
                if let StructuredStatement::SwitchCase { matches, .. } = item {
                    matches
                        .iter()
                        .any(|matched| in_expr(Some(matched), local_id))
                } else {
                    false
                }
            }) =>
        {
            let arms: Vec<bool> = cases
                .iter()
                .map(|item| match item {
                    StructuredStatement::SwitchCase { body, .. } => in_block(Some(body), local_id),
                    _ => false,
                })
                .collect();
            let in_default = in_block(Some(default), local_id);
            if arms.iter().filter(|held| **held).count() + usize::from(in_default) != 1 {
                return None;
            }
            if in_default {
                Some(StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: cases.clone(),
                    default: Box::new(initialize(default, local, initial)),
                    evidence: evidence.clone(),
                })
            } else {
                let rebuilt_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .enumerate()
                    .map(|(index, item)| {
                        if arms[index]
                            && let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = item
                        {
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(initialize(body, local, initial)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        } else {
                            item.clone()
                        }
                    })
                    .collect();
                Some(StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(rebuilt_cases),
                    default: default.clone(),
                    evidence: evidence.clone(),
                })
            }
        }
        _ => None,
    }
}

fn mentions(statement: &StructuredStatement, id: i32) -> bool {
    TreeWalk::all(statement).iter().any(|expression| {
        matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
    })
}

/// <summary>每个候选局部的值类型布局（metadata；量不出时没有这一项，整值一格，字段写一律算在原值上改）。</summary>
fn layouts(
    body: &StructuredStatement,
    candidates: &HashSet<i32>,
    lookup: Option<Arc<dyn IInstanceFieldLookup>>,
) -> HashMap<i32, Layout> {
    let mut result: HashMap<i32, Layout> = HashMap::new();
    let Some(lookup) = lookup else {
        return result;
    };

    for local in TreeWalk::all(body) {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            continue;
        };
        if !candidates.contains(id) || result.contains_key(id) {
            continue;
        }
        let TypeConstraint::ManagedValue { ty, .. } = &local.ty else {
            continue;
        };
        if let Some(fields) = lookup.value_type_instance_fields(ty, None)
            && !fields.is_empty()
            && !has_overlapping_fields(ty, &fields, lookup.as_ref())
        {
            result.insert(
                *id,
                Layout {
                    type_key: ty.clone(),
                    fields,
                    lookup: lookup.clone(),
                },
            );
        }
    }

    result
}

/// <summary>显式布局联合体（字段偏移重叠，如 [FieldOffset(0)] int i; [FieldOffset(0)] float f;）不可按字段分格拆开。</summary>
fn has_overlapping_fields(
    ty: &TypeKey,
    fields: &[ValueTypeField],
    lookup: &dyn IInstanceFieldLookup,
) -> bool {
    for i in 0..fields.len() {
        for j in i + 1..fields.len() {
            if fields[i].offset == fields[j].offset
                || SemanticValueStability::fields_overlap_explicitly(
                    &fields[i].key,
                    &fields[j].key,
                    lookup,
                    ty,
                )
            {
                return true;
            }
        }
    }
    false
}

/// <summary>
/// 值类型局部的存储按实例字段分格（metadata 布局顺序）。当另一个值类型 U 读时读到位移落在 U 体积之内的那些字段——
/// 字段只要起点在里面就算读到（量不出 U 的体积、或 U 就是这个类型时是全部）。
/// </summary>
#[derive(Clone)]
struct Layout {
    type_key: TypeKey,
    fields: Arc<[ValueTypeField]>,
    lookup: Arc<dyn IInstanceFieldLookup>,
}

impl Layout {
    fn width(&self) -> i32 {
        self.fields.len() as i32
    }

    /// 直接字段 `v.f` 占哪一格；不是这个值类型自己的字段时为 None（按整值算）。
    fn slot(&self, field: &FieldKey) -> Option<i32> {
        if !TypeKey::same_definition(&field.declaring_type, &self.type_key) {
            return None;
        }
        for slot in 0..self.fields.len() {
            if self.fields[slot].key.name == field.name {
                return Some(slot as i32);
            }
        }
        None
    }

    /// 直接字段 `v.f` 的 metadata 类型；不是这个值类型自己的字段时为 None。
    fn field_type(&self, field: &FieldKey) -> Option<TypeConstraint> {
        self.slot(field)
            .map(|slot| self.fields[slot as usize].ty.clone())
    }

    fn view(&self, view: &TypeKey) -> Option<HashSet<i32>> {
        if TypeKey::same_definition(view, &self.type_key) {
            return None;
        }
        let size = self.lookup.unboxed_instance_size(view, None)?;
        Some(
            (0..self.fields.len())
                .filter(|slot| self.fields[*slot].offset < size)
                .map(|slot| slot as i32)
                .collect(),
        )
    }
}

fn unstructured(statement: &StructuredStatement) -> bool {
    matches!(
        statement,
        StructuredStatement::Goto { .. } | StructuredStatement::Label { .. }
    ) || children_stmt(statement)
        .iter()
        .any(|child| unstructured(child))
}

/// C# `Children`（文件-local 版）：直接子块（by-ref）。
fn children_stmt(statement: &StructuredStatement) -> Vec<&StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().collect(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut children: Vec<&StructuredStatement> = vec![then];
            if let Some(otherwise) = otherwise {
                children.push(otherwise);
            }
            children
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![body],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut children: Vec<&StructuredStatement> = cases
                .iter()
                .map(|item| match item {
                    StructuredStatement::SwitchCase { body, .. } => &(**body),
                    other => other,
                })
                .collect();
            children.push(default);
            children
        }
        StructuredStatement::Try { .. } => try_children_refs(statement),
        _ => Vec::new(),
    }
}

fn try_children_refs(guarded: &StructuredStatement) -> Vec<&StructuredStatement> {
    let StructuredStatement::Try {
        body,
        handler,
        catches,
        finally,
        ..
    } = guarded
    else {
        return Vec::new();
    };
    let mut children: Vec<&StructuredStatement> = vec![body];
    if !catches.is_empty() {
        for clause in catches.iter() {
            children.push(&clause.body);
        }
    } else if let StructuredStatement::Block { statements, .. } = &**handler
        && !statements.is_empty()
    {
        children.push(handler);
    }
    if let Some(fin) = finally {
        children.push(fin);
    }
    children
}

/// <summary>
/// 值类型局部（出现处都是同一个 ManagedValue），不在 try、lambda、foreach / using / catch 的声明里。
/// </summary>
fn candidates(body: &StructuredStatement) -> HashSet<i32> {
    let mut types: HashMap<i32, Option<TypeKey>> = HashMap::new();
    let mut scalars: HashMap<i32, Option<TypeConstraint>> = HashMap::new();
    for local in TreeWalk::all(body) {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            continue;
        };
        let managed: Option<TypeKey> = match &local.ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        };
        let next_type: Option<TypeKey> = match types.get(id) {
            None => managed,
            Some(Some(seen)) => match &managed {
                Some(current) if TypeKey::same_definition(seen, current) => Some(seen.clone()),
                _ => None,
            },
            Some(None) => None,
        };
        types.insert(*id, next_type);

        let scalar: Option<TypeConstraint> = match &local.ty {
            TypeConstraint::Integer { .. } | TypeConstraint::Float { .. } => Some(local.ty.clone()),
            _ => None,
        };
        let next_scalar: Option<TypeConstraint> = match scalars.get(id) {
            None => scalar,
            Some(Some(known)) => match &scalar {
                Some(current) if same_scalar(known, current) => Some(known.clone()),
                _ => None,
            },
            Some(None) => None,
        };
        scalars.insert(*id, next_scalar);
    }

    // 基元类型的局部：同一个帧槽被几段互不相干的值复用——Roslyn 给「常量调 ToString」分配的临时槽按地址交出去、
    // 在后面的语句里复用（MenuShop.RefreshShop：t = 0; a = t.ToString(); t = 1; b = t.ToString(); …; t = l + 1）。
    // 只看整颗写了不止一次的：只写一次的本来就是一张网。
    let mut writes: HashMap<i32, i32> = HashMap::new();
    count_whole_writes(body, &mut writes);

    let mut excluded: HashSet<i32> = HashSet::new();
    exclude_try(body, &mut excluded);
    // lambda 体里出现的局部（闭包捕获）与被取地址（&v / &v.f）逃逸的局部不动。
    for lambda in TreeWalk::all(body) {
        if matches!(lambda.kind, SemanticExpressionKind::Lambda { .. }) {
            for inner in SemanticExpressionWalk::all(Some(&lambda)) {
                if let SemanticExpressionKind::Local { id, .. } = &inner.kind {
                    excluded.insert(*id);
                }
            }
        }
        if let SemanticExpressionKind::AddressOf { target } = &lambda.kind
            && let Some(SemanticExpressionKind::Local { id, .. }) =
                &StructuredLocalWrites::stack_root(target).map(|root| root.kind)
        {
            excluded.insert(*id);
        }
    }

    let mut result: HashSet<i32> = HashSet::new();
    for (id, ty) in &types {
        if ty.is_some() {
            result.insert(*id);
        }
    }
    for (id, scalar) in &scalars {
        if scalar.is_some() && writes.get(id).copied().unwrap_or(0) > 1 {
            result.insert(*id);
        }
    }
    result.retain(|id| !excluded.contains(id));
    result
}

/// <summary>同一种基元：整数与整数、浮点与浮点，宽度相同（有无符号只是读法）。</summary>
fn same_scalar(left: &TypeConstraint, right: &TypeConstraint) -> bool {
    match (left, right) {
        (TypeConstraint::Integer { width: a, .. }, TypeConstraint::Integer { width: b, .. }) => {
            a == b
        }
        (TypeConstraint::Float { width: a, .. }, TypeConstraint::Float { width: b, .. }) => a == b,
        _ => false,
    }
}

/// <summary>各局部被整颗赋值的次数（for 的初值、步进也算）。</summary>
fn count_whole_writes(statement: &StructuredStatement, writes: &mut HashMap<i32, i32>) {
    fn count(semantic: &SemanticStatement, writes: &mut HashMap<i32, i32>) {
        if let SemanticStatementKind::Assign { target, .. } = &semantic.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            *writes.entry(*id).or_insert(0) += 1;
        }
    }

    match statement {
        StructuredStatement::Semantic { statement, .. } => count(statement, writes),
        StructuredStatement::For {
            initializer,
            extra_initializers,
            iterator,
            extra_iterators,
            ..
        } => {
            count(initializer, writes);
            for extra in extra_initializers.iter() {
                count(extra, writes);
            }
            count(iterator, writes);
            for extra in extra_iterators.iter() {
                count(extra, writes);
            }
        }
        _ => {}
    }

    for child in children_stmt(statement) {
        count_whole_writes(child, writes);
    }
}

/// <summary>try 里出现的局部、foreach / using / catch 声明的局部：异常边和语句自带的声明都不在这里的流里。</summary>
fn exclude_try(statement: &StructuredStatement, excluded: &mut HashSet<i32>) {
    match statement {
        StructuredStatement::Try { .. } => {
            for local in TreeWalk::all(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                    excluded.insert(*id);
                }
            }
            return;
        }
        StructuredStatement::ForEach {
            item: Some(item), ..
        } => {
            if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                excluded.insert(*id);
            }
        }
        StructuredStatement::Using { resource, .. } => {
            if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                excluded.insert(*id);
            }
        }
        _ => {}
    }

    for child in children_stmt(statement) {
        exclude_try(child, excluded);
    }
}

/// 直接子表达式（by-ref 版，对齐核心 `SemanticExpressionWalk::children` 的覆盖面，
/// 但切片元素取引用而不是临时克隆——身份要对上 distinctified 树上的节点）。
fn children_refs(expression: &SemanticExpression) -> Vec<&SemanticExpression> {
    let mut result: Vec<&SemanticExpression> = Vec::new();
    match &expression.kind {
        SemanticExpressionKind::Field { receiver, .. } => {
            if let Some(receiver) = receiver {
                result.push(receiver);
            }
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            result.push(left);
            result.push(right);
        }
        SemanticExpressionKind::Unary { operand, .. } => result.push(operand),
        SemanticExpressionKind::Call {
            receiver,
            structure_return,
            hidden_method_info,
            arguments,
            ..
        } => {
            if let Some(receiver) = receiver {
                result.push(receiver);
            }
            if let Some(structure_return) = structure_return {
                result.push(structure_return);
            }
            if let Some(hidden_method_info) = hidden_method_info {
                result.push(hidden_method_info);
            }
            result.extend(arguments.iter());
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            structure_return,
            float_registers,
            ..
        } => {
            result.extend(arguments.iter());
            if let Some(structure_return) = structure_return {
                result.push(structure_return);
            }
            result.extend(float_registers.iter());
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            result.extend(arguments.iter());
        }
        SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } => {
            result.push(length);
            result.extend(extra_lengths.iter());
            result.extend(elements.iter());
        }
        SemanticExpressionKind::Await { expression } => result.push(expression),
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } => {
            result.push(array);
            result.push(index);
            if let Some(second) = second {
                result.push(second);
            }
            result.extend(extra_indices.iter());
        }
        SemanticExpressionKind::StackAlloc { count, .. } => result.push(count),
        SemanticExpressionKind::Dereference { pointer } => result.push(pointer),
        SemanticExpressionKind::AddressOf { target } => result.push(target),
        _ => {}
    }
    result
}

/// 语句直接持有的表达式（by-ref 版，对齐核心 `SemanticExpressionWalk::roots`）。
fn stmt_root_refs(statement: &SemanticStatement) -> Vec<&SemanticExpression> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => vec![target, value],
        SemanticStatementKind::Expression { value } => vec![value],
        SemanticStatementKind::Return {
            value: Some(value), ..
        } => vec![value],
        SemanticStatementKind::Throw {
            value,
            is_rethrow: false,
            ..
        } => vec![value],
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments.iter().collect(),
        SemanticStatementKind::ConditionalBranch { condition, .. } => vec![condition],
        SemanticStatementKind::IndirectBranch { target } => vec![target],
        _ => Vec::new(),
    }
}

fn all_refs(expression: &SemanticExpression) -> Vec<&SemanticExpression> {
    fn walk<'a>(expression: &'a SemanticExpression, out: &mut Vec<&'a SemanticExpression>) {
        out.push(expression);
        if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
            for statement in expression.body_statements() {
                for root in stmt_root_refs(statement) {
                    walk(root, out);
                }
            }
            return;
        }
        for child in children_refs(expression) {
            walk(child, out);
        }
    }

    let mut result: Vec<&SemanticExpression> = Vec::new();
    walk(expression, &mut result);
    result
}

/// 入口隐式清零的伪定义键（树上没有的节点，key 0 恒空闲：节点指针不会是 0）。
const ENTRY_KEY: usize = 0;

/// <summary>
/// 一个局部的到达定义与定义网。定义以出现处的对象为键；方法入口的隐式清零用 <c>Entry</c>。
/// 状态里记的是 <c>Fact</c>：哪一格到达的是哪次写（没有布局时只有一格，就是整值）。
/// </summary>
struct Webs<'a> {
    id: i32,
    layout: Option<Layout>,
    restated: &'a HashSet<usize>,
    parent: HashMap<usize, usize>,
    heads: HashMap<usize, HashSet<usize>>,
    facts: HashMap<(usize, i32), usize>,
    fact_def: Vec<usize>,
    fact_slot: Vec<i32>,
    changed: bool,
    recording: bool,
    breaks: Vec<HashSet<usize>>,
    continues: Vec<HashSet<usize>>,
    /// 每次出现（读、写）属于哪张网（并查集的根）：(出现克隆, 出现处指针, 网根)。
    occurrences: Vec<(SemanticExpression, usize, usize)>,
    recorded: Vec<(SemanticExpression, usize, usize)>,
    /// 读到旧值的出现（读、在原值上改）所在的网。
    reads: Vec<usize>,
    /// 直接字段写，和它盖掉的那一格原来到达的写。
    kills: Vec<(usize, Vec<usize>)>,
    /// 整颗定义（整颗赋值、out 实参、结构体返回槽）。
    whole: Vec<usize>,
    /// 在运行时残留（store.compound / load.* 这类按 lane 搬值的内建）里：那里读到的字段说明不了只读这一格——多半是整颗拷贝丢了几条 lane
    /// （FrameCounter 的 `store.compound(cm.Duration, cm.VarFps, cm2)` 就是返回整颗 cm），一律按整值读。
    residue: i32,
}

enum CondKind<'a> {
    Expr(&'a SemanticExpression),
    Identity,
}

impl<'a> Webs<'a> {
    fn new(id: i32, layout: Option<Layout>, restated: &'a HashSet<usize>) -> Self {
        Self {
            id,
            layout,
            restated,
            parent: HashMap::new(),
            heads: HashMap::new(),
            facts: HashMap::new(),
            fact_def: Vec::new(),
            fact_slot: Vec::new(),
            changed: false,
            recording: false,
            breaks: Vec::new(),
            continues: Vec::new(),
            occurrences: Vec::new(),
            recorded: Vec::new(),
            reads: Vec::new(),
            kills: Vec::new(),
            whole: Vec::new(),
            residue: 0,
        }
    }

    fn width(&self) -> i32 {
        self.layout
            .as_ref()
            .map(|layout| layout.width())
            .unwrap_or(1)
    }

    fn analyse(&mut self, body: &StructuredStatement) -> bool {
        let entry = self.write(ENTRY_KEY, &HashSet::new(), None);
        self.find(ENTRY_KEY);
        for _round in 0..64 {
            self.changed = false;
            self.statement(body, entry.clone());
            if !self.changed {
                self.recording = true;
                self.statement(body, entry.clone());
                self.keep_dead_writes();
                let recorded = std::mem::take(&mut self.recorded);
                for (occurrence, occurrence_ptr, key) in recorded {
                    let web = self.find(key);
                    self.occurrences.push((occurrence, occurrence_ptr, web));
                }
                return true;
            }
        }
        false
    }

    fn entry_class(&mut self) -> usize {
        self.find(ENTRY_KEY)
    }

    /// 这张网里有没有整颗定义；只有字段写的网要先清零（见 Initialize）。
    fn has_whole_definition(&mut self, web: usize) -> bool {
        web == self.find(ENTRY_KEY) || {
            let keys: Vec<usize> = self.whole.iter().copied().collect();
            keys.iter().any(|key| self.find(*key) == web)
        }
    }

    fn find(&mut self, key: usize) -> usize {
        if !self.parent.contains_key(&key) {
            self.parent.insert(key, key);
            return key;
        }
        let mut parent = self.parent[&key];
        while parent != self.parent[&parent] {
            parent = self.parent[&parent];
        }
        self.parent.insert(key, parent);
        parent
    }

    fn union(&mut self, left: usize, right: usize) {
        let a = self.find(left);
        let b = self.find(right);
        if a != b {
            self.parent.insert(a, b);
        }
    }

    fn use_occ(
        &mut self,
        occurrence: &SemanticExpression,
        state: &HashSet<usize>,
        slots: Option<&HashSet<i32>>,
    ) {
        let mut first: Option<usize> = None;
        for key in self.reaching(state, slots) {
            match first {
                None => first = Some(key),
                Some(rep) => self.union(rep, key),
            }
        }
        if self.recording
            && let Some(rep) = first
        {
            self.recorded
                .push((occurrence.clone(), ptr_of(occurrence), rep));
            self.reads.push(rep);
        }
    }

    /// <summary>
    /// 在原值上改（`slots` 为 None 是整值）：读到达的那些写，自己也是这张网上的一次写。
    /// 字段写（`reads` 为假）只为拼出新值才接着原值，算不上有人读了这张网。
    /// </summary>
    fn modify(
        &mut self,
        occurrence: &SemanticExpression,
        state: &HashSet<usize>,
        slots: Option<&HashSet<i32>>,
        reads: bool,
    ) -> HashSet<usize> {
        let key = ptr_of(occurrence);
        for reached in self.reaching(state, slots) {
            self.union(key, reached);
        }
        self.find(key);
        if self.recording {
            self.recorded.push((occurrence.clone(), key, key));
            if reads {
                self.reads.push(key);
            }
        }
        self.write(key, state, slots)
    }

    /// 整颗换成新值：一张新网的开始。
    fn define_whole(&mut self, occurrence: &SemanticExpression) -> HashSet<usize> {
        let key = ptr_of(occurrence);
        self.find(key);
        if self.recording {
            self.recorded.push((occurrence.clone(), key, key));
            self.whole.push(key);
        }
        self.write(key, &HashSet::new(), None)
    }

    /// 直接字段写只换掉那一格：别的格照旧到达原来的写。
    fn define_slot(
        &mut self,
        occurrence: &SemanticExpression,
        state: &HashSet<usize>,
        slot: i32,
    ) -> HashSet<usize> {
        let only: HashSet<i32> = HashSet::from([slot]);
        let key = ptr_of(occurrence);
        self.find(key);
        if self.recording {
            self.recorded.push((occurrence.clone(), key, key));
            let killed = self.reaching(state, Some(&only));
            self.kills.push((key, killed));
        }
        self.write(key, state, Some(&only))
    }

    /// 第 `slot` 格到达的是 `def` 那次写。每个（写, 格）只造一个，状态按引用比。
    fn fact_of(&mut self, def: usize, slot: i32) -> usize {
        if let Some(existing) = self.facts.get(&(def, slot)) {
            return *existing;
        }
        let fact_id = self.fact_def.len();
        self.fact_def.push(def);
        self.fact_slot.push(slot);
        self.facts.insert((def, slot), fact_id);
        fact_id
    }

    /// `slots`（None 是全部格）里到达的那些写。
    fn reaching(&self, state: &HashSet<usize>, slots: Option<&HashSet<i32>>) -> Vec<usize> {
        state
            .iter()
            .filter(|fact_id| match slots {
                None => true,
                Some(wanted) => wanted.contains(&self.fact_slot[**fact_id]),
            })
            .map(|fact_id| self.fact_def[*fact_id])
            .collect()
    }

    /// 写完之后 `slots`（None 是全部格）到达的只有这次写。
    fn write(
        &mut self,
        def: usize,
        state: &HashSet<usize>,
        slots: Option<&HashSet<i32>>,
    ) -> HashSet<usize> {
        let mut result: HashSet<usize> = state
            .iter()
            .copied()
            .filter(|fact_id| match slots {
                Some(wanted) => !wanted.contains(&self.fact_slot[*fact_id]),
                None => false,
            })
            .collect();
        for slot in 0..self.width() {
            if slots.is_none() || slots.is_some_and(|wanted| wanted.contains(&slot)) {
                result.insert(self.fact_of(def, slot));
            }
        }
        result
    }

    /// <summary>
    /// 没人读的字段写不另起一张网：与按整值分析时一样，并进它盖掉的那一格原来到达的写所在的网（并网只会少拆，值不变）。
    /// 反过来，没人读的网（方法头的清零、随后就被整格盖掉的更深一层字段写）被字段写盖掉、盖掉它的写都在同一张活网里时也并进去——
    /// 按整值分析时那些字段写本来就接着它；盖掉它的写分属几张活网时不并，免得把拆开的值又连回一个变量。
    /// </summary>
    fn keep_dead_writes(&mut self) {
        let read_keys: Vec<usize> = self.reads.iter().copied().collect();
        let live: HashSet<usize> = read_keys.iter().map(|key| self.find(*key)).collect();
        let kills = self.kills.clone();
        for (write_key, killed) in &kills {
            if live.contains(&self.find(*write_key)) {
                continue;
            }
            for key in killed {
                self.union(*write_key, *key);
            }
        }

        let mut overwriters: HashMap<usize, HashSet<usize>> = HashMap::new();
        for (write_key, killed) in &kills {
            let writer = self.find(*write_key);
            if !live.contains(&writer) {
                continue;
            }
            for key in killed {
                let dead = self.find(*key);
                if !live.contains(&dead) {
                    overwriters.entry(dead).or_default().insert(writer);
                }
            }
        }

        for (dead, by) in overwriters {
            if by.len() == 1
                && let Some(writer) = by.iter().next().copied()
            {
                self.union(dead, writer);
            }
        }
    }

    fn mine(&self, expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == self.id)
    }

    /// 值里读到这个局部（out 实参位是写，不算读）。
    fn reads_self(&self, value: &SemanticExpression) -> bool {
        let mut written: HashSet<usize> = HashSet::new();
        for node in all_refs(value) {
            if let SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } = &node.kind
            {
                for (index, argument) in arguments.iter().enumerate() {
                    if self.mine(argument)
                        && !parameter_types.is_empty()
                        && index < parameter_types.len()
                        && matches!(
                            &parameter_types[index],
                            TypeConstraint::ManagedByRef {
                                direction: ByRefDirection::Out,
                                ..
                            }
                        )
                    {
                        written.insert(ptr_of(argument));
                    }
                }
            }
        }
        all_refs(value)
            .into_iter()
            .any(|expression| self.mine(expression) && !written.contains(&ptr_of(expression)))
    }

    /// 字段链的根：`v.a.b` 是 v。
    fn root_ref<'b>(&self, target: &'b SemanticExpression) -> Option<&'b SemanticExpression> {
        let mut current = target;
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } => current = receiver,
                _ => break,
            }
        }
        if self.mine(current) {
            Some(current)
        } else {
            None
        }
    }

    /// 字段链上直接挂在这个局部上的那一层：`v.a.b` 是 `v.a`。
    fn top_ref<'b>(&self, target: &'b SemanticExpression) -> Option<&'b SemanticExpression> {
        let mut current = target;
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } => {
                    if self.mine(receiver) {
                        return Some(current);
                    }
                    current = receiver;
                }
                _ => return None,
            }
        }
    }

    /// 按值或按 in 引用当形参传：形参是别的值类型时只读到它的体积盖住的那几格。
    fn viewed(&self, call: &SemanticExpression, index: usize) -> Option<HashSet<i32>> {
        let layout = self.layout.as_ref()?;
        let SemanticExpressionKind::Call {
            parameter_types, ..
        } = &call.kind
        else {
            return None;
        };
        if parameter_types.is_empty() || index >= parameter_types.len() {
            return None;
        }
        match &parameter_types[index] {
            TypeConstraint::ManagedValue { ty: view, .. } => layout.view(view),
            TypeConstraint::ManagedByRef {
                ty: Some(view),
                direction: ByRefDirection::In,
                ..
            } => layout.view(view),
            _ => None,
        }
    }

    fn statement(
        &mut self,
        statement: &StructuredStatement,
        state: HashSet<usize>,
    ) -> HashSet<usize> {
        match statement {
            StructuredStatement::Semantic { statement, .. } => self.semantic(statement, state),
            StructuredStatement::Block { statements, .. } => {
                let mut current = state;
                for item in statements.iter() {
                    current = self.statement(item, current);
                }
                current
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                let (when_true, when_false) = self.condition(condition, state);
                let then_state = self.statement(then, when_true);
                let otherwise_state = match otherwise {
                    Some(otherwise_stmt) => self.statement(otherwise_stmt, when_false),
                    None => when_false,
                };
                join_sets(&then_state, &otherwise_state)
            }
            StructuredStatement::While {
                condition, body, ..
            } => self.loop_fix(state, CondKind::Expr(condition), body, None, &[], true),
            StructuredStatement::DoWhile {
                body, condition, ..
            } => self.loop_fix(state, CondKind::Expr(condition), body, None, &[], false),
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                body,
                extra_iterators,
                ..
            } => {
                // 重述的初值（循环变量此刻已经是这个值，见 StructuredForInitializers）只是读：
                // 循环前那句与循环是同一张网，拆开的话前一句成了死写、计数器成了头部声明，循环后的读就出了作用域。
                let mut initialized = if self.restated.contains(&stmt_ptr_of(statement)) {
                    match &initializer.kind {
                        SemanticStatementKind::Assign { target, value } => {
                            let after_target = self.expression(target, state);
                            self.expression(value, after_target)
                        }
                        _ => self.semantic(initializer, state),
                    }
                } else {
                    self.semantic(initializer, state)
                };
                for extra in extra_initializers.iter() {
                    initialized = self.semantic(extra, initialized);
                }
                self.loop_fix(
                    initialized,
                    CondKind::Expr(condition),
                    body,
                    Some(iterator),
                    extra_iterators,
                    true,
                )
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                let selected = self.expression(selector, state);
                let outer_breaks = std::mem::take(&mut self.breaks);
                let mut ends: Vec<HashSet<usize>> = Vec::new();
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        ends.push(self.statement(body, selected.clone()));
                    }
                }
                ends.push(self.statement(default, selected));
                ends.extend(self.breaks.iter().cloned());
                self.breaks = outer_breaks;
                join_list(&ends)
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                let collected = self.expression(collection, state);
                self.loop_fix(collected, CondKind::Identity, body, None, &[], true)
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                let after = self.expression(initializer, state);
                self.statement(body, after)
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                // 候选局部不在 try 里；try 里的读写与它无关，状态原样穿过。
                let mut joined = self.statement(body, state.clone());
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        let clause_state = self.statement(&clause.body, state.clone());
                        joined = join_sets(&joined, &clause_state);
                    }
                } else {
                    let handler_state = self.statement(handler, state.clone());
                    joined = join_sets(&joined, &handler_state);
                }
                if let Some(fin) = finally {
                    let fin_state = self.statement(fin, state.clone());
                    joined = join_sets(&joined, &fin_state);
                }
                joined
            }
            StructuredStatement::Break { .. } => {
                self.breaks.push(state);
                HashSet::new()
            }
            StructuredStatement::Continue { .. } => {
                self.continues.push(state);
                HashSet::new()
            }
            _ => state,
        }
    }

    fn loop_fix(
        &mut self,
        entry: HashSet<usize>,
        condition: CondKind,
        body: &StructuredStatement,
        iterator: Option<&SemanticStatement>,
        extra_iterators: &[SemanticStatement],
        condition_first: bool,
    ) -> HashSet<usize> {
        // 循环头的状态按不动点收：头 = 进来 ∪ 回边（体尾 / continue 经步进）。
        let key = stmt_ptr_of(body);
        let head = match self.heads.get(&key) {
            Some(known) => join_sets(known, &entry),
            None => entry,
        };
        let outer_breaks = std::mem::take(&mut self.breaks);
        let outer_continues = std::mem::take(&mut self.continues);
        let exit = if condition_first {
            let (when_true, when_false) = self.eval_condition(&condition, &head);
            let end = self.statement(body, when_true);
            let mut back: HashSet<usize> = self
                .continues
                .iter()
                .fold(end, |acc, item| join_sets(&acc, item));
            if let Some(iterator_stmt) = iterator {
                back = self.semantic(iterator_stmt, back);
            }
            for extra in extra_iterators {
                back = self.semantic(extra, back);
            }
            self.grow(key, &head, &back);
            let mut ends: Vec<HashSet<usize>> = self.breaks.clone();
            ends.push(when_false);
            join_list(&ends)
        } else {
            let end = self.statement(body, head.clone());
            let back: HashSet<usize> = self
                .continues
                .iter()
                .fold(end, |acc, item| join_sets(&acc, item));
            let (when_true, when_false) = self.eval_condition(&condition, &back);
            self.grow(key, &head, &when_true);
            let mut ends: Vec<HashSet<usize>> = self.breaks.clone();
            ends.push(when_false);
            join_list(&ends)
        };
        self.breaks = outer_breaks;
        self.continues = outer_continues;
        exit
    }

    fn eval_condition(
        &mut self,
        condition: &CondKind,
        state: &HashSet<usize>,
    ) -> (HashSet<usize>, HashSet<usize>) {
        match condition {
            CondKind::Expr(expr) => self.condition(expr, state.clone()),
            CondKind::Identity => (state.clone(), state.clone()),
        }
    }

    fn grow(&mut self, key: usize, head: &HashSet<usize>, back: &HashSet<usize>) {
        let grown = join_sets(head, back);
        if self.heads.get(&key) != Some(&grown) {
            self.heads.insert(key, grown);
            self.changed = true;
        }
    }

    fn semantic(&mut self, statement: &SemanticStatement, state: HashSet<usize>) -> HashSet<usize> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                if self.mine(target) {
                    // 新值读旧值（n = op_Increment(n)、q = q * r）是同一个变量上的更新，源码就是一个变量（n++）：
                    // 接着原来那张网。栈槽复用拆的是互不相关的值，那种整颗赋值不读旧值。
                    let after = self.expression(value, state);
                    if self.reads_self(value) {
                        self.modify(target, &after, None, true)
                    } else {
                        self.define_whole(target)
                    }
                } else if let Some(root) = self.root_ref(target) {
                    // 目标的接收者是局部本身，不求值；先求右边。直接字段写只换掉那一格，更深的（v.a.b = x）在 a 那一格上改；
                    // 量不出布局时在原值上改。
                    let after = self.expression(value, state);
                    let top = self.top_ref(target);
                    let slot = top.and_then(|field_expr| {
                        let SemanticExpressionKind::Field { key, .. } = &field_expr.kind else {
                            return None;
                        };
                        self.layout.as_ref().and_then(|layout| layout.slot(key))
                    });
                    match (top, slot) {
                        (Some(field_expr), Some(slot_value))
                            if ptr_of(field_expr) == ptr_of(target) =>
                        {
                            self.define_slot(root, &after, slot_value)
                        }
                        (Some(_), Some(slot_value)) => {
                            let only: HashSet<i32> = HashSet::from([slot_value]);
                            self.modify(root, &after, Some(&only), false)
                        }
                        _ => self.modify(root, &after, None, false),
                    }
                } else {
                    let after_target = self.expression(target, state);
                    self.expression(value, after_target)
                }
            }
            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. } => {
                let mut current = state;
                for root in stmt_root_refs(statement) {
                    current = self.expression(root, current);
                }
                HashSet::new()
            }
            _ => {
                let residue =
                    matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. });
                if residue {
                    self.residue += 1;
                }
                let mut current = state;
                for root in stmt_root_refs(statement) {
                    current = self.expression(root, current);
                }
                if residue {
                    self.residue -= 1;
                }
                current
            }
        }
    }

    /// <summary>条件求值：给出为真、为假两条路上的状态（短路的另一侧只在一条路上求值）。</summary>
    fn condition(
        &mut self,
        condition: &SemanticExpression,
        state: HashSet<usize>,
    ) -> (HashSet<usize>, HashSet<usize>) {
        match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" => {
                let (left_true, left_false) = self.condition(left, state);
                let (right_true, right_false) = self.condition(right, left_true);
                (right_true, join_sets(&left_false, &right_false))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" => {
                let (left_true, left_false) = self.condition(left, state);
                let (right_true, right_false) = self.condition(right, left_false);
                (join_sets(&left_true, &right_true), right_false)
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                let (when_true, when_false) = self.condition(operand, state);
                (when_false, when_true)
            }
            _ => {
                let after = self.expression(condition, state);
                (after.clone(), after)
            }
        }
    }

    /// <summary>表达式按求值顺序走：短路与 ?: 的分支只是可能求值。</summary>
    fn expression(
        &mut self,
        expression: &SemanticExpression,
        state: HashSet<usize>,
    ) -> HashSet<usize> {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => {
                if self.mine(expression) {
                    self.use_occ(expression, &state, None);
                }
                state
            }
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                key,
            } if self.mine(receiver) => {
                // 读一个字段只连那一格的写。
                let slots: Option<HashSet<i32>> = if self.residue == 0 {
                    self.layout
                        .as_ref()
                        .and_then(|layout| layout.slot(key))
                        .map(|slot| HashSet::from([slot]))
                } else {
                    None
                };
                self.use_occ(receiver, &state, slots.as_ref());
                state
            }
            SemanticExpressionKind::Binary { operator, .. }
                if operator.as_ref() == "&&" || operator.as_ref() == "||" =>
            {
                let (when_true, when_false) = self.condition(expression, state);
                join_sets(&when_true, &when_false)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "cselect" || name.as_ref() == "ssa.select")
                && arguments.len() == 3 =>
            {
                let (when_true, when_false) = self.condition(&arguments[0], state);
                let first_state = self.expression(&arguments[1], when_true);
                let second_state = self.expression(&arguments[2], when_false);
                join_sets(&first_state, &second_state)
            }
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                self.residue += 1;
                let mut current = state;
                for child in children_refs(expression) {
                    current = self.expression(child, current);
                }
                self.residue -= 1;
                current
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "pre_inc" | "post_inc" | "pre_dec" | "post_dec"
                ) =>
            {
                if self.mine(operand) {
                    self.modify(operand, &state, None, true)
                } else if let Some(root) = self.root_ref(operand) {
                    self.modify(root, &state, None, true)
                } else {
                    self.expression(operand, state)
                }
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => {
                let mut current = state;
                let mut outs: Vec<&SemanticExpression> = Vec::new();
                for (index, argument) in arguments.iter().enumerate() {
                    let direction: Option<ByRefDirection> =
                        if !parameter_types.is_empty() && index < parameter_types.len() {
                            match &parameter_types[index] {
                                TypeConstraint::ManagedByRef { direction, .. } => Some(*direction),
                                _ => None,
                            }
                        } else {
                            None
                        };
                    if self.mine(argument) && direction == Some(ByRefDirection::Out) {
                        outs.push(argument);
                    } else if self.mine(argument) && direction == Some(ByRefDirection::Ref) {
                        current = self.modify(argument, &current, None, true);
                    } else if self.mine(argument) {
                        self.use_occ(argument, &current, None);
                    } else {
                        current = self.expression(argument, current);
                    }
                }
                for written in outs {
                    current = self.define_whole(written);
                }
                current
            }
            SemanticExpressionKind::Call {
                receiver,
                method,
                parameter_types,
                arguments,
                structure_return,
                ..
            } => {
                let mut current = state;
                if let Some(receiver_expr) = receiver {
                    // 以它为接收者的实例调用：值类型的 this 按引用传，方法里可能改它。
                    current = if self.mine(receiver_expr) {
                        self.modify(receiver_expr, &current, None, true)
                    } else {
                        self.expression(receiver_expr, current)
                    };
                }
                let unresolved = method.is_none() && parameter_types.is_empty();
                let mut outs: Vec<&SemanticExpression> = Vec::new();
                for (index, argument) in arguments.iter().enumerate() {
                    let direction: Option<ByRefDirection> =
                        if !parameter_types.is_empty() && index < parameter_types.len() {
                            match &parameter_types[index] {
                                TypeConstraint::ManagedByRef { direction, .. } => Some(*direction),
                                _ => None,
                            }
                        } else {
                            None
                        };
                    if self.mine(argument) && direction == Some(ByRefDirection::Out) {
                        outs.push(argument);
                    } else if self.mine(argument)
                        && (direction == Some(ByRefDirection::Ref) || unresolved)
                    {
                        current = self.modify(argument, &current, None, true);
                    } else if self.mine(argument) {
                        let viewed = if self.residue == 0 {
                            self.viewed(expression, index)
                        } else {
                            None
                        };
                        self.use_occ(argument, &current, viewed.as_ref());
                    } else {
                        current = self.expression(argument, current);
                    }
                }
                if let Some(structure) = structure_return {
                    current = if self.mine(structure) {
                        self.define_whole(structure)
                    } else {
                        self.expression(structure, current)
                    };
                }
                // out 实参在调用返回之后才算写：整颗换成新值，一张新网的开始（C# `Define`）。
                for written in outs {
                    current = self.define_whole(written);
                }
                current
            }
            SemanticExpressionKind::Lambda { .. } => state,
            _ => {
                let mut current = state;
                for child in children_refs(expression) {
                    current = self.expression(child, current);
                }
                current
            }
        }
    }
}

fn join_sets(left: &HashSet<usize>, right: &HashSet<usize>) -> HashSet<usize> {
    left.union(right).copied().collect()
}

fn join_list(states: &[HashSet<usize>]) -> HashSet<usize> {
    states
        .iter()
        .fold(HashSet::new(), |acc, item| join_sets(&acc, item))
}

// 最终改名：by-ref 重写（身份按 distinctified 树上节点的指针认 renames）。
fn rw_stmt(statement: &StructuredStatement, renames: &HashMap<usize, i32>) -> StructuredStatement {
    match statement {
        StructuredStatement::Semantic {
            statement,
            evidence,
        } => StructuredStatement::Semantic {
            statement: rw_semantic(statement, renames),
            evidence: evidence.clone(),
        },
        StructuredStatement::Block {
            statements,
            evidence,
        } => StructuredStatement::Block {
            statements: Arc::from(
                statements
                    .iter()
                    .map(|item| rw_stmt(item, renames))
                    .collect::<Vec<_>>(),
            ),
            evidence: evidence.clone(),
        },
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: Arc::new(rw_expr(condition, renames)),
            then: Box::new(rw_stmt(then, renames)),
            otherwise: otherwise
                .as_ref()
                .map(|other| Box::new(rw_stmt(other, renames))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: Arc::new(rw_expr(condition, renames)),
            body: Box::new(rw_stmt(body, renames)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(rw_stmt(body, renames)),
            condition: Arc::new(rw_expr(condition, renames)),
            evidence: evidence.clone(),
        },
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            evidence,
            extra_initializers,
            extra_iterators,
        } => StructuredStatement::For {
            initializer: rw_semantic(initializer, renames),
            condition: Arc::new(rw_expr(condition, renames)),
            iterator: rw_semantic(iterator, renames),
            body: Box::new(rw_stmt(body, renames)),
            evidence: evidence.clone(),
            extra_initializers: Arc::from(
                extra_initializers
                    .iter()
                    .map(|extra| rw_semantic(extra, renames))
                    .collect::<Vec<_>>(),
            ),
            extra_iterators: Arc::from(
                extra_iterators
                    .iter()
                    .map(|extra| rw_semantic(extra, renames))
                    .collect::<Vec<_>>(),
            ),
        },
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            evidence,
            typed_item,
        } => StructuredStatement::ForEach {
            item: item.clone(),
            collection: Arc::new(rw_expr(collection, renames)),
            body: Box::new(rw_stmt(body, renames)),
            evidence: evidence.clone(),
            typed_item: *typed_item,
        },
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } => StructuredStatement::Using {
            resource: Arc::new(rw_expr(resource, renames)),
            initializer: Arc::new(rw_expr(initializer, renames)),
            body: Box::new(rw_stmt(body, renames)),
            evidence: evidence.clone(),
            is_lock: *is_lock,
        },
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            let rebuilt_cases: Vec<StructuredStatement> = cases
                .iter()
                .map(|item| {
                    if let StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } = item
                    {
                        StructuredStatement::SwitchCase {
                            matches: Arc::from(
                                matches
                                    .iter()
                                    .map(|matched| rw_expr(matched, renames))
                                    .collect::<Vec<_>>(),
                            ),
                            body: Box::new(rw_stmt(body, renames)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    } else {
                        item.clone()
                    }
                })
                .collect();
            StructuredStatement::Switch {
                selector: Arc::new(rw_expr(selector, renames)),
                cases: Arc::from(rebuilt_cases),
                default: Box::new(rw_stmt(default, renames)),
                evidence: evidence.clone(),
            }
        }
        StructuredStatement::Try {
            body,
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
        } => StructuredStatement::Try {
            body: Box::new(rw_stmt(body, renames)),
            handler: Box::new(rw_stmt(handler, renames)),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: Arc::from(
                catches
                    .iter()
                    .map(|clause| CatchClause {
                        body: Box::new(rw_stmt(&clause.body, renames)),
                        evidence: clause.evidence.clone(),
                        exception: clause.exception.clone(),
                        catch_type: clause.catch_type.clone(),
                        filter: clause.filter.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            finally: finally.as_ref().map(|fin| Box::new(rw_stmt(fin, renames))),
            is_fault: *is_fault,
        },
        other => other.clone(),
    }
}

fn rw_semantic(statement: &SemanticStatement, renames: &HashMap<usize, i32>) -> SemanticStatement {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(rw_expr(target, renames)),
                value: Arc::new(rw_expr(value, renames)),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Expression { value } => SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: Arc::new(rw_expr(value, renames)),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Return { value } => SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: value.as_ref().map(|v| Arc::new(rw_expr(v, renames))),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Throw {
            value,
            runtime_raised,
            is_rethrow,
        } => SemanticStatement {
            kind: SemanticStatementKind::Throw {
                value: Arc::new(rw_expr(value, renames)),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } => SemanticStatement {
            kind: SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: Arc::from(
                    arguments
                        .iter()
                        .map(|argument| rw_expr(argument, renames))
                        .collect::<Vec<_>>(),
                ),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => SemanticStatement {
            kind: SemanticStatementKind::ConditionalBranch {
                condition: Arc::new(rw_expr(condition, renames)),
                true_block: *true_block,
                false_block: *false_block,
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::IndirectBranch { target } => SemanticStatement {
            kind: SemanticStatementKind::IndirectBranch {
                target: Arc::new(rw_expr(target, renames)),
            },
            evidence: statement.evidence.clone(),
        },
        _ => statement.clone(),
    }
}

fn rw_expr(expression: &SemanticExpression, renames: &HashMap<usize, i32>) -> SemanticExpression {
    if matches!(expression.kind, SemanticExpressionKind::Local { .. })
        && let Some(renamed) = renames.get(&ptr_of(expression))
    {
        return with_local_id(expression, *renamed);
    }

    let mut owned = expression.clone();
    match &mut owned.kind {
        SemanticExpressionKind::Binary { left, right, .. } => {
            let new_left = rw_expr(left, renames);
            *left = Arc::new(new_left);
            let new_right = rw_expr(right, renames);
            *right = Arc::new(new_right);
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            let new_operand = rw_expr(operand, renames);
            *operand = Arc::new(new_operand);
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            structure_return,
            hidden_method_info,
            ..
        } => {
            if let Some(receiver_arc) = receiver {
                let replaced = rw_expr(receiver_arc, renames);
                *receiver_arc = Arc::new(replaced);
            }
            let current: Vec<SemanticExpression> = arguments
                .iter()
                .map(|argument| rw_expr(argument, renames))
                .collect();
            *arguments = Arc::from(current);
            if let Some(structure_arc) = structure_return {
                let replaced = rw_expr(structure_arc, renames);
                *structure_arc = Arc::new(replaced);
            }
            if let Some(hidden_arc) = hidden_method_info {
                let replaced = rw_expr(hidden_arc, renames);
                *hidden_arc = Arc::new(replaced);
            }
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            if let Some(receiver_arc) = receiver {
                let replaced = rw_expr(receiver_arc, renames);
                *receiver_arc = Arc::new(replaced);
            }
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } => {
            let new_array = rw_expr(array, renames);
            *array = Arc::new(new_array);
            let new_index = rw_expr(index, renames);
            *index = Arc::new(new_index);
            if let Some(second_arc) = second {
                let replaced = rw_expr(second_arc, renames);
                *second_arc = Arc::new(replaced);
            }
            let current: Vec<SemanticExpression> = extra_indices
                .iter()
                .map(|extra| rw_expr(extra, renames))
                .collect();
            *extra_indices = Arc::from(current);
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            let current: Vec<SemanticExpression> = arguments
                .iter()
                .map(|argument| rw_expr(argument, renames))
                .collect();
            *arguments = Arc::from(current);
        }
        SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } => {
            let new_length = rw_expr(length, renames);
            *length = Arc::new(new_length);
            let extras: Vec<SemanticExpression> = extra_lengths
                .iter()
                .map(|extra| rw_expr(extra, renames))
                .collect();
            *extra_lengths = Arc::from(extras);
            let current: Vec<SemanticExpression> = elements
                .iter()
                .map(|element| rw_expr(element, renames))
                .collect();
            *elements = Arc::from(current);
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            structure_return,
            float_registers,
            ..
        } => {
            let current: Vec<SemanticExpression> = arguments
                .iter()
                .map(|argument| rw_expr(argument, renames))
                .collect();
            *arguments = Arc::from(current);
            if let Some(structure_arc) = structure_return {
                let replaced = rw_expr(structure_arc, renames);
                *structure_arc = Arc::new(replaced);
            }
            let floats: Vec<SemanticExpression> = float_registers
                .iter()
                .map(|float| rw_expr(float, renames))
                .collect();
            *float_registers = Arc::from(floats);
        }
        SemanticExpressionKind::Lambda { body, .. } => {
            let current: Vec<SemanticStatement> = body
                .iter()
                .map(|stmt| rw_semantic(stmt, renames))
                .collect();
            *body = Arc::from(current);
        }
        SemanticExpressionKind::Await { expression } => {
            let replaced = rw_expr(expression, renames);
            *expression = Arc::new(replaced);
        }
        SemanticExpressionKind::StackAlloc { count, .. } => {
            let replaced = rw_expr(count, renames);
            *count = Arc::new(replaced);
        }
        SemanticExpressionKind::Dereference { pointer } => {
            let replaced = rw_expr(pointer, renames);
            *pointer = Arc::new(replaced);
        }
        SemanticExpressionKind::AddressOf { target } => {
            let replaced = rw_expr(target, renames);
            *target = Arc::new(replaced);
        }
        _ => {}
    }
    owned
}
