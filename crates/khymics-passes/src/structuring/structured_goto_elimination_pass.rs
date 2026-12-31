//! Port of `Khymics.Decompiler/Structuring/StructuredGotoEliminationPass.cs`
//! (1693 lines): 收尾——前面各趟按形状收不掉的 goto 在这里一律换成结构化控制流
//! （Erosa–Hendren 式消除）。两条对任何 goto 都成立的变换（外移 + 同层消除）
//! 外加一个布尔控制标志；跨 finally 的跳转、跳进块里的 goto、区间里夹着别处要
//! 跳进来的标签、包成循环后会改绑的 break / continue 不动。每消掉一个标签与改写
//! 前的树做一次 `FlowEquivalence` 核对，对不上就撤回这个标签。
//!
//! NOTE(port): C# 内部 `Tree`/`Node`/`Compound`/`NodeList` 是可变对象图（节点带
//! `Owner` 回指针、按引用身份在语句表间搬动）。Rust 侧以
//! `Rc<RefCell<NodeObj>>` / `Rc<RefCell<ListObj>>` 的共享节点镜像同一对象图：
//! 身份比较走 `Rc::ptr_eq`，表间搬动走克隆引用并改写 `owner`，逐句对应 C# 的
//! `Items.Add/Insert/Remove/Set` 序列。`Tree.ToStatement` 里 `with` 记录复制
//! 落为按模板变体重建（其余字段逐字克隆）。

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::OnceLock;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::flow_equivalence::{FlowEquivalence, FlowVerdict};
use super::semantic_local_collector::SemanticLocalCollector;
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `MaximumRounds`。
const MAXIMUM_ROUNDS: usize = 6;
/// C# `Eliminator.MaximumExitTailStatements`。
const MAXIMUM_EXIT_TAIL_STATEMENTS: usize = 1;
/// C# `Eliminator.MaximumExitTailCopies`。
const MAXIMUM_EXIT_TAIL_COPIES: usize = 24;

/// C# `IL2CPP_TRACE_GOTOELIM=1` 的环境开关（静态只读一次）。
fn trace() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_GOTOELIM") == Some("1"))
}

/// C# `Bool`：宽 1 的无符号整数类型。
fn bool_type() -> TypeConstraint {
    TypeConstraint::Integer {
        width: 1,
        signedness: Signedness::Unsigned,
        evidence: EvidenceSet::empty(),
        is_character: false,
        is_zero_literal: false,
    }
}

/// C# `Role` 枚举：一张语句表在外层语句里的角色。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Root,
    Then,
    Else,
    LoopBody,
    Case,
    Default,
    TryBody,
    CatchHandler,
    FinallyBody,
    FinallyHandler,
    UsingBody,
    BlockBody,
}

/// C# `Node` 变体面：`Leaf`（模板即语句本身）或 `Compound`（模板 + 子语句表）。
enum NodeKind {
    Leaf(StructuredStatement),
    Compound(CompoundData),
}

/// C# `Compound`。
struct CompoundData {
    template: StructuredStatement,
    children: Vec<Option<ListRef>>,
}

/// C# `Node`（带可改写的 `Owner` 回指针）。
struct NodeObj {
    owner: Option<ListRef>,
    kind: NodeKind,
}

/// C# `NodeList`。
struct ListObj {
    items: Vec<NodeRef>,
    parent: Option<NodeRef>,
    role: Role,
}

type NodeRef = Rc<RefCell<NodeObj>>;
type ListRef = Rc<RefCell<ListObj>>;

fn new_node(kind: NodeKind) -> NodeRef {
    Rc::new(RefCell::new(NodeObj { owner: None, kind }))
}

fn new_list(parent: Option<NodeRef>, role: Role) -> ListRef {
    Rc::new(RefCell::new(ListObj {
        items: Vec::new(),
        parent,
        role,
    }))
}

fn node_ptr_eq(left: &NodeRef, right: &NodeRef) -> bool {
    Rc::ptr_eq(left, right)
}

fn list_ptr_eq(left: &ListRef, right: &ListRef) -> bool {
    Rc::ptr_eq(left, right)
}

fn node_owner_list(node: &NodeRef) -> Option<ListRef> {
    node.borrow().owner.clone()
}

fn node_owner(node: &NodeRef) -> ListRef {
    node_owner_list(node).expect("节点恒有 Owner 语句表")
}

fn set_node_owner(node: &NodeRef, list: &ListRef) {
    node.borrow_mut().owner = Some(list.clone());
}

fn list_parent(list: &ListRef) -> Option<NodeRef> {
    list.borrow().parent.clone()
}

fn list_role(list: &ListRef) -> Role {
    list.borrow().role
}

fn list_items(list: &ListRef) -> Vec<NodeRef> {
    list.borrow().items.clone()
}

fn list_len(list: &ListRef) -> usize {
    list.borrow().items.len()
}

fn list_add(list: &ListRef, node: &NodeRef) {
    set_node_owner(node, list);
    list.borrow_mut().items.push(node.clone());
}

fn list_index_of(list: &ListRef, node: &NodeRef) -> Option<usize> {
    list.borrow()
        .items
        .iter()
        .position(|item| node_ptr_eq(item, node))
}

fn list_insert(list: &ListRef, index: usize, node: &NodeRef) {
    set_node_owner(node, list);
    list.borrow_mut().items.insert(index, node.clone());
}

fn list_insert_range(list: &ListRef, mut index: usize, nodes: Vec<NodeRef>) {
    for node in nodes {
        list_insert(list, index, &node);
        index += 1;
    }
}

fn list_remove_at(list: &ListRef, index: usize) -> NodeRef {
    list.borrow_mut().items.remove(index)
}

fn list_remove_range(list: &ListRef, start: usize, count: usize) {
    list.borrow_mut()
        .items
        .drain(start..start + count)
        .for_each(drop);
}

fn list_set(list: &ListRef, index: usize, node: &NodeRef) {
    set_node_owner(node, list);
    list.borrow_mut().items[index] = node.clone();
}

fn list_clear(list: &ListRef) {
    list.borrow_mut().items.clear();
}

fn list_get_range(list: &ListRef, start: usize, count: usize) -> Vec<NodeRef> {
    list_items(list)[start..start + count].to_vec()
}

fn is_leaf(node: &NodeRef) -> bool {
    matches!(node.borrow().kind, NodeKind::Leaf(_))
}

fn is_compound(node: &NodeRef) -> bool {
    matches!(node.borrow().kind, NodeKind::Compound(_))
}

fn leaf_statement(node: &NodeRef) -> Option<StructuredStatement> {
    match &node.borrow().kind {
        NodeKind::Leaf(statement) => Some(statement.clone()),
        NodeKind::Compound(_) => None,
    }
}

fn compound_template(node: &NodeRef) -> Option<StructuredStatement> {
    match &node.borrow().kind {
        NodeKind::Compound(compound) => Some(compound.template.clone()),
        NodeKind::Leaf(_) => None,
    }
}

fn compound_children(node: &NodeRef) -> Vec<Option<ListRef>> {
    match &node.borrow().kind {
        NodeKind::Compound(compound) => compound.children.clone(),
        NodeKind::Leaf(_) => Vec::new(),
    }
}

fn set_compound_children(node: &NodeRef, children: Vec<Option<ListRef>>) {
    if let NodeKind::Compound(compound) = &mut node.borrow_mut().kind {
        compound.children = children;
    }
}

fn set_compound_child(node: &NodeRef, index: usize, child: Option<ListRef>) {
    if let NodeKind::Compound(compound) = &mut node.borrow_mut().kind {
        if index < compound.children.len() {
            compound.children[index] = child;
        } else {
            compound.children.push(child);
        }
    }
}

fn compound_child(node: &NodeRef, index: usize) -> ListRef {
    compound_children(node)
        .into_iter()
        .nth(index)
        .flatten()
        .expect("复合语句的子语句表恒存在")
}

fn compound_child_opt(node: &NodeRef, index: usize) -> Option<ListRef> {
    compound_children(node).into_iter().nth(index).flatten()
}

fn blank_compound(template: StructuredStatement) -> NodeRef {
    new_node(NodeKind::Compound(CompoundData {
        template,
        children: Vec::new(),
    }))
}

/// C# `Tree`：把结构化树拆成节点图、改完再拼回 `Block`。
struct Tree {
    root: ListRef,
}

fn build_list(statement: &StructuredStatement, parent: Option<NodeRef>, role: Role) -> ListRef {
    let list = new_list(parent, role);
    match statement {
        StructuredStatement::Block { statements, .. } => {
            for item in statements.iter() {
                let node = build_node(item.clone());
                list_add(&list, &node);
            }
        }
        // NOTE(port): C# 形参类型恒为 `Block`；非 Block 体按单句表兜底，
        // 拼回时经工厂统一成 Block（与 C# 类型不变式等价）。
        _ => {
            let node = build_node(statement.clone());
            list_add(&list, &node);
        }
    }
    list
}

fn build_node(statement: StructuredStatement) -> NodeRef {
    match &statement {
        StructuredStatement::Block { .. } => {
            let node = blank_compound(statement.clone());
            let child = build_list(&statement, Some(node.clone()), Role::BlockBody);
            set_compound_children(&node, vec![Some(child)]);
            node
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let node = blank_compound(statement.clone());
            let then_list = build_list(then, Some(node.clone()), Role::Then);
            let else_list = otherwise
                .as_ref()
                .map(|otherwise| build_list(otherwise, Some(node.clone()), Role::Else));
            set_compound_children(&node, vec![Some(then_list), else_list]);
            node
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. } => {
            let node = blank_compound(statement.clone());
            let body_list = build_list(body, Some(node.clone()), Role::LoopBody);
            set_compound_children(&node, vec![Some(body_list)]);
            node
        }
        StructuredStatement::Using { body, .. } => {
            let node = blank_compound(statement.clone());
            let body_list = build_list(body, Some(node.clone()), Role::UsingBody);
            set_compound_children(&node, vec![Some(body_list)]);
            node
        }
        StructuredStatement::Switch { cases, default, .. } => {
            let node = blank_compound(statement.clone());
            let mut children: Vec<Option<ListRef>> = Vec::new();
            for item in cases.iter() {
                let case_body: &StructuredStatement = match item {
                    StructuredStatement::SwitchCase { body, .. } => body,
                    other => other,
                };
                children.push(Some(build_list(case_body, Some(node.clone()), Role::Case)));
            }
            children.push(Some(build_list(default, Some(node.clone()), Role::Default)));
            set_compound_children(&node, children);
            node
        }
        StructuredStatement::Try { .. } => {
            let node = blank_compound(statement.clone());
            let StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                is_finally,
                ..
            } = &statement
            else {
                unreachable!("已按 Try 变体分派")
            };
            // C# `region.EffectiveFinally is not null ? Role.FinallyBody : Role.TryBody`。
            let body_role = if statement.try_effective_finally().is_some() {
                Role::FinallyBody
            } else {
                Role::TryBody
            };
            let mut children: Vec<Option<ListRef>> =
                vec![Some(build_list(body, Some(node.clone()), body_role))];
            if !catches.is_empty() {
                for clause in catches.iter() {
                    children.push(Some(build_list(
                        &clause.body,
                        Some(node.clone()),
                        Role::CatchHandler,
                    )));
                }
                if let Some(multi_finally) = finally {
                    children.push(Some(build_list(
                        multi_finally,
                        Some(node.clone()),
                        Role::FinallyHandler,
                    )));
                }
            } else {
                let handler_role = if *is_finally {
                    Role::FinallyHandler
                } else {
                    Role::CatchHandler
                };
                children.push(Some(build_list(handler, Some(node.clone()), handler_role)));
                if let Some(combined_finally) = finally
                    && !std::ptr::eq(combined_finally.as_ref(), handler.as_ref())
                {
                    children.push(Some(build_list(
                        combined_finally,
                        Some(node.clone()),
                        Role::FinallyHandler,
                    )));
                }
            }
            set_compound_children(&node, children);
            node
        }
        _ => new_node(NodeKind::Leaf(statement)),
    }
}

impl Tree {
    fn from_block(body: &StructuredStatement) -> Self {
        Self {
            root: build_list(body, None, Role::Root),
        }
    }

    fn mentions(&self, local: i32) -> bool {
        let block = self.to_block();
        StructuredExpressionWalk::all(&block).iter().any(|expression| {
            matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
        })
    }

    fn to_block(&self) -> StructuredStatement {
        to_block_list(&self.root)
    }

    /// C# `TargetedLabels`：有 goto 指向的标签，深的先、同深度靠后的先。
    fn targeted_labels(&self) -> Vec<Arc<str>> {
        let mut targeted: HashSet<Arc<str>> = HashSet::new();
        let mut labels: Vec<(Arc<str>, usize, usize)> = Vec::new();
        let mut order = 0usize;
        for node in descendants(&self.root) {
            order += 1;
            let Some(statement) = leaf_statement(&node) else {
                continue;
            };
            match &statement {
                StructuredStatement::Goto { target_label, .. } => {
                    targeted.insert(target_label.clone());
                }
                StructuredStatement::Label { name, .. } => {
                    labels.push((name.clone(), depth(&node_owner(&node)), order));
                }
                _ => {}
            }
        }
        labels.retain(|(name, _, _)| targeted.contains(name));
        labels.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| right.2.cmp(&left.2)));
        labels.into_iter().map(|(name, _, _)| name).collect()
    }

    /// C# `Cleanup`：没人跳的标签删掉、守卫合并、没人读的标志连同赋值删掉、空守卫删掉等。
    fn cleanup(&self, flags: &HashSet<i32>) {
        cleanup_tree(&self.root, flags);
    }
}

fn to_block_list(list: &ListRef) -> StructuredStatement {
    StructuredStatementFactory::block(
        list_items(list)
            .iter()
            .map(|node| to_statement(node))
            .collect::<Vec<_>>(),
    )
}

fn template_variant_name(template: &StructuredStatement) -> &'static str {
    match template {
        StructuredStatement::Semantic { .. } => "Semantic",
        StructuredStatement::Block { .. } => "Block",
        StructuredStatement::If { .. } => "If",
        StructuredStatement::While { .. } => "While",
        StructuredStatement::DoWhile { .. } => "DoWhile",
        StructuredStatement::For { .. } => "For",
        StructuredStatement::ForEach { .. } => "ForEach",
        StructuredStatement::Using { .. } => "Using",
        StructuredStatement::Break { .. } => "Break",
        StructuredStatement::Continue { .. } => "Continue",
        StructuredStatement::Label { .. } => "Label",
        StructuredStatement::Goto { .. } => "Goto",
        StructuredStatement::GotoCase { .. } => "GotoCase",
        StructuredStatement::SwitchCase { .. } => "SwitchCase",
        StructuredStatement::Switch { .. } => "Switch",
        StructuredStatement::Try { .. } => "Try",
    }
}

fn to_statement(node: &NodeRef) -> StructuredStatement {
    if let Some(statement) = leaf_statement(node) {
        return statement;
    }
    let template = compound_template(node).expect("非 Leaf 节点恒为 Compound");
    match &template {
        StructuredStatement::Block { .. } => to_block_list(&compound_child(node, 0)),
        StructuredStatement::If {
            condition,
            evidence,
            ..
        } => {
            let then = to_block_list(&compound_child(node, 0));
            let otherwise: Option<Box<StructuredStatement>> = match compound_child_opt(node, 1) {
                Some(list) if !list_items(&list).is_empty() => Some(Box::new(to_block_list(&list))),
                _ => None,
            };
            let then_empty = matches!(&then, StructuredStatement::Block { statements, .. } if statements.is_empty());
            if then_empty && let Some(otherwise) = otherwise {
                // C# 空 then 时翻条件、用 else 当 then（`conditional with`）。
                return StructuredStatement::If {
                    condition: StructuredStatementFactory::negate(condition),
                    then: otherwise,
                    otherwise: None,
                    evidence: evidence.clone(),
                };
            }
            StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(then),
                otherwise,
                evidence: evidence.clone(),
            }
        }
        StructuredStatement::While {
            condition,
            evidence,
            ..
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(to_block_list(&compound_child(node, 0))),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body: _,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(to_block_list(&compound_child(node, 0))),
            condition: condition.clone(),
            evidence: evidence.clone(),
        },
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            evidence,
            extra_initializers,
            extra_iterators,
            ..
        } => StructuredStatement::For {
            initializer: initializer.clone(),
            condition: condition.clone(),
            iterator: iterator.clone(),
            body: Box::new(to_block_list(&compound_child(node, 0))),
            evidence: evidence.clone(),
            extra_initializers: extra_initializers.clone(),
            extra_iterators: extra_iterators.clone(),
        },
        StructuredStatement::ForEach {
            item,
            collection,
            evidence,
            typed_item,
            ..
        } => StructuredStatement::ForEach {
            item: item.clone(),
            collection: collection.clone(),
            body: Box::new(to_block_list(&compound_child(node, 0))),
            evidence: evidence.clone(),
            typed_item: *typed_item,
        },
        StructuredStatement::Using {
            resource,
            initializer,
            evidence,
            is_lock,
            ..
        } => StructuredStatement::Using {
            resource: resource.clone(),
            initializer: initializer.clone(),
            body: Box::new(to_block_list(&compound_child(node, 0))),
            evidence: evidence.clone(),
            is_lock: *is_lock,
        },
        StructuredStatement::Switch {
            selector,
            cases,
            evidence,
            ..
        } => {
            let new_cases: Vec<StructuredStatement> = cases
                .iter()
                .enumerate()
                .map(|(index, item)| match item {
                    StructuredStatement::SwitchCase {
                        matches,
                        evidence: case_evidence,
                        includes_default,
                        ..
                    } => StructuredStatement::SwitchCase {
                        matches: matches.clone(),
                        body: Box::new(to_block_list(&compound_child(node, index))),
                        evidence: case_evidence.clone(),
                        includes_default: *includes_default,
                    },
                    other => other.clone(),
                })
                .collect();
            let last = compound_children(node).len() - 1;
            StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(new_cases),
                default: Box::new(to_block_list(&compound_child(node, last))),
                evidence: evidence.clone(),
            }
        }
        StructuredStatement::Try {
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
            ..
        } => {
            if !catches.is_empty() {
                let new_catches: Vec<super::structured_ast::CatchClause> = catches
                    .iter()
                    .enumerate()
                    .map(|(index, clause)| super::structured_ast::CatchClause {
                        body: Box::new(to_block_list(&compound_child(node, 1 + index))),
                        evidence: clause.evidence.clone(),
                        exception: clause.exception.clone(),
                        catch_type: clause.catch_type.clone(),
                        filter: clause.filter.clone(),
                    })
                    .collect();
                let multi_finally = if finally.is_some() {
                    Some(Box::new(to_block_list(&compound_child(
                        node,
                        1 + catches.len(),
                    ))))
                } else {
                    None
                };
                StructuredStatement::Try {
                    body: Box::new(to_block_list(&compound_child(node, 0))),
                    handler: handler.clone(),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: Arc::from(new_catches),
                    finally: multi_finally,
                    is_fault: *is_fault,
                }
            } else {
                // C# `region.Finally is { } cf && !ReferenceEquals(cf, region.Handler)`：
                // 第 2 张子表存在 ⇔ 建树时放进来过（多 catch 旧口径 finally 与 handler
                // 同对象时只有 [体, 处理器] 两表）。
                let new_finally = if finally.is_some() && compound_children(node).len() > 2 {
                    Some(Box::new(to_block_list(&compound_child(node, 2))))
                } else {
                    finally.clone()
                };
                StructuredStatement::Try {
                    body: Box::new(to_block_list(&compound_child(node, 0))),
                    handler: Box::new(to_block_list(&compound_child(node, 1))),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: new_finally,
                    is_fault: *is_fault,
                }
            }
        }
        _ => panic!(
            "StructuredGotoEliminationPass: 未知复合模板 {}",
            template_variant_name(&template)
        ),
    }
}

/// C# `Descendants`：先序（含自身子树全部节点）。
fn descendants(list: &ListRef) -> Vec<NodeRef> {
    let mut result: Vec<NodeRef> = Vec::new();
    for node in list_items(list) {
        result.push(node.clone());
        if is_compound(&node) {
            for child in compound_children(&node).into_iter().flatten() {
                result.extend(descendants(&child));
            }
        }
    }
    result
}

/// C# `Depth`。
fn depth(list: &ListRef) -> usize {
    let mut depth = 0usize;
    let mut current = list.clone();
    while let Some(parent) = list_parent(&current) {
        depth += 1;
        match node_owner_list(&parent) {
            Some(owner) => current = owner,
            None => break,
        }
    }
    depth
}

fn walk_local_ids(expression: &Arc<SemanticExpression>) -> Vec<i32> {
    SemanticExpressionWalk::all(Some(expression))
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .collect()
}

fn walk_statement_local_ids(statement: &SemanticStatement) -> Vec<i32> {
    SemanticExpressionWalk::all_statement(statement)
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .collect()
}

/// C# `ReadLocals`：节点自身（不含子语句表）读到的局部。
fn read_locals(node: &NodeRef) -> Vec<i32> {
    if let Some(statement) = leaf_statement(node) {
        if let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = &statement
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
        {
            return walk_local_ids(value);
        }
        return StructuredExpressionWalk::all(&statement)
            .iter()
            .filter_map(|expression| match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
    }
    let Some(template) = compound_template(node) else {
        return Vec::new();
    };
    match &template {
        StructuredStatement::If { condition, .. } => walk_local_ids(condition),
        StructuredStatement::While { condition, .. } => walk_local_ids(condition),
        StructuredStatement::DoWhile { condition, .. } => walk_local_ids(condition),
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            ..
        } => {
            let mut ids = walk_statement_local_ids(initializer);
            ids.extend(walk_local_ids(condition));
            ids.extend(walk_statement_local_ids(iterator));
            ids
        }
        StructuredStatement::ForEach { collection, .. } => walk_local_ids(collection),
        StructuredStatement::Using { initializer, .. } => walk_local_ids(initializer),
        StructuredStatement::Switch { selector, .. } => walk_local_ids(selector),
        _ => Vec::new(),
    }
}

/// C# `EndsWithSet`。
fn ends_with_set(list: &ListRef, flag: i32) -> bool {
    let items = list_items(list);
    let Some(last) = items.last() else {
        return false;
    };
    let Some(statement) = leaf_statement(last) else {
        return false;
    };
    matches!(
        &statement,
        StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
            ..
        } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == flag)
            && matches!(&value.kind, SemanticExpressionKind::Constant { value: ConstValue::Bool(true), .. })
    )
}

/// C# `Assigns`。
fn assigns(list: &ListRef, flag: i32) -> bool {
    descendants(list).iter().any(|node| {
        let Some(statement) = leaf_statement(node) else {
            return false;
        };
        matches!(
            &statement,
            StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, .. },
                    ..
                },
                ..
            } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == flag)
        )
    })
}

/// C# `GuardedFlag`：`!f` 里的标志编号（在 flags 里才算）。
fn guarded_flag(condition: &Arc<SemanticExpression>, flags: &HashSet<i32>) -> Option<i32> {
    if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind
        && operator.as_ref() == "!"
        && let SemanticExpressionKind::Local { id, .. } = &operand.kind
        && flags.contains(id)
    {
        return Some(*id);
    }
    None
}

/// C# `FlagTest`。
fn flag_test(condition: &Arc<SemanticExpression>, flags: &HashSet<i32>) -> bool {
    (matches!(&condition.kind, SemanticExpressionKind::Local { id, .. } if flags.contains(id)))
        || guarded_flag(condition, flags).is_some()
}

/// C# `FlagAssignment(Leaf, flags)`。
fn flag_assignment(node: &NodeRef, flags: &HashSet<i32>) -> Option<i32> {
    let statement = leaf_statement(node)?;
    if let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        ..
    } = &statement
        && let SemanticExpressionKind::Local { id, .. } = &target.kind
        && matches!(value.kind, SemanticExpressionKind::Constant { .. })
        && flags.contains(id)
    {
        return Some(*id);
    }
    None
}

fn template_if_condition(node: &NodeRef) -> Option<Arc<SemanticExpression>> {
    match compound_template(node) {
        Some(StructuredStatement::If { condition, .. }) => Some(condition),
        _ => None,
    }
}

fn child_list_is_empty(node: &NodeRef, index: usize) -> bool {
    match compound_child_opt(node, index) {
        None => true,
        Some(list) => list_items(&list).is_empty(),
    }
}

/// C# `Tree.HasForeignLabels`。
fn has_foreign_labels(items: &[NodeRef]) -> bool {
    let mut names: HashSet<Arc<str>> = HashSet::new();
    for node in items {
        if let Some(StructuredStatement::Label { name, .. }) = leaf_statement(node) {
            names.insert(name);
        }
    }
    if names.is_empty() {
        return false;
    }
    let owner = node_owner(&items[0]);
    let mut root = owner.clone();
    while let Some(parent) = list_parent(&root) {
        match node_owner_list(&parent) {
            Some(next) => root = next,
            None => break,
        }
    }
    for node in descendants(&root) {
        if let Some(StructuredStatement::Goto { target_label, .. }) = leaf_statement(&node)
            && names.contains(&target_label)
            && !is_inside(&node, &owner, items)
        {
            return true;
        }
    }
    false
}

/// C# `Tree.IsInside`。
fn is_inside(node: &NodeRef, list: &ListRef, items: &[NodeRef]) -> bool {
    let mut current = node.clone();
    loop {
        let owner = match node_owner_list(&current) {
            Some(owner) => owner,
            None => return false,
        };
        if list_ptr_eq(&owner, list) {
            break;
        }
        match list_parent(&owner) {
            Some(parent) => current = parent,
            None => return false,
        }
    }
    items.iter().any(|item| node_ptr_eq(item, &current))
}

/// C# `Tree.IsAttached`。
fn is_attached(node: &NodeRef, root: &ListRef) -> bool {
    let mut current = node.clone();
    loop {
        let owner = match node_owner_list(&current) {
            Some(owner) => owner,
            None => return false,
        };
        if !list_items(&owner)
            .iter()
            .any(|item| node_ptr_eq(item, &current))
        {
            return false;
        }
        if list_ptr_eq(&owner, root) {
            return true;
        }
        match list_parent(&owner) {
            Some(parent) => current = parent,
            None => return false,
        }
    }
}

/// C# `Cleanup` 本体（`Tree.Cleanup`）。
fn cleanup_tree(root: &ListRef, flags: &HashSet<i32>) {
    let mut targeted: HashSet<Arc<str>> = HashSet::new();
    for node in descendants(root) {
        if let Some(StructuredStatement::Goto { target_label, .. }) = leaf_statement(&node) {
            targeted.insert(target_label);
        }
    }
    for node in descendants(root) {
        if let Some(StructuredStatement::Label { name, .. }) = leaf_statement(&node)
            && !targeted.contains(&name)
        {
            let owner = node_owner(&node);
            if let Some(index) = list_index_of(&owner, &node) {
                list_remove_at(&owner, index);
            }
        }
    }

    merge_guards(root, flags);

    let mut read: HashSet<i32> = HashSet::new();
    for node in descendants(root) {
        for id in read_locals(&node) {
            read.insert(id);
        }
    }
    for node in descendants(root) {
        if let Some(assigned) = flag_assignment(&node, flags)
            && !read.contains(&assigned)
        {
            let owner = node_owner(&node);
            if let Some(index) = list_index_of(&owner, &node) {
                list_remove_at(&owner, index);
            }
        }
    }

    drop_empty_guards(root, flags);
    flatten_guards(root, flags);
    drop_echoed_jumps(root, flags);
    drop_repeated_flag_tests(root, flags);
}

/// C# `MergeGuards`：`if (c) { …; f = true; } if (!f) { R }` 并成 else。
fn merge_guards(list: &ListRef, flags: &HashSet<i32>) {
    for node in list_items(list) {
        if is_compound(&node) {
            for child in compound_children(&node).into_iter().flatten() {
                merge_guards(&child, flags);
            }
        }
    }
    let mut index = 0usize;
    while index + 1 < list_len(list) {
        let items = list_items(list);
        let branch = items[index].clone();
        let guard = items[index + 1].clone();
        let Some(guard_condition) = template_if_condition(&guard) else {
            index += 1;
            continue;
        };
        if template_if_condition(&branch).is_none() || !child_list_is_empty(&guard, 1) {
            index += 1;
            continue;
        }
        let Some(flag) = guarded_flag(&guard_condition, flags) else {
            index += 1;
            continue;
        };
        let then_list = compound_child(&branch, 0);
        let otherwise_opt = compound_child_opt(&branch, 1);
        let rest = compound_child(&guard, 0);
        if has_foreign_labels(&list_items(&rest)) {
            index += 1;
            continue;
        }
        let destination: ListRef;
        if ends_with_set(&then_list, flag)
            && (otherwise_opt.is_none()
                || !assigns(otherwise_opt.as_ref().expect("已判非空"), flag))
        {
            destination = match otherwise_opt {
                Some(existing) => existing,
                None => {
                    let created = new_list(Some(branch.clone()), Role::Else);
                    set_compound_child(&branch, 1, Some(created.clone()));
                    created
                }
            };
        } else if let Some(otherwise) = &otherwise_opt
            && ends_with_set(otherwise, flag)
            && !assigns(&then_list, flag)
        {
            destination = then_list.clone();
        } else {
            index += 1;
            continue;
        }
        let moved = list_items(&rest);
        list_remove_at(list, index + 1);
        for node in moved {
            list_add(&destination, &node);
        }
        // C# `index--` 后循环 `index++`：净效果留在原 index 再看一对。
    }
}

/// C# `DropEmptyGuards`。
fn drop_empty_guards(list: &ListRef, flags: &HashSet<i32>) {
    let len = list_len(list);
    for index in (0..len).rev() {
        let items = list_items(list);
        if index >= items.len() {
            continue;
        }
        let node = items[index].clone();
        if !is_compound(&node) {
            continue;
        }
        for child in compound_children(&node).into_iter().flatten() {
            drop_empty_guards(&child, flags);
        }
        let Some(condition) = template_if_condition(&node) else {
            continue;
        };
        if list_items(&compound_child(&node, 0)).is_empty()
            && child_list_is_empty(&node, 1)
            && flag_test(&condition, flags)
        {
            list_remove_at(list, index);
        }
    }
}

/// C# `FlattenGuards`：`if (!f) { …; if (!f) { R } … }` 内层守卫摊平。
fn flatten_guards(list: &ListRef, flags: &HashSet<i32>) {
    for node in list_items(list) {
        if !is_compound(&node) {
            continue;
        }
        for child in compound_children(&node).into_iter().flatten() {
            flatten_guards(&child, flags);
        }
        let Some(guard_condition) = template_if_condition(&node) else {
            continue;
        };
        if !child_list_is_empty(&node, 1) {
            continue;
        }
        let Some(flag) = guarded_flag(&guard_condition, flags) else {
            continue;
        };
        let body = compound_child(&node, 0);
        let mut index = 0usize;
        while index < list_len(&body) {
            let item = list_items(&body)[index].clone();
            if let Some(inner_condition) = template_if_condition(&item)
                && child_list_is_empty(&item, 1)
                && guarded_flag(&inner_condition, flags) == Some(flag)
                && !has_foreign_labels(&list_items(&compound_child(&item, 0)))
            {
                let moved = list_items(&compound_child(&item, 0));
                list_remove_at(&body, index);
                list_insert_range(&body, index, moved);
                // C# `index--` 后循环 `index++`：留在原 index 重看首个搬入项。
                continue;
            }
            let assigns_flag = if is_leaf(&item) {
                flag_assignment(&item, flags) == Some(flag)
            } else if is_compound(&item) {
                compound_children(&item)
                    .into_iter()
                    .flatten()
                    .any(|child| assigns(&child, flag))
            } else {
                false
            };
            if assigns_flag {
                break;
            }
            index += 1;
        }
    }
}

/// 语句种类标签（C# `following.GetType() == jump.GetType()` 的等价面）。
fn statement_kind_tag(statement: &StructuredStatement) -> &'static str {
    template_variant_name(statement)
}

/// C# `DropEchoedJumps`：`if (f) { break; } break;` 分叉无用。
fn drop_echoed_jumps(list: &ListRef, flags: &HashSet<i32>) {
    for node in list_items(list) {
        if is_compound(&node) {
            for child in compound_children(&node).into_iter().flatten() {
                drop_echoed_jumps(&child, flags);
            }
        }
    }
    let len = list_len(list);
    if len < 2 {
        return;
    }
    for index in (0..len - 1).rev() {
        let items = list_items(list);
        let branch = items[index].clone();
        let Some(condition) = template_if_condition(&branch) else {
            continue;
        };
        if !flag_test(&condition, flags) || !child_list_is_empty(&branch, 1) {
            continue;
        }
        let then_items = list_items(&compound_child(&branch, 0));
        if then_items.len() != 1 {
            continue;
        }
        let Some(jump) = leaf_statement(&then_items[0]) else {
            continue;
        };
        if !matches!(
            jump,
            StructuredStatement::Break { .. } | StructuredStatement::Continue { .. }
        ) {
            continue;
        }
        let Some(following) = leaf_statement(&items[index + 1]) else {
            continue;
        };
        if statement_kind_tag(&following) == statement_kind_tag(&jump) {
            list_remove_at(list, index);
        }
    }
}

/// C# `DropRepeatedFlagTests`：紧挨两条 `if (f) { …; break; }`，后一条多余。
fn drop_repeated_flag_tests(list: &ListRef, flags: &HashSet<i32>) {
    for node in list_items(list) {
        if is_compound(&node) {
            for child in compound_children(&node).into_iter().flatten() {
                drop_repeated_flag_tests(&child, flags);
            }
        }
    }
    let len = list_len(list);
    for index in (1..len).rev() {
        let items = list_items(list);
        let second = items[index].clone();
        let first = items[index - 1].clone();
        let (Some(second_condition), Some(first_condition)) = (
            template_if_condition(&second),
            template_if_condition(&first),
        ) else {
            continue;
        };
        if !child_list_is_empty(&second, 1) || !child_list_is_empty(&first, 1) {
            continue;
        }
        let (
            SemanticExpressionKind::Local { id: tested, .. },
            SemanticExpressionKind::Local { id: previous, .. },
        ) = (&second_condition.kind, &first_condition.kind)
        else {
            continue;
        };
        if !flags.contains(tested) || previous != tested {
            continue;
        }
        let first_then = list_items(&compound_child(&first, 0));
        let Some(last) = first_then.last() else {
            continue;
        };
        let Some(exit) = leaf_statement(last) else {
            continue;
        };
        let is_exit = matches!(
            exit,
            StructuredStatement::Break { .. }
                | StructuredStatement::Continue { .. }
                | StructuredStatement::Goto { .. }
        ) || matches!(
            &exit,
            StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Return { .. }
                        | SemanticStatementKind::Throw { .. },
                    ..
                },
                ..
            }
        );
        if is_exit {
            list_remove_at(list, index);
        }
    }
}

/// C# `Eliminator`：消掉指向一个标签的全部 goto。失败时树可能已改了一半，调用方丢弃这棵树。
struct Eliminator {
    root: ListRef,
    label: Arc<str>,
    flag_id: i32,
    returns_void: bool,
    copy_exit_tail: bool,
    flag: Option<Arc<SemanticExpression>>,
    /// 跳过的区间里有外来标签、改成按标签分段各自加守卫（标签留在外层）。
    segmented: bool,
    evidence: EvidenceSet,
}

impl Eliminator {
    fn new(
        root: ListRef,
        label: Arc<str>,
        flag_id: i32,
        returns_void: bool,
        copy_exit_tail: bool,
    ) -> Self {
        Self {
            root,
            label,
            flag_id,
            returns_void,
            copy_exit_tail,
            flag: None,
            segmented: false,
            evidence: EvidenceSet::empty(),
        }
    }

    fn used_flag(&self) -> bool {
        self.flag.is_some()
    }

    fn flag_expr(&mut self) -> Arc<SemanticExpression> {
        if self.flag.is_none() {
            self.flag = Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: self.flag_id,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: bool_type(),
                evidence: EvidenceSet::empty(),
            }));
        }
        self.flag.clone().expect("上面刚赋值")
    }

    fn assign_leaf(&mut self, value: bool) -> NodeRef {
        let flag = self.flag_expr();
        new_node(NodeKind::Leaf(StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: flag,
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::Bool(value),
                            written_to_register: false,
                        },
                        ty: bool_type(),
                        evidence: self.evidence.clone(),
                    }),
                },
                evidence: self.evidence.clone(),
            },
            evidence: self.evidence.clone(),
        }))
    }

    fn break_leaf(&self) -> NodeRef {
        new_node(NodeKind::Leaf(StructuredStatement::Break {
            evidence: self.evidence.clone(),
        }))
    }

    /// C# `NewIf`。
    fn new_if(&mut self, condition: Arc<SemanticExpression>, then_nodes: Vec<NodeRef>) -> NodeRef {
        let evidence = self.evidence.clone();
        self.new_if_evidence(condition, then_nodes, evidence)
    }

    fn new_if_evidence(
        &mut self,
        condition: Arc<SemanticExpression>,
        then_nodes: Vec<NodeRef>,
        evidence: EvidenceSet,
    ) -> NodeRef {
        let node = blank_compound(StructuredStatement::If {
            condition,
            then: Box::new(StructuredStatementFactory::block(
                Vec::<StructuredStatement>::new(),
            )),
            otherwise: None,
            evidence,
        });
        let list = new_list(Some(node.clone()), Role::Then);
        for item in then_nodes {
            list_add(&list, &item);
        }
        set_compound_children(&node, vec![Some(list), None]);
        node
    }

    /// C# `NewLoop`。
    fn new_loop(&mut self, template: StructuredStatement, body_nodes: Vec<NodeRef>) -> NodeRef {
        let node = blank_compound(template);
        let list = new_list(Some(node.clone()), Role::LoopBody);
        for item in body_nodes {
            list_add(&list, &item);
        }
        set_compound_children(&node, vec![Some(list)]);
        node
    }

    /// C# `Mentions(Node, id)`。
    fn mentions(node: &NodeRef, id: i32) -> bool {
        if is_leaf(node) {
            return leaf_statement(node)
                .is_some_and(|statement| {
                    StructuredExpressionWalk::all(&statement).iter().any(|expression| {
                        matches!(&expression.kind, SemanticExpressionKind::Local { id: found, .. } if *found == id)
                    })
                });
        }
        if let Some(template) = compound_template(node) {
            if template_mentions(&template, id) {
                return true;
            }
            return compound_children(node).into_iter().flatten().any(|child| {
                list_items(&child)
                    .iter()
                    .any(|item| Self::mentions(item, id))
            });
        }
        false
    }

    /// C# `Run`。
    fn run(&mut self, failure: &mut String) -> bool {
        *failure = String::new();
        let mut label_leaf: Option<NodeRef> = None;
        let mut jumps: Vec<NodeRef> = Vec::new();
        for node in descendants(&self.root) {
            match leaf_statement(&node) {
                Some(StructuredStatement::Label { name, .. }) if name == self.label => {
                    label_leaf = Some(node);
                }
                Some(StructuredStatement::Goto { target_label, .. })
                    if target_label == self.label =>
                {
                    jumps.push(node);
                }
                _ => {}
            }
        }
        let (Some(label_leaf), false) = (label_leaf, jumps.is_empty()) else {
            *failure = "没有标签或没有跳转".to_string();
            return false;
        };
        self.evidence = leaf_statement(&label_leaf)
            .expect("label_leaf 是 Leaf")
            .evidence()
            .clone();
        let target = node_owner(&label_leaf);
        for jump in &jumps {
            if !reaches(jump, &target, failure) {
                return false;
            }
        }

        if self.copy_exit_tail {
            *failure = "续流不是短的收尾".to_string();
            return self.inline_exit_tail(&label_leaf, &jumps);
        }

        for jump in &jumps {
            if !is_attached(jump, &self.root) || direct_jump(jump, &target).is_some() {
                continue;
            }
            if !self.move_out(jump, &target, failure) {
                return false;
            }
        }

        if !self.eliminate_siblings(&target, &label_leaf, failure) {
            return false;
        }

        let mut init_at: Option<usize> = None;
        if self.used_flag() {
            let label_index = list_index_of(&target, &label_leaf).expect("标签还在表里");
            for index in 0..label_index {
                let item = list_items(&target)[index].clone();
                if self.segmented || Self::mentions(&item, self.flag_id) {
                    // 分段守卫时标签留在外层，别处可以从任何位置跳进来：初值放在表头。
                    init_at = Some(index);
                    let assign = self.assign_leaf(false);
                    list_insert(&target, index, &assign);
                    break;
                }
            }
        }

        for node in descendants(&self.root) {
            if let Some(StructuredStatement::Goto { target_label, .. }) = leaf_statement(&node)
                && target_label == self.label
            {
                *failure = "还有没消掉的跳转".to_string();
                return false;
            }
        }

        let at = list_index_of(&target, &label_leaf).expect("标签还在表里");
        list_remove_at(&target, at);
        if let Some(init_at) = init_at {
            let items = list_items(&target);
            let has_label_between = items
                .iter()
                .skip(init_at + 1)
                .take(at.saturating_sub(init_at + 1))
                .any(|node| {
                    if matches!(
                        leaf_statement(node),
                        Some(StructuredStatement::Label { .. })
                    ) {
                        return true;
                    }
                    is_compound(node)
                        && compound_children(node).into_iter().flatten().any(|child| {
                            descendants(&child).iter().any(|inner| {
                                matches!(
                                    leaf_statement(inner),
                                    Some(StructuredStatement::Label { .. })
                                )
                            })
                        })
                });
            if has_label_between {
                // L 之前、初值之后还夹着别的标签：从那里回跳进来时标志得已经清掉。
                let assign = self.assign_leaf(false);
                list_insert(&target, at, &assign);
            }
        }

        true
    }

    /// C# `InlineExitTail`：只抄一句 return 的续流到每处 goto（见常量注释）。
    #[allow(unused_assignments)] // C# `closed = true; break;` 赋值原样保留
    fn inline_exit_tail(&mut self, label_leaf: &NodeRef, jumps: &[NodeRef]) -> bool {
        let mut tail: Vec<StructuredStatement> = Vec::new();
        let mut closed = false;
        let mut list = node_owner(label_leaf);
        let mut index = list_index_of(&list, label_leaf).expect("标签在表里") + 1;
        while !closed {
            while index < list_len(&list) {
                let item = list_items(&list)[index].clone();
                let statement = to_statement(&item);
                if !copyable(&statement) {
                    return false;
                }
                let is_return_throw = matches!(
                    &statement,
                    StructuredStatement::Semantic {
                        statement: SemanticStatement {
                            kind: SemanticStatementKind::Return { .. }
                                | SemanticStatementKind::Throw { .. },
                            ..
                        },
                        ..
                    }
                );
                tail.push(statement);
                if is_return_throw {
                    closed = true;
                    break;
                }
                index += 1;
            }
            if closed {
                break;
            }
            if list_role(&list) == Role::Root {
                if !self.returns_void {
                    // 有返回值的方法从末尾直落本身就不成立，不往这里抄。
                    return false;
                }
                tail.push(StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Return { value: None },
                        evidence: self.evidence.clone(),
                    },
                    evidence: self.evidence.clone(),
                });
                closed = true;
                break;
            }
            if !matches!(list_role(&list), Role::Then | Role::Else | Role::BlockBody) {
                return false;
            }
            let Some(parent) = list_parent(&list) else {
                return false;
            };
            let next_index =
                list_index_of(&node_owner(&parent), &parent).expect("父节点在外层表里") + 1;
            list = node_owner(&parent);
            index = next_index;
        }

        let size: usize = tail.iter().map(count_statement).sum();
        if size > MAXIMUM_EXIT_TAIL_STATEMENTS || size * jumps.len() > MAXIMUM_EXIT_TAIL_COPIES {
            return false;
        }

        let label_depth = protected_scope_depth(label_leaf);
        if jumps
            .iter()
            .any(|jump| protected_scope_depth(jump) > label_depth)
            && !tail
                .iter()
                .all(|statement| is_protected_boundary_safe_exit(statement))
        {
            return false;
        }

        for jump in jumps {
            let owner = node_owner(jump);
            let at = list_index_of(&owner, jump).expect("goto 在表里");
            list_remove_at(&owner, at);
            let nodes: Vec<NodeRef> = tail
                .iter()
                .map(|statement| build_node(statement.clone()))
                .collect();
            list_insert_range(&owner, at, nodes);
        }

        true
    }

    /// C# `Segments`：顶层标签留在原处，标签之间的各段分别包进 `if (!f)`。
    fn segments(&mut self, region: Vec<NodeRef>, drop_leading_dead: bool) -> Vec<NodeRef> {
        self.segmented = true;
        let mut result: Vec<NodeRef> = Vec::new();
        let mut segment: Vec<NodeRef> = Vec::new();
        let mut leading = drop_leading_dead;
        for node in region {
            if matches!(
                leaf_statement(&node),
                Some(StructuredStatement::Label { .. })
            ) {
                leading = false;
                if !segment.is_empty() {
                    let flag = self.flag_expr();
                    let condition = StructuredStatementFactory::negate(&flag);
                    let taken = std::mem::take(&mut segment);
                    result.push(self.new_if(condition, taken));
                }
                result.push(node);
                continue;
            }
            if !leading {
                segment.push(node);
            }
        }
        if !segment.is_empty() {
            let flag = self.flag_expr();
            let condition = StructuredStatementFactory::negate(&flag);
            result.push(self.new_if(condition, segment));
        }
        result
    }

    /// C# `MoveOut`：把（可能带条件的）goto 一层层往外移到与 L 同表。
    fn move_out(&mut self, jump_leaf: &NodeRef, target: &ListRef, failure: &mut String) -> bool {
        *failure = String::new();
        let mut jump = jump_leaf.clone();
        let mut condition: Option<Arc<SemanticExpression>> = None;
        if let Some(conditional) = conditional_jump(jump_leaf) {
            jump = conditional.clone();
            condition = template_if_condition(&conditional);
        }

        // 到 L 的路上先经过循环 / switch 时原处 `f = true; break;` 跳出它。
        if let Some(breakable) = nearest_breakable(&jump, target) {
            let flag = self.flag_expr();
            if condition.is_none() {
                let inner = node_owner(&jump);
                let position = list_index_of(&inner, &jump).expect("jump 在表里");
                let rest = list_get_range(&inner, position + 1, list_len(&inner) - position - 1);
                if has_foreign_labels(&rest) {
                    *failure = "无条件跳转之后夹着别处要跳进来的标签".to_string();
                    return false;
                }
                list_remove_range(&inner, position + 1, rest.len());
                let assign = self.assign_leaf(true);
                list_set(&inner, position, &assign);
                let break_node = self.break_leaf();
                list_insert(&inner, position + 1, &break_node);
            } else {
                let then_list = compound_child(&jump, 0);
                list_clear(&then_list);
                let tests_flag = matches!(&condition.as_ref().expect("已判 Some").kind, SemanticExpressionKind::Local { id, .. } if *id == self.flag_id);
                if !tests_flag {
                    let assign = self.assign_leaf(true);
                    list_add(&then_list, &assign);
                }
                let break_node = self.break_leaf();
                list_add(&then_list, &break_node);
            }
            let after = node_owner(&breakable);
            let next = self.new_if(flag.clone(), vec![jump_leaf.clone()]);
            let at = list_index_of(&after, &breakable).expect("breakable 在表里") + 1;
            list_insert(&after, at, &next);
            jump = next;
            condition = Some(flag);
        }

        while !list_ptr_eq(&node_owner(&jump), target) {
            let inner = node_owner(&jump);
            let statement = list_parent(&inner).expect("jump 所在表必有父复合语句");
            let outer = node_owner(&statement);
            let at = list_index_of(&outer, &statement).expect("statement 在外层表里");
            let position = list_index_of(&inner, &jump).expect("jump 在表里");
            let flag = self.flag_expr();
            let by_break = matches!(
                list_role(&inner),
                Role::LoopBody | Role::Case | Role::Default
            );
            if condition.is_none() {
                if by_break {
                    let assign = self.assign_leaf(true);
                    list_set(&inner, position, &assign);
                    let break_node = self.break_leaf();
                    list_insert(&inner, position + 1, &break_node);
                } else {
                    let rest =
                        list_get_range(&inner, position + 1, list_len(&inner) - position - 1);
                    let rest_has_foreign = has_foreign_labels(&rest);
                    list_remove_range(&inner, position + 1, rest.len());
                    let assign = self.assign_leaf(true);
                    list_set(&inner, position, &assign);
                    if rest_has_foreign {
                        let replacement = self.segments(rest, true);
                        list_insert_range(&inner, position + 1, replacement);
                    }
                }
            } else {
                let condition_expr = condition.clone().expect("已判 Some");
                let tests_flag = matches!(&condition_expr.kind, SemanticExpressionKind::Local { id, .. } if *id == self.flag_id);
                let branch = jump.clone();
                if by_break {
                    let then_list = compound_child(&branch, 0);
                    list_clear(&then_list);
                    if !tests_flag {
                        let assign = self.assign_leaf(true);
                        list_add(&then_list, &assign);
                    }
                    let break_node = self.break_leaf();
                    list_add(&then_list, &break_node);
                } else {
                    let rest =
                        list_get_range(&inner, position + 1, list_len(&inner) - position - 1);
                    let rest_has_foreign = has_foreign_labels(&rest);
                    list_remove_range(&inner, position + 1, rest.len());
                    if rest_has_foreign {
                        if tests_flag {
                            list_remove_at(&inner, position);
                            let replacement = self.segments(rest, false);
                            list_insert_range(&inner, position, replacement);
                        } else {
                            let setter = compound_child(&branch, 0);
                            list_clear(&setter);
                            let assign = self.assign_leaf(true);
                            list_add(&setter, &assign);
                            let replacement = self.segments(rest, false);
                            list_insert_range(&inner, position + 1, replacement);
                        }
                    } else if tests_flag {
                        list_remove_at(&inner, position);
                        if !rest.is_empty() {
                            let negated = StructuredStatementFactory::negate(&flag);
                            let guard = self.new_if(negated, rest);
                            list_insert(&inner, position, &guard);
                        }
                    } else {
                        let then_list = compound_child(&branch, 0);
                        list_clear(&then_list);
                        let assign = self.assign_leaf(true);
                        list_add(&then_list, &assign);
                        if !rest.is_empty() {
                            let otherwise = new_list(Some(branch.clone()), Role::Else);
                            for node in rest {
                                list_add(&otherwise, &node);
                            }
                            set_compound_child(&branch, 1, Some(otherwise));
                        }
                    }
                }
            }

            let next = self.new_if(flag.clone(), vec![jump_leaf.clone()]);
            list_insert(&outer, at + 1, &next);
            jump = next;
            condition = Some(flag);
        }

        true
    }

    /// C# `EliminateSiblings`。
    fn eliminate_siblings(
        &mut self,
        target: &ListRef,
        label_leaf: &NodeRef,
        failure: &mut String,
    ) -> bool {
        loop {
            let label_index = list_index_of(target, label_leaf).expect("标签在表里");
            let mut forward: Option<usize> = None;
            let mut backward: Option<usize> = None;
            for (index, item) in list_items(target).iter().enumerate() {
                if !is_jump_to(item, &self.label) {
                    continue;
                }
                if index < label_index {
                    forward = Some(index);
                } else if backward.is_none() {
                    backward = Some(index);
                }
            }
            if let Some(forward_index) = forward {
                if !self.eliminate_forward(target, forward_index, label_index, failure) {
                    return false;
                }
                continue;
            }
            if let Some(backward_index) = backward {
                if !self.eliminate_backward(target, backward_index, label_index, failure) {
                    return false;
                }
                continue;
            }
            return true;
        }
    }

    /// C# `EliminateForward`：`if (c) goto L; R; L:` → `if (!c) { R }`。
    fn eliminate_forward(
        &mut self,
        target: &ListRef,
        jump_index: usize,
        label_index: usize,
        failure: &mut String,
    ) -> bool {
        *failure = String::new();
        let jump = list_items(target)[jump_index].clone();
        let region = list_get_range(target, jump_index + 1, label_index - jump_index - 1);
        if has_foreign_labels(&region) {
            // 区间里有别处要跳进来的标签：跳转处置标志，标签之间的各段分别守卫。
            list_remove_range(target, jump_index, label_index - jump_index);
            let mut replacement: Vec<NodeRef> = Vec::new();
            if is_compound(&jump) {
                let condition = template_if_condition(&jump).expect("IsJumpTo 的复合恒为 If");
                let tests_flag = matches!(&condition.kind, SemanticExpressionKind::Local { id, .. } if *id == self.flag_id);
                if !tests_flag {
                    let assign = self.assign_leaf(true);
                    let setter = self.new_if(condition, vec![assign]);
                    replacement.push(setter);
                }
                replacement.extend(self.segments(region, false));
            } else {
                let assign = self.assign_leaf(true);
                replacement.push(assign);
                replacement.extend(self.segments(region, true));
            }
            list_insert_range(target, jump_index, replacement);
            return true;
        }

        list_remove_range(target, jump_index, label_index - jump_index);
        if is_compound(&jump) && !region.is_empty() {
            let condition = template_if_condition(&jump).expect("IsJumpTo 的复合恒为 If");
            let evidence = compound_template(&jump)
                .expect("复合恒有模板")
                .evidence()
                .clone();
            let negated = StructuredStatementFactory::negate(&condition);
            let guard = self.new_if_evidence(negated, region, evidence);
            list_insert(target, jump_index, &guard);
        }
        true
    }

    /// C# `EliminateBackward`：`L: R; if (c) goto L;` → `do { R } while (c);`。
    fn eliminate_backward(
        &mut self,
        target: &ListRef,
        jump_index: usize,
        label_index: usize,
        failure: &mut String,
    ) -> bool {
        *failure = String::new();
        let jump = list_items(target)[jump_index].clone();
        let region = list_get_range(target, label_index + 1, jump_index - label_index - 1);
        if has_foreign_labels(&region) {
            *failure = "回跳的区间里有别处要跳进来的标签".to_string();
            return false;
        }
        if region.iter().any(|node| free_jump(node, false, false)) {
            *failure = "回跳区间里的 break / continue 会改绑到新循环".to_string();
            return false;
        }

        list_remove_range(target, label_index + 1, jump_index - label_index);
        let loop_node: NodeRef;
        if is_compound(&jump) {
            let condition = template_if_condition(&jump).expect("IsJumpTo 的复合恒为 If");
            let evidence = compound_template(&jump)
                .expect("复合恒有模板")
                .evidence()
                .clone();
            let mut body = region.clone();
            let tests_flag = matches!(&condition.kind, SemanticExpressionKind::Local { id, .. } if *id == self.flag_id);
            if tests_flag && always_sets(&body, self.flag_id) {
                // 体的每条正常走完的路都以 f = true 收尾：条件恒真，就是 while (true)。
                loop_node = self.new_loop(
                    StructuredStatement::While {
                        condition: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::Bool(true),
                                written_to_register: false,
                            },
                            ty: bool_type(),
                            evidence: evidence.clone(),
                        }),
                        body: Box::new(StructuredStatementFactory::block(
                            Vec::<StructuredStatement>::new(),
                        )),
                        evidence: evidence.clone(),
                    },
                    body,
                );
            } else {
                if tests_flag {
                    let assign = self.assign_leaf(false);
                    body.insert(0, assign);
                }
                loop_node = self.new_loop(
                    StructuredStatement::DoWhile {
                        body: Box::new(StructuredStatementFactory::block(
                            Vec::<StructuredStatement>::new(),
                        )),
                        condition,
                        evidence: evidence.clone(),
                    },
                    body,
                );
            }
        } else {
            let evidence = leaf_statement(&jump)
                .map(|statement| statement.evidence().clone())
                .unwrap_or_else(EvidenceSet::empty);
            loop_node = self.new_loop(
                StructuredStatement::While {
                    condition: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::Bool(true),
                            written_to_register: false,
                        },
                        ty: bool_type(),
                        evidence,
                    }),
                    body: Box::new(StructuredStatementFactory::block(
                        Vec::<StructuredStatement>::new(),
                    )),
                    evidence: self.evidence.clone(),
                },
                region,
            );
        }

        if matches!(
            compound_template(&loop_node),
            Some(StructuredStatement::While { .. })
        ) {
            // 体里没有绑到它的 break：while (true) 之后、下一个标签之前的语句到不了；
            // 但若语句内部嵌套了标签，绝不能删除（否则指向该嵌套标签的 goto 会报 CS0159）。
            let after = label_index + 1;
            while after < list_len(target) {
                let item = list_items(target)[after].clone();
                if matches!(
                    leaf_statement(&item),
                    Some(StructuredStatement::Label { .. })
                ) || contains_any_label(&item)
                {
                    break;
                }
                list_remove_at(target, after);
            }
        }

        list_insert(target, label_index + 1, &loop_node);
        true
    }
}

/// C# `TemplateMentions`。
fn template_mentions(template: &StructuredStatement, id: i32) -> bool {
    let condition: Option<&Arc<SemanticExpression>> = match template {
        StructuredStatement::If { condition, .. } => Some(condition),
        StructuredStatement::DoWhile { condition, .. } => Some(condition),
        _ => None,
    };
    condition.is_some_and(|condition| walk_local_ids(condition).iter().any(|found| *found == id))
}

/// C# `Reaches`：从 goto 往外走得到 L 所在的语句表，且路上不穿过 finally。
fn reaches(jump: &NodeRef, target: &ListRef, failure: &mut String) -> bool {
    let mut current = node_owner(jump);
    loop {
        if list_ptr_eq(&current, target) {
            return true;
        }
        let role = list_role(&current);
        let parent = list_parent(&current);
        let parent_is_foreach = parent.as_ref().is_some_and(|parent| {
            matches!(
                compound_template(parent),
                Some(StructuredStatement::ForEach { .. })
            )
        });
        if matches!(
            role,
            Role::FinallyBody | Role::FinallyHandler | Role::UsingBody
        ) || parent_is_foreach
        {
            *failure = "跨 finally/using/foreach".to_string();
            return false;
        }
        let Some(parent_node) = parent else {
            *failure = "标签不在 goto 的外层（跳进块里）".to_string();
            return false;
        };
        match node_owner_list(&parent_node) {
            Some(owner) => current = owner,
            None => {
                *failure = "标签不在 goto 的外层（跳进块里）".to_string();
                return false;
            }
        }
    }
}

/// C# `ConditionalJump`：`if (c) { goto L; }`（没有 else）里的那条 if。
fn conditional_jump(jump: &NodeRef) -> Option<NodeRef> {
    let owner = node_owner_list(jump)?;
    if list_role(&owner) != Role::Then || list_len(&owner) != 1 {
        return None;
    }
    let parent = list_parent(&owner)?;
    if !matches!(
        compound_template(&parent),
        Some(StructuredStatement::If { .. })
    ) {
        return None;
    }
    if !child_list_is_empty(&parent, 1) {
        return None;
    }
    Some(parent)
}

/// C# `DirectJump`。
fn direct_jump(jump: &NodeRef, target: &ListRef) -> Option<NodeRef> {
    let owner = node_owner(jump);
    if list_ptr_eq(&owner, target) {
        return Some(jump.clone());
    }
    let conditional = conditional_jump(jump)?;
    if list_ptr_eq(&node_owner(&conditional), target) {
        Some(conditional)
    } else {
        None
    }
}

/// C# `IsJumpTo`。
fn is_jump_to(node: &NodeRef, label: &Arc<str>) -> bool {
    if let Some(StructuredStatement::Goto { target_label, .. }) = leaf_statement(node) {
        return target_label.as_ref() == label.as_ref();
    }
    if !matches!(
        compound_template(node),
        Some(StructuredStatement::If { .. })
    ) {
        return false;
    }
    let then_items = list_items(&compound_child(node, 0));
    then_items.len() == 1
        && matches!(
            leaf_statement(&then_items[0]),
            Some(StructuredStatement::Goto { target_label, .. }) if target_label.as_ref() == label.as_ref()
        )
        && child_list_is_empty(node, 1)
}

/// C# `NearestBreakable`。
fn nearest_breakable(jump: &NodeRef, target: &ListRef) -> Option<NodeRef> {
    let mut list = node_owner(jump);
    if matches!(
        list_role(&list),
        Role::LoopBody | Role::Case | Role::Default
    ) {
        return None;
    }
    while !list_ptr_eq(&list, target) {
        let parent = list_parent(&list)?;
        match list_role(&list) {
            Role::LoopBody | Role::Case | Role::Default => return Some(parent),
            Role::Then
            | Role::Else
            | Role::BlockBody
            | Role::TryBody
            | Role::CatchHandler
            | Role::UsingBody => {
                list = node_owner_list(&parent)?;
            }
            _ => return None,
        }
    }
    None
}

/// C# `ContainsAnyLabel`。
fn contains_any_label(node: &NodeRef) -> bool {
    if matches!(
        leaf_statement(node),
        Some(StructuredStatement::Label { .. })
    ) {
        return true;
    }
    is_compound(node)
        && compound_children(node)
            .into_iter()
            .flatten()
            .any(|child| list_items(&child).iter().any(contains_any_label))
}

/// C# `AlwaysSets`。
fn always_sets(items: &[NodeRef], flag: i32) -> bool {
    let Some(last) = items.last() else {
        return false;
    };
    if let Some(statement) = leaf_statement(last) {
        return match &statement {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } => {
                matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == flag)
                    && matches!(
                        &value.kind,
                        SemanticExpressionKind::Constant {
                            value: ConstValue::Bool(true),
                            ..
                        }
                    )
            }
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. },
                        ..
                    },
                ..
            } => true,
            _ => false,
        };
    }
    let template = compound_template(last).expect("非 Leaf 恒为 Compound");
    match &template {
        StructuredStatement::If { .. } => {
            always_sets(&list_items(&compound_child(last, 0)), flag)
                && compound_child_opt(last, 1)
                    .is_some_and(|otherwise| always_sets(&list_items(&otherwise), flag))
        }
        StructuredStatement::Block { .. } => {
            always_sets(&list_items(&compound_child(last, 0)), flag)
        }
        StructuredStatement::Try { .. } => {
            template.try_effective_finally().is_none()
                && compound_children(last).iter().all(|child| {
                    child
                        .as_ref()
                        .is_some_and(|list| always_sets(&list_items(list), flag))
                })
        }
        _ => false,
    }
}

/// C# `FreeJump`：这条语句里有没有绑到它外面的 break / continue。
fn free_jump(node: &NodeRef, mut break_bound: bool, continue_bound: bool) -> bool {
    if let Some(statement) = leaf_statement(node) {
        return match &statement {
            StructuredStatement::Break { .. } => !break_bound,
            StructuredStatement::Continue { .. } => !continue_bound,
            _ => false,
        };
    }
    let template = compound_template(node).expect("非 Leaf 恒为 Compound");
    match &template {
        StructuredStatement::While { .. }
        | StructuredStatement::DoWhile { .. }
        | StructuredStatement::For { .. }
        | StructuredStatement::ForEach { .. } => return false,
        StructuredStatement::Switch { .. } => break_bound = true,
        _ => {}
    }
    compound_children(node).into_iter().flatten().any(|child| {
        list_items(&child)
            .iter()
            .any(|item| free_jump(item, break_bound, continue_bound))
    })
}

/// C# `ProtectedScopeDepth`。
fn protected_scope_depth(node: &NodeRef) -> usize {
    let mut depth = 0usize;
    let mut current = node_owner_list(node);
    while let Some(list) = current {
        let parent = list_parent(&list);
        let parent_is_foreach = parent.as_ref().is_some_and(|parent| {
            matches!(
                compound_template(parent),
                Some(StructuredStatement::ForEach { .. })
            )
        });
        if matches!(
            list_role(&list),
            Role::TryBody | Role::FinallyBody | Role::UsingBody
        ) || parent_is_foreach
        {
            depth += 1;
        }
        current = parent.and_then(|parent| node_owner_list(&parent));
    }
    depth
}

/// C# `IsProtectedBoundarySafeExit`：裸 `return;` 或 `return 常量`。
fn is_protected_boundary_safe_exit(statement: &StructuredStatement) -> bool {
    matches!(
        statement,
        StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Return { value: None },
                ..
            },
            ..
        }
    ) || matches!(
        statement,
        StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(value)
                },
                ..
            },
            ..
        } if matches!(value.kind, SemanticExpressionKind::Constant { .. })
    )
}

/// 块内语句（C# 的 `Then.Statements` 等；非 Block 时空——C# 类型不变式下恒为 Block）。
fn body_statements(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.to_vec(),
        _ => Vec::new(),
    }
}

/// C# `Copyable`：能整段抄走的续流（普通语句与只含普通语句的 if）。
fn copyable(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Semantic { .. } => true,
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            body_statements(then).iter().all(copyable)
                && otherwise
                    .as_ref()
                    .is_none_or(|otherwise| body_statements(otherwise).iter().all(copyable))
        }
        StructuredStatement::Block { .. } => body_statements(statement).iter().all(copyable),
        _ => false,
    }
}

/// C# `Count`（`InlineExitTail` 的语句计数）。
fn count_statement(statement: &StructuredStatement) -> usize {
    match statement {
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            1 + body_statements(then)
                .iter()
                .map(count_statement)
                .sum::<usize>()
                + otherwise
                    .as_ref()
                    .map(|otherwise| {
                        body_statements(otherwise)
                            .iter()
                            .map(count_statement)
                            .sum::<usize>()
                    })
                    .unwrap_or(0)
        }
        StructuredStatement::Block { .. } => {
            body_statements(statement).iter().map(count_statement).sum()
        }
        _ => 1,
    }
}

/// C# `Any`：树里有没有满足谓词的语句（此处谓词恒为「是 Goto」）。
fn any_goto(statement: &StructuredStatement) -> bool {
    if matches!(statement, StructuredStatement::Goto { .. }) {
        return true;
    }
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().any(any_goto),
        _ => StructuredBlocks::children(statement).iter().any(any_goto),
    }
}

/// C# `NextLocalId`。
fn next_local_id(body: &StructuredStatement, method: &khymics_core::ir::SemanticMethod) -> i32 {
    let body_expressions = StructuredExpressionWalk::all(body);
    let from_body = body_expressions
        .iter()
        .filter_map(|expression| match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        });
    let from_method = SemanticLocalCollector::collect(method);
    StructuredLocalNumbering::next_outer_id(from_body.chain(from_method))
}

/// C# `StructuredGotoEliminationPass : IStructuredResugaringPass`。
pub struct StructuredGotoEliminationPass;

impl Default for StructuredGotoEliminationPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredGotoEliminationPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredGotoEliminationPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let original = (*body).clone();
        if !any_goto(&original) {
            return body;
        }

        let mut next_local = next_local_id(&original, &context.semantic);
        let mut flags: HashSet<i32> = HashSet::new();
        let mut current = original.clone();

        let mut round = 0usize;
        while round < 2 * MAXIMUM_ROUNDS {
            let flag_free = round < MAXIMUM_ROUNDS;
            let mut progressed = false;
            let labels = Tree::from_block(&current).targeted_labels();
            for label in labels {
                let returns_void =
                    StructuredStatementFactory::is_void(&context.semantic.return_type);
                let tree = Tree::from_block(&current);
                let mut eliminator = Eliminator::new(
                    tree.root.clone(),
                    label.clone(),
                    next_local,
                    returns_void,
                    false,
                );
                let mut failure = String::new();
                let mut eliminated = eliminator.run(&mut failure);
                if eliminated {
                    let cleanup_flags: HashSet<i32> = if eliminator.used_flag() {
                        let mut with_flag = flags.clone();
                        with_flag.insert(next_local);
                        with_flag
                    } else {
                        flags.clone()
                    };
                    tree.cleanup(&cleanup_flags);
                }

                if !eliminated || (eliminator.used_flag() && tree.mentions(next_local)) {
                    // 要靠标志才消得掉（或消不掉）时，L 之后若只是几句收尾，抄进每处 goto 更像源码。
                    let copy_tree = Tree::from_block(&current);
                    let mut copier = Eliminator::new(
                        copy_tree.root.clone(),
                        label.clone(),
                        next_local,
                        returns_void,
                        true,
                    );
                    let mut copy_failure = String::new();
                    if copier.run(&mut copy_failure) {
                        eliminator = copier;
                        eliminated = true;
                    }
                }

                if !eliminated {
                    if trace() {
                        eprintln!("[gotoelim] {label}: {failure}");
                    }
                    continue;
                }

                // 消掉后实际生效的树：copier 成功时用它的树（与 C# `tree = copyTree` 同）。
                let effective_tree = Tree {
                    root: eliminator.root.clone(),
                };
                let mut candidate_flags = flags.clone();
                if eliminator.used_flag() && effective_tree.mentions(next_local) {
                    if flag_free {
                        continue;
                    }
                    candidate_flags.insert(next_local);
                }

                effective_tree.cleanup(&candidate_flags);
                let candidate = effective_tree.to_block();
                let verdict = FlowEquivalence::check_rewrite_flags(
                    &original,
                    &candidate,
                    &candidate_flags,
                    true,
                    &context.cancellation_token,
                );
                if verdict.verdict != FlowVerdict::Equivalent {
                    if trace() {
                        eprintln!(
                            "[gotoelim] {label}: 核对未通过（{:?}：{}）",
                            verdict.verdict,
                            verdict.reason.as_deref().unwrap_or_default()
                        );
                    }
                    continue;
                }

                current = candidate;
                let next_local_kept = candidate_flags.contains(&next_local);
                flags = candidate_flags;
                if next_local_kept {
                    next_local += 1;
                }
                progressed = true;
            }

            if !any_goto(&current) {
                break;
            }

            if !progressed {
                if !flag_free {
                    break;
                }
                // 不用标志的已经收不动了：跳到用标志的阶段。
                round = MAXIMUM_ROUNDS - 1;
            }
            round += 1;
        }

        Box::new(current)
    }
}
