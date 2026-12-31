//! Port of `Khymics.Decompiler/Structuring/StructuredReloadedReadPass.cs`
//! (1055 lines): 被 clang 缓存进局部、每次可能改它之后再重读一遍的字段读，收回
//! 源码里的那次读。
//!
//! C# 内层 `Flow` 类落为本文件私有的 `Flow` 结构体（以 `&mut self` 承载前向
//! 数据流状态）；C# 的 `Func<ulong, ulong>` 测/闩委托落为 `LoopTest`/`LoopLatch`
//! 枚举，避免闭包与 `&mut self` 互相借用。C# 以引用等式为键的集合
//! （`_paired`/`_storing`/`_settled`）落为以语句指针地址为键的集合。
//! `IDeclaredFieldAccessibility` 查找面经 `with_lookups` 槽位注入（C# 从
//! `context.FieldLookup` 向下转型，Rust trait 对象无此面）。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    InlinedAccessorKind, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::semantic_dump::SemanticDump;
use crate::semantics::semantic_resolvers::IDeclaredFieldAccessibility;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_liveness::StructuredLiveness;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

fn owned(expression: &Arc<SemanticExpression>) -> SemanticExpression {
    (**expression).clone()
}

fn arc_of(expression: &SemanticExpression) -> Arc<SemanticExpression> {
    Arc::new(expression.clone())
}

fn walk_expr(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
}

fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

fn ptr_of(statement: &StructuredStatement) -> usize {
    statement as *const StructuredStatement as usize
}

/// C# `StructuredReloadedReadPass : IStructuredResugaringPass`。
pub struct StructuredReloadedReadPass {
    declared_access: Option<Arc<dyn IDeclaredFieldAccessibility + Send + Sync>>,
}

impl Default for StructuredReloadedReadPass {
    fn default() -> Self {
        Self {
            declared_access: None,
        }
    }
}

impl StructuredReloadedReadPass {
    pub fn new() -> Self {
        Self::default()
    }

    /// 装配槽位：声明字段可达性面（C# 从 `context.FieldLookup` 向下转型得到）。
    pub fn with_lookups(
        mut self,
        declared_access: Option<Arc<dyn IDeclaredFieldAccessibility + Send + Sync>>,
    ) -> Self {
        self.declared_access = declared_access;
        self
    }
}

impl IStructuredResugaringPass for StructuredReloadedReadPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut body = body;
        // 候选：某个局部的整句写都是同一个读式 P（至少两句）。整段方法体从头走一遍数据流。
        // 只写一次、P 只有一层（`this.f`、`v.x`、静态字段）的拷贝也收（见 C# 文件头）。
        // 整颗存进过字段的局部（`L = e; P = L`）归「存回字段」那一类。
        let captured = captured_locals(&body);
        let stored_pairs = stored_locals(&body);
        let stored: HashSet<i32> = stored_pairs.iter().map(|pair| pair.0).collect();
        let mut candidates: Vec<(Vec<i32>, SemanticExpression)> = Vec::new();

        let mut groups: IndexMap<i32, Vec<SemanticExpression>> = IndexMap::new();
        for (local, read) in assignments(&body) {
            groups.entry(local).or_default().push(read);
        }
        for (local, reads) in &groups {
            let single_layer = matches!(
                &reads[0].kind,
                SemanticExpressionKind::Field {
                    receiver,
                    ..
                } if receiver
                    .as_ref()
                    .is_none_or(|receiver| matches!(
                        receiver.kind,
                        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                    ))
            );
            if reads.len() < 2 && (stored.contains(local) || !single_layer) {
                continue;
            }
            let Some(read) = reads.iter().find(|value| is_read(value)).cloned() else {
                continue;
            };
            if walk_expr(&read).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == *local)
            }) {
                continue;
            }
            candidates.push((vec![*local], read));
        }

        candidates.extend(
            stored_pairs
                .into_iter()
                .map(|(local, read)| (vec![local], read)),
        );
        candidates.extend(copy_groups(&body));

        let access_face = self
            .declared_access
            .clone()
            .or_else(|| context.declared_access.clone());
        let access = access_face.as_deref();
        let owner = &context.semantic.method.declaring_type;
        for (locals, read) in candidates {
            // lambda 里读 L 是回调时读；值类型的 L 当可能改 this 的接收者或按地址交出去，换成 P 就改到了原处。
            if locals
                .iter()
                .any(|local| captured.contains(local) || handed_out(&body, *local))
                || !readable(&read, owner, access)
            {
                continue;
            }

            // P 整条落在一个值类型局部的存储里、这个局部没被 lambda 捕获也没按地址交出去时，
            // 调用改不到它，只有对它本身或它的字段的写才改。
            let private_storage = match StructuredLocalWrites::stack_root(&read) {
                Some(root) => match &root.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        !captured.contains(id) && !handed_out(&body, *id)
                    }
                    _ => false,
                },
                None => false,
            };

            let mut flow = Flow::new(locals.clone(), read.clone(), private_storage);
            flow.statements_flow(&block_items(&body), Some(0));
            if flow.failed || flow.reads == 0 {
                continue;
            }

            let local_set: HashSet<i32> = locals.iter().copied().collect();
            let read_arc = arc_of(&read);
            let mapped = StructuredExpressionMap::map(
                &remove_definitions(&body, &flow),
                &|node: Arc<SemanticExpression>| {
                    if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if local_set.contains(id))
                    {
                        read_arc.clone()
                    } else {
                        node
                    }
                },
                None::<&fn(&SemanticStatement) -> SemanticStatement>,
            );
            body = Box::new(mapped);
        }

        body
    }
}

/// C# `Readable`。
fn readable(
    read: &SemanticExpression,
    owner: &TypeKey,
    access: Option<&(dyn IDeclaredFieldAccessibility + Send + Sync)>,
) -> bool {
    let Some(access) = access else {
        return true;
    };
    walk_expr(read).iter().all(|node| {
        let SemanticExpressionKind::Field { key, .. } = &node.kind else {
            return true;
        };
        match access.field_access_mask(&key.declaring_type, &key.name) {
            None => true,
            Some(mask) => {
                TypeKey::same_definition(&key.declaring_type, owner)
                    || if key.declaring_type.assembly == owner.assembly {
                        matches!(mask, 3 | 5 | 6)
                    } else {
                        mask >= 4
                    }
            }
        }
    })
}

/// C# `Captured`。
fn captured_locals(body: &StructuredStatement) -> HashSet<i32> {
    let mut out: HashSet<i32> = HashSet::new();
    for node in StructuredExpressionWalk::all(body) {
        if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
            for inner in walk_expr(&node) {
                if let SemanticExpressionKind::Local { id, .. } = &inner.kind {
                    out.insert(*id);
                }
            }
        }
    }
    out
}

/// C# `HandedOut`。
fn handed_out(body: &StructuredStatement, local: i32) -> bool {
    let occurrence = StructuredExpressionWalk::all(body)
        .into_iter()
        .find(|node| {
            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                && matches!(node.ty, TypeConstraint::ManagedValue { .. })
        });
    let Some(occurrence) = occurrence else {
        return false;
    };

    let expr_hands_out = |expr: &Arc<SemanticExpression>| {
        StructuredLocalWrites::hands_out(
            &SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: expr.clone(),
                },
                evidence: expr.evidence.clone(),
            },
            &occurrence,
        )
    };

    structured_statements_of(body)
        .iter()
        .any(|statement| match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => StructuredLocalWrites::hands_out(semantic, &occurrence),
            StructuredStatement::If { condition, .. } => expr_hands_out(condition),
            StructuredStatement::While { condition, .. }
            | StructuredStatement::DoWhile { condition, .. } => expr_hands_out(condition),
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                extra_initializers,
                extra_iterators,
                ..
            } => {
                StructuredLocalWrites::hands_out(initializer, &occurrence)
                    || extra_initializers
                        .iter()
                        .any(|item| StructuredLocalWrites::hands_out(item, &occurrence))
                    || expr_hands_out(condition)
                    || StructuredLocalWrites::hands_out(iterator, &occurrence)
                    || extra_iterators
                        .iter()
                        .any(|item| StructuredLocalWrites::hands_out(item, &occurrence))
            }
            StructuredStatement::ForEach { collection, .. } => expr_hands_out(collection),
            StructuredStatement::Using { initializer, .. } => expr_hands_out(initializer),
            StructuredStatement::Switch { selector, .. } => expr_hands_out(selector),
            StructuredStatement::Try { catches, .. } => catches.iter().any(|clause| {
                clause
                    .filter
                    .as_ref()
                    .is_some_and(|filter| expr_hands_out(filter))
            }),
            _ => false,
        })
}

/// C# `CopyGroups`。
fn copy_groups(body: &StructuredStatement) -> Vec<(Vec<i32>, SemanticExpression)> {
    let mut writes: IndexMap<i32, Vec<SemanticExpression>> = IndexMap::new();
    for (local, read) in assignments(body) {
        writes.entry(local).or_default().push(read);
    }

    fn find(parent: &HashMap<i32, i32>, mut id: i32) -> i32 {
        while let Some(&up) = parent.get(&id) {
            if up == id {
                break;
            }
            id = up;
        }
        id
    }

    let mut parent: HashMap<i32, i32> = HashMap::new();
    let eligible: HashSet<i32> = writes
        .iter()
        .filter(|(key, values)| {
            values.iter().all(|value| {
                is_placeholder_value(value)
                    || is_read(value)
                    || matches!(&value.kind, SemanticExpressionKind::Local { id: source, .. } if *source != **key && writes.contains_key(source))
            }) && values
                .iter()
                .any(|value| matches!(value.kind, SemanticExpressionKind::Local { .. }))
        })
        .map(|(key, _)| *key)
        .collect();
    for id in &eligible {
        parent.insert(*id, *id);
    }

    // 拷贝的来源只写 P / 占位也算组员；来源还有别的写，整组不收。
    let mut spoiled: HashSet<i32> = HashSet::new();
    for id in &eligible {
        for value in &writes[id] {
            let SemanticExpressionKind::Local { id: source, .. } = &value.kind else {
                continue;
            };
            let source = *source;
            if !eligible.contains(&source)
                && !writes.get(&source).is_some_and(|items| {
                    items
                        .iter()
                        .all(|item| is_placeholder_value(item) || is_read(item))
                })
            {
                spoiled.insert(*id);
                continue;
            }

            parent.entry(source).or_insert(source);
            let (left, right) = (find(&parent, *id), find(&parent, source));
            if left != right {
                parent.insert(left, right);
            }
        }
    }

    let mut grouped: IndexMap<i32, Vec<i32>> = IndexMap::new();
    for id in parent.keys() {
        grouped.entry(find(&parent, *id)).or_default().push(*id);
    }

    let mut out: Vec<(Vec<i32>, SemanticExpression)> = Vec::new();
    for locals in grouped.values() {
        if locals.len() < 2 || locals.iter().any(|local| spoiled.contains(local)) {
            continue;
        }
        let paths: Vec<SemanticExpression> = locals
            .iter()
            .flat_map(|local| writes[local].iter().filter(|value| is_read(value)).cloned())
            .collect();
        if paths.len() >= 2
            && paths
                .iter()
                .all(|path| StructuralEquality::equal_expression(path, &paths[0]))
            && !walk_expr(&paths[0]).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if locals.contains(id))
            })
        {
            out.push((locals.clone(), paths[0].clone()));
        }
    }
    out
}

/// C# `StoredLocals`。
fn stored_locals(statement: &StructuredStatement) -> Vec<(i32, SemanticExpression)> {
    let mut out: Vec<(i32, SemanticExpression)> = Vec::new();
    for item in structured_statements_of(statement) {
        if let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = &item
            && let SemanticStatementKind::Assign { target, value } = &semantic.kind
            && let SemanticExpressionKind::Local { id, .. } = &value.kind
            && is_path(target)
        {
            out.push((*id, owned(target)));
        }
    }
    out
}

/// C# `StructuredStatementsOf`（收集器一次、各子句递归）。
fn structured_statements_of(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    let mut out: Vec<StructuredStatement> = Vec::new();
    collect_structured(statement, &mut out);
    out
}

fn collect_structured(statement: &StructuredStatement, out: &mut Vec<StructuredStatement>) {
    out.push(statement.clone());
    let children: Vec<StructuredStatement> =
        if let StructuredStatement::Block { statements, .. } = statement {
            statements.iter().cloned().collect()
        } else {
            let cell: RefCell<Vec<StructuredStatement>> = RefCell::new(Vec::new());
            let _ =
                StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                    cell.borrow_mut().push(child.clone());
                    child.clone()
                });
            cell.into_inner()
        };
    for child in &children {
        collect_structured(child, out);
    }
}

/// C# `Assignments`：树里每一句整句赋给局部的 `L = e`。
fn assignments(statement: &StructuredStatement) -> Vec<(i32, SemanticExpression)> {
    if let StructuredStatement::Semantic {
        statement: semantic,
        ..
    } = statement
        && let SemanticStatementKind::Assign { target, value } = &semantic.kind
        && let SemanticExpressionKind::Local { id, .. } = &target.kind
    {
        return vec![(*id, owned(value))];
    }

    if let StructuredStatement::Block { statements, .. } = statement {
        return statements
            .iter()
            .flat_map(|item| assignments(item))
            .collect();
    }

    let cell: RefCell<Vec<StructuredStatement>> = RefCell::new(Vec::new());
    let _ = StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
        cell.borrow_mut().push(child.clone());
        child.clone()
    });
    cell.into_inner()
        .iter()
        .flat_map(|child| assignments(child))
        .collect()
}

/// C# `RemoveDefinitions`。
fn remove_definitions(statement: &StructuredStatement, flow: &Flow) -> StructuredStatement {
    if let StructuredStatement::Block { statements, .. } = statement {
        return StructuredStatementFactory::block(
            statements
                .iter()
                .filter(|item| {
                    !flow.is_definition(item)
                        && !flow.is_folded_store(item)
                        && !flow.is_placeholder(item)
                        && !flow.is_copy(item)
                })
                .map(|item| remove_definitions(item, flow))
                .collect::<Vec<StructuredStatement>>(),
        );
    }

    StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
        remove_definitions(child, flow)
    })
}

/// C# `IsPath`。
fn is_path(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Field {
            is_static: true,
            receiver: None,
            ..
        } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => is_root(receiver) || is_path(receiver),
        SemanticExpressionKind::Call {
            inlined_field: Some(_),
            receiver: Some(receiver),
            ..
        } if InlinedAccessorPurity::is_pure_load(expression) => {
            is_root(receiver) || is_path(receiver)
        }
        _ => false,
    }
}

/// C# `IsRoot`。
fn is_root(expression: &SemanticExpression) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
    )
}

/// C# `IsRead`。
fn is_read(expression: &SemanticExpression) -> bool {
    is_path(expression) || {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } = &expression.kind
        else {
            return false;
        };
        matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=")
            && is_compared_operand(left)
            && is_compared_operand(right)
    }
}

/// C# `IsComparedOperand`。
fn is_compared_operand(expression: &SemanticExpression) -> bool {
    is_root(expression)
        || is_path(expression)
        || matches!(expression.kind, SemanticExpressionKind::Constant { .. })
}

/// C# `Placeholder`（CopyGroups 内的静态）：Default/Uninitialized 且无实参。
fn is_placeholder_value(value: &SemanticExpression) -> bool {
    matches!(
        &value.kind,
        SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized") && arguments.is_empty()
    )
}

/// C# `WrittenFields`：写这个字段碰到的存储——它自己，以及沿值类型接收者往上的外层字段。
fn written_fields(field_expression: &SemanticExpression) -> Vec<FieldKey> {
    let mut out: Vec<FieldKey> = Vec::new();
    let mut current = field_expression;
    loop {
        let SemanticExpressionKind::Field { key, receiver, .. } = &current.kind else {
            break;
        };
        out.push(key.clone());
        let Some(receiver) = receiver else {
            break;
        };
        if matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
            && matches!(receiver.kind, SemanticExpressionKind::Field { .. })
        {
            current = receiver;
        } else {
            break;
        }
    }
    out
}

fn push_key(keys: &mut Vec<FieldKey>, key: FieldKey) {
    if !keys.iter().any(|existing| {
        existing.name == key.name
            && TypeKey::same_definition(&existing.declaring_type, &key.declaring_type)
    }) {
        keys.push(key);
    }
}

/// C# `MutableKeys`：P 链上会变的字段键（数组 Length 不算）；比较的两边各一条链。
fn mutable_keys(read: &SemanticExpression) -> Vec<FieldKey> {
    let mut keys: Vec<FieldKey> = Vec::new();
    if let SemanticExpressionKind::Binary { left, right, .. } = &read.kind {
        for key in mutable_keys(left) {
            push_key(&mut keys, key);
        }
        for key in mutable_keys(right) {
            push_key(&mut keys, key);
        }
        return keys;
    }

    let mut current = read.clone();
    loop {
        match &current.kind {
            SemanticExpressionKind::Field { key, receiver, .. } => {
                let is_array_length = key.name.as_ref() == "Length"
                    && ((key.declaring_type.namespace.as_ref() == "System"
                        && key.declaring_type.name.as_ref() == "Array")
                        || ManagedArrayType::rank_of_name(&key.declaring_type.name) >= 1);
                if !is_array_length {
                    push_key(&mut keys, key.clone());
                }
                let Some(receiver) = receiver else {
                    break;
                };
                current = owned(receiver);
            }
            SemanticExpressionKind::Call {
                inlined_field: Some(inlined),
                receiver: Some(receiver),
                ..
            } => {
                push_key(&mut keys, inlined.clone());
                current = owned(receiver);
            }
            _ => break,
        }
    }
    keys
}

/// C# `IsCall`。
fn is_call(node: &SemanticExpression) -> bool {
    match &node.kind {
        SemanticExpressionKind::Call {
            inlined_accessor, ..
        } => {
            *inlined_accessor != InlinedAccessorKind::Getter
                && !KnownPureCalls::is_pure(node)
                && !KnownPureCalls::is_read_only(node)
        }
        SemanticExpressionKind::NewObject { .. } => true,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
            !name.starts_with("arm64.") && !name.starts_with("ssa.")
        }
        _ => false,
    }
}

/// C# `Loop` 的测委托。
enum LoopTest<'a> {
    Identity,
    Expr(&'a Arc<SemanticExpression>),
    CallKillsOrIdentity(bool),
}

/// C# `Loop` 的闩委托。
enum LoopLatch<'a> {
    Identity,
    Expr(&'a Arc<SemanticExpression>),
    Assign(&'a SemanticStatement),
}

/// C# `Frame`。
struct Frame {
    is_loop: bool,
    break_value: Option<u64>,
    continue_value: Option<u64>,
}

/// C# `Flow` 类：「此刻 L 的值就是 P」的前向数据流，一组局部各占一位。
struct Flow {
    group: Vec<i32>,
    read: SemanticExpression,
    private_storage: bool,
    keys: Vec<FieldKey>,
    local: i32,
    bits: HashMap<i32, usize>,
    full: u64,
    roots: HashSet<i32>,
    parameters: HashSet<i32>,
    frames: Vec<Frame>,
    recording: bool,
    settled: HashMap<usize, HashMap<u64, Option<u64>>>,
    paired: HashSet<usize>,
    storing: HashSet<usize>,
    failed: bool,
    reads: i32,
}

impl Flow {
    fn new(group: Vec<i32>, read: SemanticExpression, private_storage: bool) -> Self {
        let keys = mutable_keys(&read);
        let local = if group.len() == 1 { group[0] } else { i32::MIN };
        let bits: HashMap<i32, usize> = group
            .iter()
            .enumerate()
            .map(|(index, id)| (*id, index))
            .collect();
        let full = if group.len() >= 64 {
            u64::MAX
        } else {
            (1u64 << group.len()) - 1
        };
        let mut roots: HashSet<i32> = HashSet::new();
        let mut parameters: HashSet<i32> = HashSet::new();
        for node in walk_expr(&read) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    roots.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    parameters.insert(*index);
                }
                _ => {}
            }
        }
        Self {
            group,
            read,
            private_storage,
            keys,
            local,
            bits,
            full,
            roots,
            parameters,
            frames: Vec::new(),
            recording: true,
            settled: HashMap::new(),
            paired: HashSet::new(),
            storing: HashSet::new(),
            failed: false,
            reads: 0,
        }
    }

    fn bit(&self, id: i32) -> u64 {
        1u64 << self.bits[&id]
    }

    fn in_group(&self, id: i32) -> bool {
        self.bits.contains_key(&id)
    }

    fn mentions_group(&self, statement: &StructuredStatement) -> bool {
        self.group
            .iter()
            .any(|id| StructuredLiveness::mentions(statement, *id))
    }

    /// P 链上有会变的字段时，调用之后 L 就不再是 P；P 在没交出去的值类型局部里时调用改不到。
    fn call_kills(&self) -> bool {
        !self.keys.is_empty() && !self.private_storage
    }

    #[track_caller]
    fn fail(&mut self) {
        self.fail_detail(None);
    }

    /// C# `Fail(detail, line)`：`IL2CPP_TRACE_RELOAD=1` 时报出哪一组在哪条判据上放弃（只报第一次）。
    #[track_caller]
    fn fail_detail(&mut self, detail: Option<&str>) {
        if !self.failed && crate::cached_env!("IL2CPP_TRACE_RELOAD") == Some("1") {
            let group: Vec<String> = self.group.iter().map(|id| id.to_string()).collect();
            eprintln!(
                "[reload] [{}] = {} 放弃于第 {} 行 {}",
                group.join(","),
                SemanticDump::expression(&self.read),
                std::panic::Location::caller().line(),
                detail.unwrap_or("")
            );
        }
        self.failed = true;
    }

    fn is_folded_store(&self, statement: &StructuredStatement) -> bool {
        self.storing.contains(&ptr_of(statement))
    }

    /// C# `NarrowsStoredField`（静态）。
    fn narrows_stored_field(local_type: &TypeConstraint, field_type: &TypeConstraint) -> bool {
        matches!(local_type, TypeConstraint::Integer { width, .. } if *width > 0)
            && matches!(field_type, TypeConstraint::Integer { width, .. } if *width > 0)
            && match (local_type, field_type) {
                (
                    TypeConstraint::Integer { width: lw, .. },
                    TypeConstraint::Integer { width: fw, .. },
                ) => fw < lw,
                _ => false,
            }
    }

    /// C# `StoredRightAfter`。
    fn stored_right_after(&self, statements: &[StructuredStatement], index: usize) -> bool {
        let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = &statements[index]
        else {
            return false;
        };
        let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
            return false;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return false;
        };
        if *id != self.local {
            return false;
        }
        // read 须是单个根（局部 / 形参 / 静态字段）的字段链一层。
        let single_root_field = matches!(
            &self.read.kind,
            SemanticExpressionKind::Field {
                receiver,
                ..
            } if receiver.as_ref().is_none_or(|receiver| matches!(
                receiver.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ))
        );
        if !single_root_field
            || Self::narrows_stored_field(&target.ty, &self.read.ty)
            || walk_expr(value).iter().any(|node| match &node.kind {
                SemanticExpressionKind::Local { id: nid, .. } => {
                    *nid == self.local || self.roots.contains(nid)
                }
                SemanticExpressionKind::Parameter { index: root, .. } => {
                    *root != -1 && self.parameters.contains(root)
                }
                _ => false,
            })
        {
            return false;
        }
        if index + 1 >= statements.len() {
            return false;
        }
        let StructuredStatement::Semantic {
            statement: next, ..
        } = &statements[index + 1]
        else {
            return false;
        };
        let SemanticStatementKind::Assign {
            target: stored,
            value: stored_value,
        } = &next.kind
        else {
            return false;
        };
        matches!(&stored_value.kind, SemanticExpressionKind::Local { id: sid, .. } if *sid == self.local)
            && StructuralEquality::equal_expression(stored, &self.read)
    }

    fn is_placeholder(&self, statement: &StructuredStatement) -> bool {
        self.placeholder_of(statement).is_some()
    }

    /// C# `PlaceholderOf`。
    fn placeholder_of(&self, statement: &StructuredStatement) -> Option<i32> {
        let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
        else {
            return None;
        };
        let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
            return None;
        };
        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if self.in_group(*id))
            && matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if matches!(name.as_ref(), "Default" | "Uninitialized") && arguments.is_empty()
            )
        {
            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                return Some(*id);
            }
        }
        None
    }

    fn is_definition(&self, statement: &StructuredStatement) -> bool {
        self.defined_by(statement).is_some()
    }

    /// C# `DefinedBy`：`L = P`（或与相邻存储成对的那句）写的局部。
    fn defined_by(&self, statement: &StructuredStatement) -> Option<i32> {
        if self.paired.contains(&ptr_of(statement)) {
            return Some(self.local);
        }
        let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
        else {
            return None;
        };
        let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return None;
        };
        if self.in_group(*id) && StructuralEquality::equal_expression(value, &self.read) {
            Some(*id)
        } else {
            None
        }
    }

    fn is_copy(&self, statement: &StructuredStatement) -> bool {
        self.copy_of(statement).is_some()
    }

    /// C# `CopyOf`：组内拷贝 `L = M`。
    fn copy_of(&self, statement: &StructuredStatement) -> Option<(i32, i32)> {
        let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
        else {
            return None;
        };
        let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
            return None;
        };
        let (
            SemanticExpressionKind::Local { id: target_id, .. },
            SemanticExpressionKind::Local { id: source_id, .. },
        ) = (&target.kind, &value.kind)
        else {
            return None;
        };
        if self.in_group(*target_id) && self.in_group(*source_id) {
            Some((*target_id, *source_id))
        } else {
            None
        }
    }

    /// C# `PairsWithStore`。
    fn pairs_with_store(&self, statements: &[StructuredStatement], index: usize) -> bool {
        let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = &statements[index]
        else {
            return false;
        };
        let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
            return false;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return false;
        };
        if *id != self.local
            || Self::narrows_stored_field(&target.ty, &self.read.ty)
            || !matches!(
                value.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Constant { .. }
            )
        {
            return false;
        }

        let stores = |at: i64| -> bool {
            if at < 0 || at as usize >= statements.len() {
                return false;
            }
            let StructuredStatement::Semantic {
                statement: other, ..
            } = &statements[at as usize]
            else {
                return false;
            };
            let SemanticStatementKind::Assign {
                target: stored,
                value: stored_value,
            } = &other.kind
            else {
                return false;
            };
            StructuralEquality::equal_expression(stored, &self.read)
                && StructuralEquality::equal_expression(stored_value, value)
        };

        stores(index as i64 - 1) || stores(index as i64 + 1)
    }

    /// C# `PairedBefore`。
    fn paired_before(&self, statements: &[StructuredStatement], index: usize) -> bool {
        index > 0
            && matches!(
                &statements[index - 1],
                StructuredStatement::Semantic { statement: semantic, .. }
                    if matches!(&semantic.kind, SemanticStatementKind::Assign { target: stored, .. } if StructuralEquality::equal_expression(stored, &self.read))
            )
    }

    /// C# `Statements`。
    fn statements_flow(
        &mut self,
        statements: &[StructuredStatement],
        available: Option<u64>,
    ) -> Option<u64> {
        let mut available = available;
        let mut index = 0;
        while index < statements.len() {
            let Some(avail) = available else {
                // 前一句已经跳走：这一句只经由标签可达，而标签一律不收。
                if self.mentions_group(&statements[index])
                    || matches!(statements[index], StructuredStatement::Label { .. })
                {
                    self.fail();
                }
                index += 1;
                continue;
            };

            if self.stored_right_after(statements, index) {
                if self.recording {
                    self.storing.insert(ptr_of(&statements[index + 1]));
                }
                index += 2;
                available = Some(self.full);
                continue;
            }

            if self.pairs_with_store(statements, index) {
                if self.recording {
                    self.paired.insert(ptr_of(&statements[index]));
                }
                // 成对的那句存储写了 P：存储在前时它已经走过（置假），在后时这里先跳过它。
                if index + 1 < statements.len() && !self.paired_before(statements, index) {
                    index += 1;
                }
                available = Some(self.full);
                index += 1;
                continue;
            }

            available = self.statement_flow(&statements[index], avail);
            index += 1;
        }
        available
    }

    /// C# `Statement`。
    fn statement_flow(&mut self, statement: &StructuredStatement, available: u64) -> Option<u64> {
        match statement {
            StructuredStatement::Semantic { .. } => self.semantic_flow(statement, available),
            StructuredStatement::Block { .. } => {
                self.statements_flow(&block_items(statement), Some(available))
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                let after = self.expression_flow(condition, available);
                let then_out = self.statements_flow(&block_items(then), Some(after));
                let else_out = match otherwise {
                    Some(other) => self.statements_flow(&block_items(other), Some(after)),
                    None => Some(after),
                };
                meet(then_out, else_out)
            }
            StructuredStatement::While {
                condition, body, ..
            } => self.loop_flow(
                statement,
                available,
                LoopTest::Expr(condition),
                LoopLatch::Identity,
                body,
                true,
            ),
            StructuredStatement::DoWhile {
                body, condition, ..
            } => self.loop_flow(
                statement,
                available,
                LoopTest::Identity,
                LoopLatch::Expr(condition),
                body,
                false,
            ),
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                if self.writes_semantic(initializer) || self.writes_semantic(iterator) {
                    self.fail();
                    return Some(0);
                }
                let entry = self.check_semantic(initializer, available);
                self.loop_flow(
                    statement,
                    entry,
                    LoopTest::Expr(condition),
                    LoopLatch::Assign(iterator),
                    body,
                    true,
                )
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                // 每圈开头 MoveNext / Current、出口之后的 Dispose 都是调用。
                if let Some(item) = item
                    && let SemanticExpressionKind::Local { id, .. } = &item.kind
                    && self.in_group(*id)
                {
                    self.fail();
                    return Some(0);
                }
                let entry = self.expression_flow(collection, available);
                let test = LoopTest::CallKillsOrIdentity(self.call_kills());
                match self.loop_flow(statement, entry, test, LoopLatch::Identity, body, true) {
                    Some(exit) => Some(if self.call_kills() { 0 } else { exit }),
                    None => None,
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                let after = self.expression_flow(selector, available);
                self.frames.push(Frame {
                    is_loop: false,
                    break_value: None,
                    continue_value: None,
                });
                let mut exit: Option<u64> = None;
                for arm in cases.iter() {
                    match arm {
                        StructuredStatement::SwitchCase { matches, body, .. } => {
                            for m in matches.iter() {
                                self.expression_flow(&arc_of(m), after);
                            }
                            exit =
                                meet(exit, self.statements_flow(&block_items(body), Some(after)));
                        }
                        other => {
                            exit =
                                meet(exit, self.statements_flow(&block_items(other), Some(after)));
                        }
                    }
                }
                exit = meet(
                    exit,
                    self.statements_flow(&block_items(default), Some(after)),
                );
                let break_value = self
                    .frames
                    .pop()
                    .map(|frame| frame.break_value)
                    .unwrap_or(None);
                meet(exit, break_value)
            }
            StructuredStatement::Break { .. } => {
                self.jump(available, true);
                None
            }
            StructuredStatement::Continue { .. } => {
                self.jump(available, false);
                None
            }
            StructuredStatement::Label { .. }
            | StructuredStatement::Goto { .. }
            | StructuredStatement::Try { .. } => {
                if self.mentions_group(statement)
                    || matches!(
                        statement,
                        StructuredStatement::Label { .. } | StructuredStatement::Goto { .. }
                    )
                {
                    let detail = match statement {
                        StructuredStatement::Label { .. } => "Label",
                        StructuredStatement::Goto { .. } => "Goto",
                        StructuredStatement::Try { .. } => "Try",
                        _ => "",
                    };
                    self.fail_detail(Some(detail));
                }
                if matches!(statement, StructuredStatement::Goto { .. }) {
                    None
                } else {
                    Some(0)
                }
            }
            _ => {
                if self.mentions_group(statement) {
                    self.fail();
                }
                Some(0)
            }
        }
    }

    fn apply_test(&mut self, test: &LoopTest, head: u64) -> u64 {
        match test {
            LoopTest::Identity => head,
            LoopTest::Expr(expr) => self.expression_flow(expr, head),
            LoopTest::CallKillsOrIdentity(kills) => {
                if *kills {
                    0
                } else {
                    head
                }
            }
        }
    }

    fn apply_latch(&mut self, latch: &LoopLatch, value: u64) -> u64 {
        match latch {
            LoopLatch::Identity => value,
            LoopLatch::Expr(expr) => self.expression_flow(expr, value),
            LoopLatch::Assign(assign) => self.check_semantic(assign, value),
        }
    }

    /// C# `Loop`：头上的值 = 进来的值 ∧ 回边的值，只减不增。
    fn loop_flow(
        &mut self,
        owner: &StructuredStatement,
        available: u64,
        test: LoopTest,
        latch: LoopLatch,
        body: &StructuredStatement,
        test_first: bool,
    ) -> Option<u64> {
        let key = ptr_of(owner);
        if !self.recording
            && let Some(settled) = self
                .settled
                .get(&key)
                .and_then(|entries| entries.get(&available).copied())
        {
            return settled;
        }

        let mut head = available;
        let recording = self.recording;
        self.recording = false;
        for _ in 0..self.group.len() + 2 {
            let back = self.round(head, &test, &latch, body, test_first).1;
            let next = available & back.unwrap_or(self.full);
            if next == head {
                break;
            }
            head = next;
        }

        self.recording = recording;
        let (exit, _) = self.round(head, &test, &latch, body, test_first);
        if !recording {
            self.settled.entry(key).or_default().insert(available, exit);
        }
        exit
    }

    /// C# `Round`。
    fn round(
        &mut self,
        head: u64,
        test: &LoopTest,
        latch: &LoopLatch,
        body: &StructuredStatement,
        test_first: bool,
    ) -> (Option<u64>, Option<u64>) {
        self.frames.push(Frame {
            is_loop: true,
            break_value: None,
            continue_value: None,
        });
        let after_test = if test_first {
            self.apply_test(test, head)
        } else {
            head
        };
        let after_body = self.statements_flow(&block_items(body), Some(after_test));
        let frame = self.frames.pop().unwrap_or(Frame {
            is_loop: true,
            break_value: None,
            continue_value: None,
        });
        let reaches_latch = meet(after_body, frame.continue_value);
        let back = reaches_latch.map(|value| self.apply_latch(latch, value));
        // 先测后做：出口在头上；先做后测：出口在体尾那次测之后，值与回边相同。
        let exit = if test_first { Some(after_test) } else { back };
        (meet(exit, frame.break_value), back)
    }

    /// C# `Jump`。
    fn jump(&mut self, available: u64, is_break: bool) {
        let position = self
            .frames
            .iter()
            .rposition(|frame| is_break || frame.is_loop);
        let Some(position) = position else {
            self.fail();
            return;
        };
        let frame = &mut self.frames[position];
        if is_break {
            frame.break_value = meet(frame.break_value, Some(available));
        } else {
            frame.continue_value = meet(frame.continue_value, Some(available));
        }
    }

    /// C# `Semantic`。
    fn semantic_flow(&mut self, node: &StructuredStatement, available: u64) -> Option<u64> {
        if let Some(defined) = self.defined_by(node) {
            return Some(available | self.bit(defined));
        }

        if let Some((target, source)) = self.copy_of(node) {
            return Some(if available & self.bit(source) != 0 {
                available | self.bit(target)
            } else {
                available & !self.bit(target)
            });
        }

        // 声明占位：此刻 L 不是 P，但不算别的写。
        if let Some(placeholder) = self.placeholder_of(node) {
            return Some(available & !self.bit(placeholder));
        }

        let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = node
        else {
            return Some(0);
        };
        match &semantic.kind {
            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. } => {
                self.check_semantic(semantic, available);
                None
            }
            _ => {
                if self.writes_semantic(semantic) {
                    self.fail();
                    return Some(0);
                }
                Some(self.check_semantic(semantic, available))
            }
        }
    }

    /// C# `Writes`。
    fn writes_semantic(&self, statement: &SemanticStatement) -> bool {
        self.group.iter().any(|id| {
            StructuredLocalWrites::writes(
                &StructuredStatement::Semantic {
                    statement: statement.clone(),
                    evidence: statement.evidence.clone(),
                },
                *id,
            )
        })
    }

    /// C# `Expression`。
    fn expression_flow(&mut self, expression: &Arc<SemanticExpression>, available: u64) -> u64 {
        let statement = SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: expression.clone(),
            },
            evidence: expression.evidence.clone(),
        };
        self.check_semantic(&statement, available)
    }

    /// C# `Check`。
    fn check_semantic(&mut self, statement: &SemanticStatement, available: u64) -> u64 {
        let nodes = SemanticExpressionWalk::all_statement(statement);
        let group_reads: Vec<i32> = nodes
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } if self.in_group(*id) => Some(*id),
                _ => None,
            })
            .collect();
        if !group_reads.is_empty() {
            if self.recording {
                self.reads += group_reads.len() as i32;
                if group_reads.iter().any(|id| available & self.bit(*id) == 0) {
                    self.fail();
                }
            }
            if self.may_modify(statement, &nodes) && self.reads_after_a_call(statement) {
                self.fail();
            }
        }

        if self.may_modify(statement, &nodes) {
            0
        } else {
            available
        }
    }

    /// C# `MayModify`。
    fn may_modify(&self, statement: &SemanticStatement, nodes: &[Arc<SemanticExpression>]) -> bool {
        if matches!(
            statement.kind,
            SemanticStatementKind::StoreIntrinsic { .. }
                | SemanticStatementKind::MemoryFence { .. }
        ) {
            return true;
        }

        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            match &target.kind {
                SemanticExpressionKind::Field { .. }
                    if written_fields(target).iter().any(|written| {
                        self.keys.iter().any(|key| {
                            key.name == written.name
                                && TypeKey::same_definition(
                                    &key.declaring_type,
                                    &written.declaring_type,
                                )
                        })
                    }) =>
                {
                    return true;
                }
                SemanticExpressionKind::Local { id, .. } if self.roots.contains(id) => {
                    return true;
                }
                SemanticExpressionKind::Parameter { index, .. }
                    if self.parameters.contains(index) =>
                {
                    return true;
                }
                SemanticExpressionKind::Dereference { .. } => return true,
                _ => {}
            }
        }

        for node in nodes {
            match &node.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "++" | "--"
                            | "post++"
                            | "post--"
                            | "pre_inc"
                            | "post_inc"
                            | "pre_dec"
                            | "post_dec"
                    ) && self.touches_tracked_location(operand) =>
                {
                    return true;
                }
                SemanticExpressionKind::AddressOf { target }
                    if self.touches_tracked_location(target) =>
                {
                    return true;
                }
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    if let Some(receiver) = receiver
                        && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                        && !KnownPureCalls::is_pure(node)
                        && !KnownPureCalls::is_read_only(node)
                        && self.touches_tracked_location(receiver)
                    {
                        return true;
                    }
                    if !parameter_types.is_empty() {
                        let limit = arguments.len().min(parameter_types.len());
                        for i in 0..limit {
                            if matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                                && self.touches_tracked_location(&arguments[i])
                            {
                                return true;
                            }
                        }
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } if !parameter_types.is_empty() => {
                    let limit = arguments.len().min(parameter_types.len());
                    for i in 0..limit {
                        if matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                            && self.touches_tracked_location(&arguments[i])
                        {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }

        // 只剩不变的数组长度时，普通调用改不了它。
        self.call_kills() && nodes.iter().any(|node| is_call(node))
    }

    /// C# `TouchesTrackedLocation`。
    fn touches_tracked_location(&self, expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => self.roots.contains(id),
            SemanticExpressionKind::Parameter { index, .. } => self.parameters.contains(index),
            SemanticExpressionKind::Field { .. } => {
                written_fields(expression).iter().any(|written| {
                    self.keys.iter().any(|key| {
                        key.name == written.name
                            && TypeKey::same_definition(
                                &key.declaring_type,
                                &written.declaring_type,
                            )
                    })
                }) || matches!(
                    &expression.kind,
                    SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } if self.touches_tracked_location(receiver)
                )
            }
            SemanticExpressionKind::Unary { operand, .. } => self.touches_tracked_location(operand),
            _ => false,
        }
    }

    /// C# `ReadsAfterACall`。
    fn reads_after_a_call(&self, statement: &SemanticStatement) -> bool {
        let mut called = false;
        let mut late = false;
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                // 目标本身的读写在右边算完之后才发生，先走它的接收者与下标。
                match &target.kind {
                    SemanticExpressionKind::Field { receiver, .. } => {
                        self.visit_reads(receiver.as_deref(), &mut called, &mut late);
                    }
                    SemanticExpressionKind::ArrayElement {
                        array,
                        index,
                        second,
                        extra_indices,
                    } => {
                        self.visit_reads(Some(array), &mut called, &mut late);
                        self.visit_reads(Some(index), &mut called, &mut late);
                        self.visit_reads(second.as_deref(), &mut called, &mut late);
                        for extra in extra_indices.iter() {
                            self.visit_reads(Some(extra), &mut called, &mut late);
                        }
                    }
                    _ => {}
                }
                self.visit_reads(Some(value), &mut called, &mut late);
            }
            SemanticStatementKind::Expression { value } => {
                self.visit_reads(Some(value), &mut called, &mut late);
            }
            SemanticStatementKind::Return {
                value: Some(returned),
            } => {
                self.visit_reads(Some(returned), &mut called, &mut late);
            }
            SemanticStatementKind::Throw { value, .. } => {
                self.visit_reads(Some(value), &mut called, &mut late);
            }
            _ => return true,
        }
        late
    }

    fn visit_reads(
        &self,
        expression: Option<&SemanticExpression>,
        called: &mut bool,
        late: &mut bool,
    ) {
        let Some(expression) = expression else {
            return;
        };
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } if self.in_group(*id) => {
                *late |= *called;
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                self.visit_reads(receiver.as_deref(), called, late);
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                self.visit_reads(Some(array), called, late);
                self.visit_reads(Some(index), called, late);
                self.visit_reads(second.as_deref(), called, late);
                for extra in extra_indices.iter() {
                    self.visit_reads(Some(extra), called, late);
                }
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                self.visit_reads(Some(left), called, late);
                self.visit_reads(Some(right), called, late);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                self.visit_reads(Some(operand), called, late);
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                self.visit_reads(receiver.as_deref(), called, late);
                for argument in arguments.iter() {
                    self.visit_reads(Some(argument), called, late);
                }
                *called |= is_call(expression);
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter() {
                    self.visit_reads(Some(argument), called, late);
                }
                *called = true;
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    self.visit_reads(Some(argument), called, late);
                }
                *called |= is_call(expression);
            }
            _ => {
                // 别的节点按整颗算：里面有读、而前面已有调用就算晚。
                let nodes = walk_expr(expression);
                if nodes.iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if self.in_group(*id))
                }) {
                    *late |= *called;
                }
                if nodes.iter().any(|node| is_call(node)) {
                    *called = true;
                }
            }
        }
    }
}

/// C# `Meet`。
fn meet(left: Option<u64>, right: Option<u64>) -> Option<u64> {
    match (left, right) {
        (None, other) => other,
        (Some(value), None) => Some(value),
        (Some(a), Some(b)) => Some(a & b),
    }
}
