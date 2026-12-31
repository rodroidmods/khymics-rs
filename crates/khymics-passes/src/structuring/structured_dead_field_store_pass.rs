//! Port of `Khymics.Decompiler/Structuring/StructuredDeadFieldStorePass.cs` (587 lines):
//! 值类型局部上读不到的字段写。il2cpp 照 IL 的 `.locals init` 把结构体局部清零，`memset` 被折成逐字段写 0：
//! `hit.m_Collider = null; hit.m_Point.x = 0f; …`，随后它先被 `out` 实参整颗写掉（`GetGroundHit(out hit)`）才读。
//! 清零写在源码里不存在，留着还逼发射端在方法头声明 `WheelHit hit = default;`。
//!
//! 按结构化 AST 对「这个局部上的这条字段路径」做逆向活跃性：一句字段写之后，沿任何路径在这条路径被重写之前都读不到它，就删掉。
//! 重写它的是写这条路径本身或它外面某一层的赋值（`m.payload._array = null; … m.payload = seg;`：值类型赋值整颗拷贝，里面每个字段都盖掉）、
//! 整颗局部的赋值、一定求值过的 `out` 实参；读到它的是和这条路径有重叠的读——它本身、它外面的某一层（连同整颗局部）、它里面的某一段。
//! 同一颗值上别的字段（C# 的字段互不重叠）的读写与它无关。
//! 条件的短路按求值顺序算：`a || !TryGet(out x)` 为假时 TryGet 一定求值过，为真时不一定。
//! 循环按不动点，break / continue 落到各自的去处；try / using 里出现这个局部时按活着算。
//! 只删值平凡地纯的写（字面量、局部、形参），内联 setter 折回的调用（二进制里就是一次字段写）同账。
//! 体里有 goto / 标签 / 分派器、或局部被 lambda 捕获时这个局部整组不动。
//! 判据只看数据流与 C# 的值类型 / out 语义，不绑类型名。路径上每一层都得是值类型：中间隔着一个引用（`s.node.value = 0`）
//! 写的是堆上的对象，局部死了它也看得见。
//!
//! NOTE(port): C# 死写集合与 `Sweep` 以语句对象引用身份（`ReferenceEqualityComparer`）判同；
//! Rust 值语义没有稳定引用身份，死写集记原树语句节点地址（`statement as *const _ as usize`），
//! `Sweep` 在同一棵原树引用上走，故与引用身份等价。`Sweep` 的 `ReferenceEquals` 未变判据则以结构相等判。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ByRefDirection, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use crate::semantics::semantic_resolvers::IInstanceFieldLookup;
use crate::semantics::semantic_value_stability::SemanticValueStability;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk as StructuredTreeWalk;
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredDeadFieldStorePass : IStructuredResugaringPass`。
pub struct StructuredDeadFieldStorePass;

impl Default for StructuredDeadFieldStorePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredDeadFieldStorePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredDeadFieldStorePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if Self::has_unstructured_flow(&body) {
            return body;
        }

        let mut candidates: IndexMap<(i32, String), Vec<FieldKey>> = IndexMap::new();
        Self::collect_candidates(&body, &mut candidates);
        if candidates.is_empty() {
            return body;
        }

        let mut dead: HashSet<usize> = HashSet::new();
        let mut escaped: HashMap<i32, bool> = HashMap::new();
        let lookup = context.field_lookup.as_deref();
        let declaring = context.semantic.method.declaring_type.clone();
        for ((local, _), path) in candidates.iter() {
            let analysis = Liveness::new(*local, path.clone(), lookup, declaring.clone());
            let escapes = *escaped
                .entry(*local)
                .or_insert_with(|| analysis.escapes(&body));
            if escapes {
                continue;
            }

            analysis.live_in(&body, false, Flow::none());
            dead.extend(analysis.dead.borrow().iter().copied());
        }

        if dead.is_empty() {
            body
        } else {
            Box::new(Self::sweep_block(&body, &dead))
        }
    }
}

impl StructuredDeadFieldStorePass {
    fn collect_candidates(
        statement: &StructuredStatement,
        candidates: &mut IndexMap<(i32, String), Vec<FieldKey>>,
    ) {
        if let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
            && let Some(chain) = Self::chain(target)
            && !chain.fields.is_empty()
            && Self::is_trivially_pure(value)
        {
            let path_key = chain
                .fields
                .iter()
                .map(|field| field.name.as_ref())
                .collect::<Vec<_>>()
                .join("\u{1}");
            candidates
                .entry((chain.root_id, path_key))
                .or_insert(chain.fields);
            return;
        }

        if let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Expression { value },
                    ..
                },
            ..
        } = statement
            && let Some(setter) = Self::inlined_setter_store(value)
        {
            let path_key = setter
                .fields
                .iter()
                .map(|field| field.name.as_ref())
                .collect::<Vec<_>>()
                .join("\u{1}");
            candidates
                .entry((setter.root_id, path_key))
                .or_insert(setter.fields);
            return;
        }

        for child in Self::children(statement) {
            Self::collect_candidates(&child, candidates);
        }
    }

    /// 式子是值类型局部上的一条字段路径（`hit.m_Point.x` 是 hit 上的 m_Point、x；局部本身是空路径）：每一步的接收者都是值类型，
    /// 所以这处存储就在局部自己的那块里。中间隔着引用类型的（`s.node.value`）、根不是值类型局部的为 None。
    /// 保留 `FieldKey` 以便识别显式布局联合体（`[FieldOffset]` 重叠字段）。
    fn chain(expression: &SemanticExpression) -> Option<Chain> {
        let mut fields: Vec<FieldKey> = Vec::new();
        let mut current: &SemanticExpression = expression;
        while let SemanticExpressionKind::Field {
            key,
            is_static: false,
            receiver: Some(receiver),
        } = &current.kind
            && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
        {
            fields.push(key.clone());
            current = receiver;
        }

        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            return None;
        };
        if !matches!(current.ty, TypeConstraint::ManagedValue { .. }) {
            return None;
        }

        fields.reverse();
        Some(Chain {
            root_id: *id,
            fields,
        })
    }

    /// 内联 setter 折回的调用（`hitInfo.distance = 0f`）：二进制里就是一次字段写（`InlinedAccessorKind.Setter`，写的是
    /// `SemanticExpression.Call.InlinedField`），接收者是值类型局部上的一条路径、写的值平凡地纯时，和直接写那个字段同账。
    fn inlined_setter_store(expression: &SemanticExpression) -> Option<SetterStore> {
        let SemanticExpressionKind::Call {
            inlined_accessor: khymics_core::ir::InlinedAccessorKind::Setter,
            inlined_field: Some(written),
            receiver: Some(receiver),
            arguments,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) || arguments.len() != 1 {
            return None;
        }
        let holder = Self::chain(receiver)?;
        let value = &arguments[0];
        if !Self::is_trivially_pure(value) {
            return None;
        }
        let mut fields = holder.fields;
        fields.push(written.clone());
        Some(SetterStore {
            root_id: holder.root_id,
            fields,
            value: value.clone(),
        })
    }

    /// 字面量、局部、形参，以及清零留下的 `default`（按字段类型写的零值：`m.payload._array = default`）。
    fn is_trivially_pure(value: &SemanticExpression) -> bool {
        matches!(
            value.kind,
            SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
        ) || matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "Default" && arguments.is_empty()
        )
    }

    fn has_unstructured_flow(statement: &StructuredStatement) -> bool {
        matches!(
            statement,
            StructuredStatement::Goto { .. }
                | StructuredStatement::GotoCase { .. }
                | StructuredStatement::Label { .. }
        ) || Self::children(statement)
            .iter()
            .any(Self::has_unstructured_flow)
    }

    fn sweep_block(block: &StructuredStatement, dead: &HashSet<usize>) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut changed = false;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            if dead.contains(&(statement as *const StructuredStatement as usize)) {
                changed = true;
                continue;
            }

            let rewritten = Self::sweep(statement, dead);
            changed |= rewritten != *statement;
            output.push(rewritten);
        }

        if changed {
            StructuredStatement::Block {
                statements: Arc::from(output),
                evidence: evidence.clone(),
            }
        } else {
            block.clone()
        }
    }

    fn sweep(statement: &StructuredStatement, dead: &HashSet<usize>) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::sweep_block(statement, dead),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let new_then = Self::sweep(then, dead);
                let new_otherwise = otherwise
                    .as_ref()
                    .map(|else_block| Self::sweep(else_block, dead));
                let otherwise_same = match (&new_otherwise, otherwise) {
                    (None, None) => true,
                    (Some(mapped), Some(original)) => mapped == &**original,
                    _ => false,
                };
                if new_then == **then && otherwise_same {
                    statement.clone()
                } else {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(new_then),
                        otherwise: new_otherwise.map(Box::new),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let new_body = Self::sweep(body, dead);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let new_body = Self::sweep(body, dead);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::DoWhile {
                        body: Box::new(new_body),
                        condition: condition.clone(),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => {
                let new_body = Self::sweep(body, dead);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::For {
                        initializer: initializer.clone(),
                        condition: condition.clone(),
                        iterator: iterator.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        extra_initializers: extra_initializers.clone(),
                        extra_iterators: extra_iterators.clone(),
                    }
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let new_body = Self::sweep(body, dead);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::ForEach {
                        item: item.clone(),
                        collection: collection.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        typed_item: *typed_item,
                    }
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                let new_body = Self::sweep(body, dead);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::Using {
                        resource: resource.clone(),
                        initializer: initializer.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        is_lock: *is_lock,
                    }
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
            } => {
                let new_body = Self::sweep(body, dead);
                let new_handler = Self::sweep(handler, dead);
                let mut catches_changed = false;
                let new_catches: Vec<khymics_core::ir::CatchClause> = catches
                    .iter()
                    .map(|clause| {
                        let body = Self::sweep(&clause.body, dead);
                        catches_changed |= body != *clause.body;
                        khymics_core::ir::CatchClause {
                            body: Box::new(body),
                            evidence: clause.evidence.clone(),
                            exception: clause.exception.clone(),
                            catch_type: clause.catch_type.clone(),
                            filter: clause.filter.clone(),
                        }
                    })
                    .collect();
                let new_finally = finally
                    .as_ref()
                    .map(|fin| Box::new(Self::sweep(fin, dead)));
                let finally_changed = match (&new_finally, finally) {
                    (Some(new_fin), Some(old_fin)) => **new_fin != **old_fin,
                    (None, None) => false,
                    _ => true,
                };
                if new_body == **body
                    && new_handler == **handler
                    && !catches_changed
                    && !finally_changed
                {
                    statement.clone()
                } else {
                    StructuredStatement::Try {
                        body: Box::new(new_body),
                        handler: Box::new(new_handler),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: Arc::from(new_catches),
                        finally: new_finally,
                        is_fault: *is_fault,
                    }
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let mut changed = false;
                let mut new_cases: Vec<StructuredStatement> = Vec::with_capacity(cases.len());
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } = item
                    else {
                        new_cases.push(item.clone());
                        continue;
                    };
                    let new_body = Self::sweep(body, dead);
                    changed |= new_body != **body;
                    new_cases.push(if new_body == **body {
                        item.clone()
                    } else {
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(new_body),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    });
                }
                let fallback = Self::sweep(default, dead);
                changed |= fallback != **default;
                if !changed {
                    statement.clone()
                } else {
                    StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: Arc::from(new_cases),
                        default: Box::new(fallback),
                        evidence: evidence.clone(),
                    }
                }
            }
            other => other.clone(),
        }
    }

    /// C# 此趟私有的 `Children`（块为各语句本身、Try 按 `TryChildren` 口径，与
    /// `StructuredBlocks.Children` 不完全同形，故照原文此处另立）。
    fn children(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        match statement {
            StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let mut children = vec![(**then).clone()];
                if let Some(otherwise) = otherwise {
                    children.push((**otherwise).clone());
                }
                children
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => vec![(**body).clone()],
            StructuredStatement::Switch { cases, default, .. } => {
                let mut children: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|case| {
                        let StructuredStatement::SwitchCase { body, .. } = case else {
                            unreachable!("Switch.cases 恒为 SwitchCase 变体")
                        };
                        (**body).clone()
                    })
                    .collect();
                children.push((**default).clone());
                children
            }
            StructuredStatement::Try { .. } => Self::try_children(statement),
            _ => Vec::new(),
        }
    }

    fn try_children(guarded: &StructuredStatement) -> Vec<StructuredStatement> {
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
        let mut children = vec![(**body).clone()];
        if !catches.is_empty() {
            for clause in catches.iter() {
                children.push((*clause.body).clone());
            }
        } else if matches!(
            handler.as_ref(),
            StructuredStatement::Block { statements, .. } if !statements.is_empty()
        ) {
            children.push((**handler).clone());
        }
        if let Some(fin) = finally {
            children.push((**fin).clone());
        }
        children
    }
}

fn any_local_root(expression: &SemanticExpression) -> Option<i32> {
    let mut current = expression;
    while let SemanticExpressionKind::Field {
        is_static: false,
        receiver: Some(receiver),
        ..
    } = &current.kind
    {
        current = receiver;
    }
    match &current.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// C# `Chain` 的元组返回值（`(Local Root, ImmutableArray<FieldKey> Fields)`）在 Rust 以局部根编号承其面。
struct Chain {
    root_id: i32,
    fields: Vec<FieldKey>,
}

/// C# `InlinedSetterStore` 的元组返回值。
struct SetterStore {
    root_id: i32,
    fields: Vec<FieldKey>,
    value: SemanticExpression,
}

/// C# `Flow(bool? Break, bool? Continue)`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Flow {
    break_: Option<bool>,
    continue_: Option<bool>,
}

impl Flow {
    fn none() -> Self {
        Self {
            break_: None,
            continue_: None,
        }
    }
}

/// C# 嵌套 `Liveness(local, path, lookup, declaring)`。
struct Liveness<'a> {
    local: i32,
    path: Vec<FieldKey>,
    lookup: Option<&'a dyn IInstanceFieldLookup>,
    declaring: TypeKey,
    recording: Cell<bool>,
    dead: RefCell<HashSet<usize>>,
}

impl<'a> Liveness<'a> {
    fn new(
        local: i32,
        path: Vec<FieldKey>,
        lookup: Option<&'a dyn IInstanceFieldLookup>,
        declaring: TypeKey,
    ) -> Self {
        Self {
            local,
            path,
            lookup,
            declaring,
            recording: Cell::new(true),
            dead: RefCell::new(HashSet::new()),
        }
    }

    /// 这条路径和 `fields` 有重叠：一个是另一个的前缀（同一处、外面的某一层、里面的某一段），
    /// 或者某一步落到显式布局联合体的重叠字段上（`[FieldOffset]` 重叠，如 `u.intVal` 与 `u.floatVal`）。
    fn overlaps(&self, fields: &[FieldKey]) -> bool {
        let shared = fields.len().min(self.path.len());
        for index in 0..shared {
            if fields[index].name != self.path[index].name {
                return self.lookup.is_some_and(|lookup| {
                    TypeKey::same_definition(
                        &fields[index].declaring_type,
                        &self.path[index].declaring_type,
                    ) && SemanticValueStability::fields_overlap_explicitly(
                        &fields[index],
                        &self.path[index],
                        lookup,
                        &self.declaring,
                    )
                });
            }
        }

        true
    }

    /// 写 `fields` 把这条路径整个盖掉：必须是精确同名（自身或外层，不含部分重叠的联合体兄弟字段）。
    fn covers(&self, fields: &[FieldKey]) -> bool {
        if fields.len() > self.path.len() {
            return false;
        }

        for index in 0..fields.len() {
            if fields[index].name != self.path[index].name {
                return false;
            }
        }

        true
    }

    /// 局部出现在 lambda 体里（闭包捕获）或被取地址（`&s` / `&s.a`，指针别名可读到写）。
    fn escapes(&self, body: &StructuredStatement) -> bool {
        for node in StructuredTreeWalk::all(body) {
            if matches!(node.kind, SemanticExpressionKind::Lambda { .. })
                && SemanticExpressionWalk::all(Some(&node))
                    .iter()
                    .any(|item| self.is_local(item))
            {
                return true;
            }

            if let SemanticExpressionKind::AddressOf { target } = &node.kind
                && any_local_root(target).is_some_and(|id| id == self.local)
            {
                return true;
            }

            if let SemanticExpressionKind::Unary { operator, operand } = &node.kind
                && matches!(
                    operator.as_ref(),
                    "&" | "ref" | "out" | "byref" | "address_of" | "addressof"
                )
                && any_local_root(operand).is_some_and(|id| id == self.local)
            {
                return true;
            }

            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &node.kind
                && matches!(name.as_ref(), "address_of" | "ref")
                && arguments
                    .iter()
                    .any(|argument| any_local_root(argument).is_some_and(|id| id == self.local))
            {
                return true;
            }
        }

        false
    }

    fn live_in(&self, statement: &StructuredStatement, live_out: bool, flow: Flow) -> bool {
        match statement {
            StructuredStatement::Semantic { .. } => self.semantic(statement, live_out),
            StructuredStatement::Block { statements, .. } => {
                let mut live = live_out;
                for index in (0..statements.len()).rev() {
                    live = self.live_in(&statements[index], live, flow);
                }
                live
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                let then_live = self.live_in(then, live_out, flow);
                let otherwise_live = otherwise.as_ref().map_or(live_out, |else_block| {
                    self.live_in(else_block, live_out, flow)
                });
                self.uses(condition)
                    || (then_live && !self.kills_on(condition, true))
                    || (otherwise_live && !self.kills_on(condition, false))
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                let head = |head: bool| -> bool {
                    self.uses(condition)
                        || (self.live_in(
                            body,
                            head,
                            Flow {
                                break_: Some(live_out),
                                continue_: Some(head),
                            },
                        ) && !self.kills_on(condition, true))
                        || (live_out && !self.kills_on(condition, false))
                };
                let converged = self.converge(&head);
                head(converged)
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                let head = |head: bool| -> bool {
                    let test = self.uses(condition)
                        || (head && !self.kills_on(condition, true))
                        || (live_out && !self.kills_on(condition, false));
                    self.live_in(
                        body,
                        test,
                        Flow {
                            break_: Some(live_out),
                            continue_: Some(test),
                        },
                    )
                };
                let converged = self.converge(&head);
                head(converged)
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                // init; while (cond) { body; step }，continue 落到 step。
                let head = |head: bool| -> bool {
                    let mut step = head;
                    for i in (0..extra_iterators.len()).rev() {
                        step = self.assign(&extra_iterators[i], step);
                    }
                    step = self.assign(iterator, step);
                    self.uses(condition)
                        || (self.live_in(
                            body,
                            step,
                            Flow {
                                break_: Some(live_out),
                                continue_: Some(step),
                            },
                        ) && !self.kills_on(condition, true))
                        || (live_out && !self.kills_on(condition, false))
                };
                let mut after_init = {
                    let converged = self.converge(&head);
                    head(converged)
                };
                for i in (0..extra_initializers.len()).rev() {
                    after_init = self.assign(&extra_initializers[i], after_init);
                }
                self.assign(initializer, after_init)
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                if let Some(item) = item
                    && self.is_local(item)
                {
                    return true;
                }

                let head = |head: bool| -> bool {
                    self.live_in(
                        body,
                        head,
                        Flow {
                            break_: Some(live_out),
                            continue_: Some(head),
                        },
                    ) || live_out
                };
                let converged = self.converge(&head);
                self.uses(collection) || head(converged)
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                // 每臂都要走一遍（记死写）：不能让 Any 短路掉后面的臂。
                let switch_flow = Flow {
                    break_: Some(live_out),
                    continue_: flow.continue_,
                };
                let mut live = self.live_in(default, live_out, switch_flow);
                for case in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        continue;
                    };
                    live |= self.live_in(body, live_out, switch_flow);
                }
                self.uses(selector)
                    || cases.iter().any(|case| {
                        let StructuredStatement::SwitchCase { matches, .. } = case else {
                            return false;
                        };
                        matches.iter().any(|matched| self.uses(matched))
                    })
                    || live
            }
            StructuredStatement::Try { body, .. } => {
                let fin = statement.try_effective_finally();
                let after_try = fin
                    .as_deref()
                    .map_or(live_out, |fin| self.live_in(fin, live_out, flow));
                let finally_reads_on_throw = fin
                    .as_deref()
                    .is_some_and(|fin| self.live_in_dry(fin, false, flow));
                let handler_flow = if let Some(fin) = fin.as_deref() {
                    Flow {
                        break_: flow.break_.map(|b| self.live_in_dry(fin, b, flow)),
                        continue_: flow
                            .continue_
                            .map(|c| self.live_in_dry(fin, c, flow)),
                    }
                } else {
                    flow
                };

                let mut catch_live = false;
                let saved_recording = self.recording.get();
                if finally_reads_on_throw {
                    self.recording.set(false);
                }
                for clause in statement.try_all_catches().iter() {
                    let mut clause_live = clause
                        .filter
                        .as_ref()
                        .is_some_and(|filter| self.uses(filter))
                        || self.live_in(&clause.body, after_try, handler_flow);
                    if clause
                        .exception
                        .as_ref()
                        .is_some_and(|ex| self.is_local(ex))
                    {
                        clause_live = false;
                    }
                    catch_live |= clause_live;
                }
                self.recording.set(saved_recording);

                let body_protected_by_handler = catch_live || finally_reads_on_throw;
                if body_protected_by_handler {
                    self.recording.set(false);
                }
                let body_live =
                    self.live_in(body, after_try || body_protected_by_handler, handler_flow);
                self.recording.set(saved_recording);

                // 抛出可以从体里任何一处转到处理器：这个局部出现在里面就按活着算。
                body_live
                    || body_protected_by_handler
                    || StructuredTreeWalk::all(statement)
                        .iter()
                        .any(|node| self.is_local(node))
            }
            StructuredStatement::Using { body, .. } => {
                if StructuredTreeWalk::all(statement)
                    .iter()
                    .any(|node| self.is_local(node))
                {
                    return true;
                }

                self.live_in(body, live_out, flow)
            }
            StructuredStatement::Break { .. } => flow.break_.unwrap_or(true),
            StructuredStatement::Continue { .. } => flow.continue_.unwrap_or(true),
            _ => true,
        }
    }

    fn live_in_dry(&self, statement: &StructuredStatement, live_out: bool, flow: Flow) -> bool {
        let recording = self.recording.get();
        self.recording.set(false);
        let result = self.live_in(statement, live_out, flow);
        self.recording.set(recording);
        result
    }

    /// 循环头的活跃性从「不活」往上收（布尔格上单调，两圈内收敛），迭代中途不记死写；返回收敛值，由调用方带着记录再走最后一遍。
    fn converge<F>(&self, head: &F) -> bool
    where
        F: Fn(bool) -> bool,
    {
        let recording = self.recording.get();
        self.recording.set(false);
        let mut live = false;
        loop {
            let next = head(live);
            if next == live {
                break;
            }
            live = next;
        }
        self.recording.set(recording);
        live
    }

    fn semantic(&self, semantic: &StructuredStatement, live_out: bool) -> bool {
        let StructuredStatement::Semantic { statement, .. } = semantic else {
            return true;
        };
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            // 非 Assign 的几条臂（Expression 的 setter 臂另行处理）按 C# switch 顺序逐条试。
            return self.semantic_non_assign(semantic, statement, live_out);
        };
        if let Some(chain) = StructuredDeadFieldStorePass::chain(target)
            && chain.root_id == self.local
        {
            if !self.covers(&chain.fields) {
                // 写的是这条路径里面的一段、或同一颗值上别的字段：路径上的值还在。
                return self.uses(value) || live_out;
            }

            if self.recording.get()
                && !live_out
                && chain.fields.len() == self.path.len()
                && StructuredDeadFieldStorePass::is_trivially_pure(value)
            {
                self.dead
                    .borrow_mut()
                    .insert(semantic as *const StructuredStatement as usize);
            }

            return self.uses(value);
        }
        if self.is_local(target) {
            return self.uses(value);
        }
        self.uses(target) || self.uses(value) || (live_out && !self.kills_always(value))
    }

    fn semantic_non_assign(
        &self,
        semantic: &StructuredStatement,
        statement: &SemanticStatement,
        live_out: bool,
    ) -> bool {
        match &statement.kind {
            SemanticStatementKind::Expression { value }
                if StructuredDeadFieldStorePass::inlined_setter_store(value)
                    .is_some_and(|setter| setter.root_id == self.local) =>
            {
                let setter =
                    StructuredDeadFieldStorePass::inlined_setter_store(value).expect("checked");
                if !self.covers(&setter.fields) {
                    return self.uses(&setter.value) || live_out;
                }

                if self.recording.get() && !live_out && setter.fields.len() == self.path.len() {
                    self.dead
                        .borrow_mut()
                        .insert(semantic as *const StructuredStatement as usize);
                }

                self.uses(&setter.value)
            }
            SemanticStatementKind::Expression { value } => {
                self.uses(value) || (live_out && !self.kills_always(value))
            }
            SemanticStatementKind::Return { value } => {
                value.as_ref().is_some_and(|value| self.uses(value))
            }
            SemanticStatementKind::Throw { value, .. } => self.uses(value),
            _ => {
                SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|node| self.is_local(node))
                    || live_out
            }
        }
    }

    fn assign(&self, assign: &SemanticStatement, live_out: bool) -> bool {
        let SemanticStatementKind::Assign { target, value } = &assign.kind else {
            return self.uses_assign_fallback(assign, live_out);
        };
        if let Some(chain) = StructuredDeadFieldStorePass::chain(target)
            && chain.root_id == self.local
        {
            self.uses(value) || (live_out && !self.covers(&chain.fields))
        } else if self.is_local(target) {
            self.uses(value)
        } else {
            self.uses(target) || self.uses(value) || (live_out && !self.kills_always(value))
        }
    }

    /// C# `Assign` 的形参恒为 `SemanticStatement.Assign`；非 Assign 时按通用臂以免越界（For 初值/步进由构造保证为 Assign）。
    fn uses_assign_fallback(&self, assign: &SemanticStatement, live_out: bool) -> bool {
        SemanticExpressionWalk::all_statement(assign)
            .iter()
            .any(|node| self.is_local(node))
            || live_out
    }

    fn is_local(&self, expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == self.local)
    }

    fn is_out_argument(
        &self,
        arguments: &[SemanticExpression],
        parameter_types: &[TypeConstraint],
        index: usize,
    ) -> bool {
        self.is_local(&arguments[index])
            && !parameter_types.is_empty()
            && index < parameter_types.len()
            && matches!(
                &parameter_types[index],
                TypeConstraint::ManagedByRef {
                    direction: ByRefDirection::Out,
                    ..
                }
            )
    }

    /// 表达式读到这条路径上的值：读的那处和它有重叠（整颗局部、外面的某一层、它本身、里面的某一段）。out 实参不算读。
    fn uses(&self, expression: &SemanticExpression) -> bool {
        if let Some(read) = StructuredDeadFieldStorePass::chain(expression)
            && read.root_id == self.local
        {
            return self.overlaps(&read.fields);
        }

        // 这一处出现没按值类型定型（认不成路径）：照整颗读算。
        if self.is_local(expression) {
            return true;
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                structure_return,
                ..
            } => {
                (receiver
                    .as_ref()
                    .is_some_and(|receiver| self.uses(receiver)))
                    || arguments
                        .iter()
                        .enumerate()
                        .filter(|(index, _)| {
                            !self.is_out_argument(arguments, parameter_types, *index)
                        })
                        .any(|(_, argument)| self.uses(argument))
                    || structure_return
                        .as_ref()
                        .is_some_and(|structure| self.uses(structure))
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => arguments
                .iter()
                .enumerate()
                .filter(|(index, _)| !self.is_out_argument(arguments, parameter_types, *index))
                .any(|(_, argument)| self.uses(argument)),
            _ => SemanticExpressionWalk::children(expression)
                .iter()
                .any(|child| self.uses(child)),
        }
    }

    /// 求值这个表达式一定会经某次调用的 out 实参把局部整颗写掉。短路 / 条件运算只算一定求值的那一侧。
    fn kills_always(&self, expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                ..
            } => {
                arguments
                    .iter()
                    .enumerate()
                    .any(|(index, _)| self.is_out_argument(arguments, parameter_types, index))
                    || receiver
                        .as_ref()
                        .is_some_and(|receiver| self.kills_always(receiver))
                    || arguments.iter().any(|argument| self.kills_always(argument))
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => {
                arguments
                    .iter()
                    .enumerate()
                    .any(|(index, _)| self.is_out_argument(arguments, parameter_types, index))
                    || arguments.iter().any(|argument| self.kills_always(argument))
            }
            SemanticExpressionKind::Binary { operator, left, .. }
                if operator.as_ref() == "&&" || operator.as_ref() == "||" =>
            {
                self.kills_always(left)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                self.kills_always(left) || self.kills_always(right)
            }
            SemanticExpressionKind::Unary { operand, .. } => self.kills_always(operand),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => self.kills_always(receiver),
            _ => false,
        }
    }

    /// 条件求值得到 `outcome` 时，局部一定已被 out 实参整颗写掉。
    fn kills_on(&self, condition: &SemanticExpression, outcome: bool) -> bool {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                self.kills_on(operand, !outcome)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" => {
                if outcome {
                    self.kills_on(left, true)
                        && (self.kills_on(left, false) || self.kills_on(right, true))
                } else {
                    self.kills_on(left, false) || self.kills_on(right, false)
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" => {
                if outcome {
                    self.kills_on(left, true) || self.kills_on(right, true)
                } else {
                    self.kills_on(left, false)
                        && (self.kills_on(left, true) || self.kills_on(right, false))
                }
            }
            _ => self.kills_always(condition),
        }
    }
}
