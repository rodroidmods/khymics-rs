//! Port of `Khymics.Decompiler/Structuring/StructuredStraightConstantBranchPass.cs`
//! (369 lines): 直线路径上已知的整数常量定下的分支。
//!
//! 同一串语句里最近一次写是 `L = C`，其后到某个 if 之间没有再写 L、
//! 也没有标签，这个 if 的条件按这些已知常量算得出真假时，只留走得到的那一臂；
//! 参与过判定、之后再也没有读的局部，连同它的常量写（和声明占位）一起删掉。
//!
//! clang 早已把直线上的常量传播干净，输出里还剩这种形状，只能是结构化把汇合处的代码抄进了各个前驱。
//! 只用条件求值（`StructuredConstantConditionPass::evaluate`），不往别处代入。循环体、switch 的各臂、try 的
//! 处理块从空集开始；复合语句之后去掉其中写过的局部，含标签的复合语句之后全部作废；
//! 被 ++/--、byref 实参、lambda、运行时内建引用过的局部不参与。
//!
//! NOTE(port): C# `SemanticExpression.Constant` 的定位到已知字典里的就是那一整条表达式
//! （`constant with { Type = local.Type }`）；Rust 侧存整条 `SemanticExpression` 值。
//! C# `Walker` 的按引用相等（`ReferenceEquals`）以结构相等（`PartialEq`）替代：本文件
//! `block` 未改时返回原语句的克隆，值相等即等价于引用未变。
//! C# `lambda.StructuredBody` 对应核心 `SemanticExpressionKind::Lambda` 的
//! `structured_body` 字段；lambda 的 `body_statements()` 与结构化体两路都收。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticStatementKind, TypeConstraint,
};

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_constant_condition_pass::evaluate;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredStraightConstantBranchPass : IStructuredResugaringPass`。
pub struct StructuredStraightConstantBranchPass;

impl Default for StructuredStraightConstantBranchPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredStraightConstantBranchPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_core(
        body: &StructuredStatement,
        _context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        let mut walker = Walker {
            excluded: Self::excluded(body),
            decided: HashSet::new(),
        };
        let mut known: HashMap<i32, SemanticExpression> = HashMap::new();
        let rewritten = walker.block(body, &mut known);
        if walker.decided.is_empty() {
            return body.clone();
        }

        let reads = Self::reads(&rewritten);
        let dead: HashSet<i32> = walker
            .decided
            .iter()
            .copied()
            .filter(|id| {
                reads.get(id).copied().unwrap_or(0) == 0
                    && Self::only_constant_writes(&rewritten, *id)
            })
            .collect();
        if dead.is_empty() {
            rewritten
        } else {
            Self::strip(&rewritten, &dead)
        }
    }

    /// C# `ChildBlocks(statement)`。
    fn child_blocks(statement: &StructuredStatement) -> Vec<Option<StructuredStatement>> {
        match statement {
            StructuredStatement::If {
                then, otherwise, ..
            } => vec![
                Some((**then).clone()),
                otherwise.as_ref().map(|item| (**item).clone()),
            ],
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
                .into_iter()
                .map(Some)
                .collect(),
            StructuredStatement::Using { body, .. }
            | StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. } => vec![Some((**body).clone())],
            StructuredStatement::Switch { cases, default, .. } => {
                let mut blocks: Vec<Option<StructuredStatement>> = cases
                    .iter()
                    .map(|item| {
                        if let StructuredStatement::SwitchCase { body, .. } = item {
                            Some((**body).clone())
                        } else {
                            Some(item.clone())
                        }
                    })
                    .collect();
                blocks.push(Some((**default).clone()));
                blocks
            }
            _ => Vec::new(),
        }
    }

    /// C# `Same<T>(original, rewritten)`：子块（按引用）不变时返回原句。
    fn same(original: &StructuredStatement, rewritten: StructuredStatement) -> StructuredStatement {
        let before = Self::child_blocks(original);
        let after = Self::child_blocks(&rewritten);
        if before.len() == after.len() && before.iter().zip(after.iter()).all(|(a, b)| a == b) {
            original.clone()
        } else {
            rewritten
        }
    }

    fn is_integer(constant: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return false;
        };
        matches!(
            constant.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
        ) && matches!(
            value,
            ConstValue::I64(_)
                | ConstValue::U64(_)
                | ConstValue::I32(_)
                | ConstValue::U32(_)
                | ConstValue::I16(_)
                | ConstValue::U16(_)
                | ConstValue::U8(_)
                | ConstValue::I8(_)
                | ConstValue::Bool(_)
        )
    }

    /// 声明占位（发射成不带初值的声明）不算写。
    fn is_placeholder(value: &SemanticExpression) -> bool {
        matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "Uninitialized" && arguments.is_empty()
        )
    }

    fn has_label(statement: Option<&StructuredStatement>) -> bool {
        let Some(statement) = statement else {
            return false;
        };
        let mut labels: Vec<Arc<str>> = Vec::new();
        StructuredLabels::collect_labels(statement, &mut labels);
        !labels.is_empty()
    }

    /// 不按直线写序推断的局部：被 ++/--、byref 实参、lambda 体、运行时内建的实参引用过的。
    fn excluded(body: &StructuredStatement) -> HashSet<i32> {
        let mut excluded: HashSet<i32> = HashSet::new();
        for node in StructuredExpressionWalk::all(body) {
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
                    ) =>
                {
                    if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                        excluded.insert(*id);
                    }
                }
                SemanticExpressionKind::AddressOf { target } => {
                    for local in
                        SemanticExpressionWalk::all(Some(target))
                            .iter()
                            .filter_map(|item| {
                                if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                                    Some(*id)
                                } else {
                                    None
                                }
                            })
                    {
                        excluded.insert(local);
                    }
                }
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for index in 0..arguments.len() {
                        let is_by_ref_or_unknown = if !parameter_types.is_empty()
                            && index < parameter_types.len()
                        {
                            matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
                        } else {
                            matches!(
                                arguments[index].ty,
                                TypeConstraint::ManagedValue { .. }
                                    | TypeConstraint::ManagedByRef { .. }
                            )
                        };
                        if is_by_ref_or_unknown
                            && let SemanticExpressionKind::Local { id, .. } = &arguments[index].kind
                        {
                            excluded.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for index in 0..arguments.len() {
                        let is_by_ref_or_unknown = if !parameter_types.is_empty()
                            && index < parameter_types.len()
                        {
                            matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
                        } else {
                            matches!(
                                arguments[index].ty,
                                TypeConstraint::ManagedValue { .. }
                                    | TypeConstraint::ManagedByRef { .. }
                            )
                        };
                        if is_by_ref_or_unknown
                            && let SemanticExpressionKind::Local { id, .. } = &arguments[index].kind
                        {
                            excluded.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::Lambda {
                    structured_body, ..
                } => {
                    for statement in node.body_statements() {
                        for sub in SemanticExpressionWalk::all_statement(statement) {
                            if let SemanticExpressionKind::Local { id, .. } = &sub.kind {
                                excluded.insert(*id);
                            }
                        }
                    }
                    if let Some(structured) = structured_body {
                        for sub in StructuredExpressionWalk::all(structured.as_ref()) {
                            if let SemanticExpressionKind::Local { id, .. } = &sub.kind {
                                excluded.insert(*id);
                            }
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                            excluded.insert(*id);
                        }
                    }
                }
                _ => {}
            }
        }
        excluded
    }

    /// 语句（任意深处）里被赋值的局部。
    fn assigned(statement: &StructuredStatement) -> Vec<i32> {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    vec![*id]
                } else {
                    Vec::new()
                }
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                let mut output: Vec<i32> = Vec::new();
                if let SemanticStatementKind::Assign { target, .. } = &initializer.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    output.push(*id);
                }
                for extra in extra_initializers.iter() {
                    if let SemanticStatementKind::Assign { target, .. } = &extra.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        output.push(*id);
                    }
                }
                if let SemanticStatementKind::Assign { target, .. } = &iterator.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    output.push(*id);
                }
                for extra in extra_iterators.iter() {
                    if let SemanticStatementKind::Assign { target, .. } = &extra.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        output.push(*id);
                    }
                }
                output.extend(Self::assigned(body));
                output
            }
            StructuredStatement::ForEach { item, body, .. } => {
                let mut output: Vec<i32> = Vec::new();
                if let Some(item) = item
                    && let SemanticExpressionKind::Local { id, .. } = &item.kind
                {
                    output.push(*id);
                }
                output.extend(Self::assigned(body));
                output
            }
            StructuredStatement::Using { resource, body, .. } => {
                let mut output: Vec<i32> = Vec::new();
                if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                    output.push(*id);
                }
                output.extend(Self::assigned(body));
                output
            }
            StructuredStatement::Try {
                exception, catches, ..
            } => {
                let mut output: Vec<i32> = Vec::new();
                if let Some(caught) = exception
                    && let SemanticExpressionKind::Local { id, .. } = &caught.kind
                {
                    output.push(*id);
                }
                for clause in catches.iter() {
                    if let Some(caught) = &clause.exception
                        && let SemanticExpressionKind::Local { id, .. } = &caught.kind
                    {
                        output.push(*id);
                    }
                }
                for child in StructuredBlocks::children(statement) {
                    output.extend(Self::assigned(&child));
                }
                output
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().flat_map(Self::assigned).collect()
            }
            _ => Self::child_blocks(statement)
                .iter()
                .filter_map(|child| child.as_ref())
                .flat_map(Self::assigned)
                .collect(),
        }
    }

    /// 每个局部被读的次数：赋值目标那一处不算。
    fn reads(body: &StructuredStatement) -> HashMap<i32, i32> {
        let counts = StructuredExpressionWalk::count_locals(body);
        let mut result: HashMap<i32, i32> = counts.into_iter().collect();
        for target in Self::targets(body) {
            *result.entry(target).or_insert(0) -= 1;
        }
        result
    }

    fn targets(statement: &StructuredStatement) -> Vec<i32> {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    vec![*id]
                } else {
                    Vec::new()
                }
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().flat_map(Self::targets).collect()
            }
            other => {
                let mut output: Vec<i32> = Self::child_blocks(other)
                    .iter()
                    .filter_map(|child| child.as_ref())
                    .filter(|child| matches!(child, StructuredStatement::Block { .. }))
                    .flat_map(Self::targets)
                    .collect();
                if let StructuredStatement::For {
                    initializer,
                    iterator,
                    ..
                } = other
                {
                    for assign in [initializer, iterator] {
                        if let SemanticStatementKind::Assign { target, .. } = &assign.kind
                            && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        {
                            output.push(*id);
                        }
                    }
                }
                output
            }
        }
    }

    fn only_constant_writes(body: &StructuredStatement, id: i32) -> bool {
        Self::writes(body, id).iter().all(|value| {
            matches!(value.kind, SemanticExpressionKind::Constant { .. })
                || Self::is_placeholder(value)
        }) && !Self::assigned(body)
            .iter()
            .copied()
            .collect::<HashSet<i32>>()
            .difference(&Self::targets(body).into_iter().collect::<HashSet<i32>>())
            .any(|x| *x == id)
    }

    fn writes(statement: &StructuredStatement, id: i32) -> Vec<SemanticExpression> {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && *target_id == id
                {
                    vec![(**value).clone()]
                } else {
                    Vec::new()
                }
            }
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .flat_map(|item| Self::writes(item, id))
                .collect(),
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                ..
            } => {
                let mut output: Vec<SemanticExpression> = Vec::new();
                for assign in [initializer, iterator] {
                    if let SemanticStatementKind::Assign { target, value } = &assign.kind
                        && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                        && *target_id == id
                    {
                        output.push((**value).clone());
                    }
                }
                output.extend(Self::writes(body, id));
                output
            }
            _ => Self::child_blocks(statement)
                .iter()
                .filter_map(|child| child.as_ref())
                .filter(|child| matches!(child, StructuredStatement::Block { .. }))
                .flat_map(|child| Self::writes(child, id))
                .collect(),
        }
    }

    fn strip(block: &StructuredStatement, dead: &HashSet<i32>) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return Self::strip_nested(block, dead);
        };
        let kept: Vec<StructuredStatement> = statements
            .iter()
            .filter(|statement| !Self::is_dead_write(statement, dead))
            .map(|statement| Self::strip_nested(statement, dead))
            .collect();
        StructuredStatementFactory::block(kept)
    }

    fn is_dead_write(statement: &StructuredStatement, dead: &HashSet<i32>) -> bool {
        if let StructuredStatement::Semantic { statement, .. } = statement
            && let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            dead.contains(id)
        } else {
            false
        }
    }

    fn strip_nested(statement: &StructuredStatement, dead: &HashSet<i32>) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::strip(statement, dead),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::strip(then, dead)),
                otherwise: otherwise
                    .as_ref()
                    .map(|item| Box::new(Self::strip(item, dead))),
                evidence: evidence.clone(),
            },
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
                body: Box::new(Self::strip(body, dead)),
                handler: Box::new(Self::strip(handler, dead)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(Self::strip(body, dead)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::strip(body, dead)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::strip(body, dead)),
                condition: condition.clone(),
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
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::strip(body, dead)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(Self::strip(body, dead)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|item| {
                            if let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = item
                            {
                                StructuredStatement::SwitchCase {
                                    matches: matches.clone(),
                                    body: Box::new(Self::strip(body, dead)),
                                    evidence: evidence.clone(),
                                    includes_default: *includes_default,
                                }
                            } else {
                                item.clone()
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::strip(default, dead)),
                evidence: evidence.clone(),
            },
            _ => statement.clone(),
        }
    }
}

/// C# `Walker`（私有嵌套类）。
struct Walker {
    excluded: HashSet<i32>,
    decided: HashSet<i32>,
}

impl Walker {
    fn block(
        &mut self,
        block: &StructuredStatement,
        known: &mut HashMap<i32, SemanticExpression>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut changed = false;
        for statement in statements.iter() {
            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } = statement
                && let Some(truth) = self.decide(condition, known)
                && !Self::has_label(if truth {
                    otherwise.as_deref()
                } else {
                    Some(&**then)
                })
            {
                // 走得到的那一臂接着这串直线往下走。
                let taken = if truth {
                    Some(&**then)
                } else {
                    otherwise.as_deref()
                };
                if let Some(taken) = taken {
                    let rewritten = self.block(taken, known);
                    if let StructuredStatement::Block { statements, .. } = &rewritten {
                        output.extend(statements.iter().cloned());
                    }
                }
                changed = true;
                continue;
            }

            let next = self.statement(statement, known);
            if &next != statement {
                changed = true;
            }
            output.push(next);
        }

        if changed {
            StructuredStatementFactory::block(output)
        } else {
            block.clone()
        }
    }

    fn has_label(statement: Option<&StructuredStatement>) -> bool {
        StructuredStraightConstantBranchPass::has_label(statement)
    }

    fn statement(
        &mut self,
        statement: &StructuredStatement,
        known: &mut HashMap<i32, SemanticExpression>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => {
                if let SemanticStatementKind::Assign { target, value } = &sem.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    let id = *id;
                    if matches!(value.kind, SemanticExpressionKind::Constant { .. })
                        && StructuredStraightConstantBranchPass::is_integer(value)
                        && !self.excluded.contains(&id)
                    {
                        known.insert(id, (**value).clone());
                    } else if !StructuredStraightConstantBranchPass::is_placeholder(value) {
                        known.remove(&id);
                    }
                }
                return statement.clone();
            }
            StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
            | StructuredStatement::Goto { .. } => return statement.clone(),
            StructuredStatement::Label { .. } => {
                known.clear();
                return statement.clone();
            }
            StructuredStatement::Block { .. } => {
                return self.block(statement, known);
            }
            _ => {}
        }

        let rewritten = match statement {
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let mut then_known = known.clone();
                let new_then = self.block(then, &mut then_known);
                let new_otherwise = otherwise.as_ref().map(|item| {
                    let mut copy = known.clone();
                    Box::new(self.block(item, &mut copy))
                });
                StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(new_then),
                    otherwise: new_otherwise,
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
            } => {
                let mut body_known = known.clone();
                let new_body = self.block(body, &mut body_known);
                let mut empty: HashMap<i32, SemanticExpression> = HashMap::new();
                let new_handler = self.block(handler, &mut empty);
                let new_catches: Arc<[super::structured_ast::CatchClause]> = if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause| {
                                let mut empty: HashMap<i32, SemanticExpression> = HashMap::new();
                                super::structured_ast::CatchClause {
                                    body: Box::new(self.block(&clause.body, &mut empty)),
                                    evidence: clause.evidence.clone(),
                                    exception: clause.exception.clone(),
                                    catch_type: clause.catch_type.clone(),
                                    filter: clause.filter.clone(),
                                }
                            })
                            .collect::<Vec<_>>(),
                    )
                };
                let new_finally = finally.as_ref().map(|fin| {
                    let mut empty: HashMap<i32, SemanticExpression> = HashMap::new();
                    Box::new(self.block(fin, &mut empty))
                });
                StructuredStatement::Try {
                    body: Box::new(new_body),
                    handler: Box::new(new_handler),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: new_catches,
                    finally: new_finally,
                    is_fault: *is_fault,
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                let mut copy = known.clone();
                StructuredStatement::Using {
                    resource: resource.clone(),
                    initializer: initializer.clone(),
                    body: Box::new(self.block(body, &mut copy)),
                    evidence: evidence.clone(),
                    is_lock: *is_lock,
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let mut empty: HashMap<i32, SemanticExpression> = HashMap::new();
                StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(self.block(body, &mut empty)),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let mut empty: HashMap<i32, SemanticExpression> = HashMap::new();
                StructuredStatement::DoWhile {
                    body: Box::new(self.block(body, &mut empty)),
                    condition: condition.clone(),
                    evidence: evidence.clone(),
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
                let mut empty: HashMap<i32, SemanticExpression> = HashMap::new();
                StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: condition.clone(),
                    iterator: iterator.clone(),
                    body: Box::new(self.block(body, &mut empty)),
                    evidence: evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let mut empty: HashMap<i32, SemanticExpression> = HashMap::new();
                StructuredStatement::ForEach {
                    item: item.clone(),
                    collection: collection.clone(),
                    body: Box::new(self.block(body, &mut empty)),
                    evidence: evidence.clone(),
                    typed_item: *typed_item,
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let rewritten_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|item| {
                        if let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } = item
                        {
                            let mut empty: HashMap<i32, SemanticExpression> = HashMap::new();
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(self.block(body, &mut empty)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            }
                        } else {
                            item.clone()
                        }
                    })
                    .collect();
                let mut empty: HashMap<i32, SemanticExpression> = HashMap::new();
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(rewritten_cases),
                    default: Box::new(self.block(default, &mut empty)),
                    evidence: evidence.clone(),
                }
            }
            _ => statement.clone(),
        };
        let rewritten = StructuredStraightConstantBranchPass::same(statement, rewritten);
        if StructuredStraightConstantBranchPass::has_label(Some(statement)) {
            known.clear();
        } else {
            for id in StructuredStraightConstantBranchPass::assigned(statement) {
                known.remove(&id);
            }
        }
        rewritten
    }

    /// 条件里每个读到的已知局部换成它的常量之后的真值；没有已知局部参与、或算不出来时为 None。
    fn decide(
        &mut self,
        condition: &Arc<SemanticExpression>,
        known: &HashMap<i32, SemanticExpression>,
    ) -> Option<bool> {
        if known.is_empty() {
            return None;
        }

        let used: RefCell<HashSet<i32>> = RefCell::new(HashSet::new());
        let substituted = SemanticExpressionRewrite::expression(
            condition.clone(),
            &|node: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && let Some(constant) = known.get(id)
                {
                    used.borrow_mut().insert(*id);
                    let mut replaced = constant.clone();
                    replaced.ty = node.ty.clone();
                    return Arc::new(replaced);
                }
                node
            },
            false,
        );
        let used = used.into_inner();
        if used.is_empty() {
            return None;
        }
        let truth = evaluate(&substituted)?;
        self.decided.extend(used);
        Some(truth)
    }
}

impl IStructuredResugaringPass for StructuredStraightConstantBranchPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_core(&body, context))
    }
}
