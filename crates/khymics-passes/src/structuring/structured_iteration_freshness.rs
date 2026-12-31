//! Port of `Khymics.Decompiler/Structuring/StructuredIterationFreshness.cs`
//! (378 lines): 局部 v 在循环里是不是「每圈现写现用」。
//!
//! il2cpp 在方法头给值类型局部清零一次，循环里再逐字段写（`Vector3 v = default;
//! do { v.x = …; v.y = …; v.z = …; Use(v); } while (…);`，源码是循环里的
//! `new Vector3(…)`）。清零挪到每圈开头，读到的值不变，当且仅当每圈里每次读 v 的字段 f 时：
//! f 本圈已经整句写过，或者 f 在整个循环里从没被写过（每圈都还是那个零）；整颗读 v（传值、
//! 拷贝、getter）时，循环里写过的字段本圈都已写过。整句写整颗 v（右边不读 v、out v）之后
//! 本圈不再受限。
//!
//! 按语句顺序走循环体；嵌套的 if / 循环 / switch / try 里的读按进去之前已写的字段判，
//! 里面的写不带出来（保守）。循环头（条件、for 的初值 / 步进、foreach 的集合）提到 v、
//! 标签 / goto、以 v 为接收者的方法调用、ref / 取址、内建实参里直接是 v、lambda 里提到 v，
//! 都不算。v 在循环之外还有没有别的提及由调用方判。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    ByRefDirection, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;

/// C# `internal static class StructuredIterationFreshness`。
pub struct StructuredIterationFreshness;

impl StructuredIterationFreshness {
    pub fn fresh_each_iteration(loop_statement: &StructuredStatement, id: i32) -> bool {
        let Some(body) = Self::body(loop_statement) else {
            return false;
        };
        if Self::count(loop_statement, id) != Self::count(body, id) {
            return false;
        }

        let written = Self::written(body, id);
        let mut scanner = Scanner { id, written };
        scanner.sequence(body, &mut HashSet::new()) != Outcome::Fail
    }

    fn body(loop_statement: &StructuredStatement) -> Option<&StructuredStatement> {
        match loop_statement {
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. } => Some(body),
            _ => None,
        }
    }

    fn count(statement: &StructuredStatement, id: i32) -> i32 {
        StructuredExpressionWalk::all(statement)
            .iter()
            .filter(|expression| {
                matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
            })
            .count() as i32
    }

    /// 循环里被写到（整句或部分）的字段；有整颗写或看不清的用法时为 null（每个字段都可能被写）。
    fn written(statement: &StructuredStatement, id: i32) -> Option<HashSet<String>> {
        let mut written: HashSet<String> = HashSet::new();
        for semantic in Self::semantics(statement) {
            let effects = Effects::of(&semantic, id);
            if effects.opaque || effects.whole_write {
                return None;
            }
            if let Some(field) = &effects.field_write {
                written.insert(field.clone());
            }
            if let Some(partial) = &effects.partial_write {
                written.insert(partial.clone());
            }
        }
        Some(written)
    }

    /// 树里所有的语义语句（含 for 的初值 / 步进）。
    fn semantics(statement: &StructuredStatement) -> Vec<SemanticStatement> {
        match statement {
            StructuredStatement::Semantic { statement, .. } => vec![statement.clone()],
            StructuredStatement::Block { statements, .. } => {
                statements.iter().flat_map(Self::semantics).collect()
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let mut output = Self::semantics(then);
                if let Some(otherwise) = otherwise {
                    output.extend(Self::semantics(otherwise));
                }
                output
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => Self::semantics(body),
            StructuredStatement::For {
                body,
                initializer,
                iterator,
                ..
            } => {
                let mut output = Self::semantics(body);
                output.push(initializer.clone());
                output.push(iterator.clone());
                output
            }
            StructuredStatement::Switch { cases, default, .. } => {
                let mut output: Vec<SemanticStatement> = cases
                    .iter()
                    .flat_map(|item| {
                        if let StructuredStatement::SwitchCase { body, .. } = item {
                            Self::semantics(body)
                        } else {
                            Vec::new()
                        }
                    })
                    .collect();
                output.extend(Self::semantics(default));
                output
            }
            StructuredStatement::Try { body, handler, .. } => {
                let mut output = Self::semantics(body);
                output.extend(Self::semantics(handler));
                output
            }
            _ => Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    /// 走完了，没出问题，接着往下走。
    Open,
    /// 整颗 v 被写了：本圈之后的读都是本圈的值。
    Killed,
    /// 可能读到循环开始前（或上一圈）留下的值。
    Fail,
}

struct Scanner {
    id: i32,
    written: Option<HashSet<String>>,
}

impl Scanner {
    /// 按语句顺序走一个块；`done` 是本圈到这里已整句写过的字段（会被改）。
    fn sequence(&mut self, block: &StructuredStatement, done: &mut HashSet<String>) -> Outcome {
        let StructuredStatement::Block { statements, .. } = block else {
            return self.statement(block, done);
        };
        for statement in statements.iter() {
            let outcome = self.statement(statement, done);
            if outcome != Outcome::Open {
                return outcome;
            }
        }
        Outcome::Open
    }

    fn statement(
        &mut self,
        statement: &StructuredStatement,
        done: &mut HashSet<String>,
    ) -> Outcome {
        if StructuredLabels::contains_jump_or_label(statement) {
            return Outcome::Fail;
        }

        if StructuredIterationFreshness::count(statement, self.id) == 0 {
            return Outcome::Open;
        }

        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                let effects = Effects::of(statement, self.id);
                if effects.opaque || !self.readable(&effects, done) {
                    return Outcome::Fail;
                }
                if effects.whole_write {
                    return Outcome::Killed;
                }
                if let Some(field) = &effects.field_write {
                    done.insert(field.clone());
                }
                Outcome::Open
            }
            StructuredStatement::Block { .. } => self.sequence(statement, done),
            _ => {
                if self.nested(statement, done) {
                    Outcome::Open
                } else {
                    Outcome::Fail
                }
            }
        }
    }

    /// 嵌套语句：头上的表达式与每个子块里的读都按进去之前已写的字段判，子块里的写不带出来。
    fn nested(&mut self, statement: &StructuredStatement, done: &HashSet<String>) -> bool {
        let Some((headers, blocks)) = self.parts(statement) else {
            return false;
        };

        for header in headers.iter() {
            let mut effects = Effects::default();
            effects.visit(header.as_deref(), self.id);
            if effects.opaque || effects.whole_write || !self.readable(&effects, done) {
                return false;
            }
        }

        blocks
            .iter()
            .all(|block| self.sequence(block, &mut done.clone()) != Outcome::Fail)
    }

    fn readable(&self, effects: &Effects, done: &HashSet<String>) -> bool {
        effects.reads.iter().all(|field| {
            done.contains(field)
                || self
                    .written
                    .as_ref()
                    .is_some_and(|written| !written.contains(field))
        }) && (!effects.whole_read
            || self
                .written
                .as_ref()
                .is_some_and(|written| written.iter().all(|field| done.contains(field))))
    }

    /// 嵌套语句的头表达式与子块。for 的初值 / 步进是语句：提到 v 就不认（headers 为 null）。
    fn parts(
        &self,
        statement: &StructuredStatement,
    ) -> Option<(
        Vec<Option<Arc<SemanticExpression>>>,
        Vec<StructuredStatement>,
    )> {
        match statement {
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                let mut blocks = vec![(**then).clone()];
                if let Some(otherwise) = otherwise {
                    blocks.push((**otherwise).clone());
                }
                Some((vec![Some(condition.clone())], blocks))
            }
            StructuredStatement::While {
                condition, body, ..
            } => Some((vec![Some(condition.clone())], vec![(**body).clone()])),
            StructuredStatement::DoWhile {
                body, condition, ..
            } => Some((vec![Some(condition.clone())], vec![(**body).clone()])),
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } if !CoreWalk::all_statement(initializer)
                .iter()
                .any(|expression| Self::is(expression, self.id))
                && !CoreWalk::all_statement(iterator)
                    .iter()
                    .any(|expression| Self::is(expression, self.id)) =>
            {
                Some((vec![Some(condition.clone())], vec![(**body).clone()]))
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => Some((
                vec![item.clone(), Some(collection.clone())],
                vec![(**body).clone()],
            )),
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => Some((
                vec![Some(resource.clone()), Some(initializer.clone())],
                vec![(**body).clone()],
            )),
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                let mut headers: Vec<Option<Arc<SemanticExpression>>> =
                    vec![Some(selector.clone())];
                let mut blocks: Vec<StructuredStatement> = Vec::new();
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { matches, body, .. } = item {
                        for matched in matches.iter() {
                            headers.push(Some(Arc::new(matched.clone())));
                        }
                        blocks.push((**body).clone());
                    }
                }
                blocks.push((**default).clone());
                Some((headers, blocks))
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                ..
            } => Some((
                vec![exception.clone()],
                vec![(**body).clone(), (**handler).clone()],
            )),
            _ => None,
        }
    }

    fn is(expression: &SemanticExpression, id: i32) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
    }
}

/// 一条语句（或一个表达式）里 v 的提及：读到的字段、整颗读、整句写的字段、部分写的字段、整颗写、看不清的用法。
#[derive(Default)]
struct Effects {
    reads: HashSet<String>,
    whole_read: bool,
    /// 以 v 为接收者的方法调用、ref / 取址、内建实参里直接是 v、lambda 里提到 v：可能读也可能改写整颗。
    opaque: bool,
    /// `v.f = x`（x 不读 v）写的 f。
    field_write: Option<String>,
    /// `v.f.g = x` 这类只改了 f 一部分的写。
    partial_write: Option<String>,
    /// `v = x`（x 不读 v）或 `out v`：语句里的读之后整颗被写。
    whole_write: bool,
}

impl Effects {
    fn of(statement: &SemanticStatement, id: i32) -> Self {
        let mut effects = Effects::default();
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == id) =>
            {
                effects.visit(Some(value), id);
                effects.whole_write = true;
            }
            SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Field { is_static: false, receiver: Some(receiver), .. } if matches!(&receiver.kind, SemanticExpressionKind::Local { id: receiver_id, .. } if *receiver_id == id)) =>
            {
                effects.visit(Some(value), id);
                if let SemanticExpressionKind::Field { key, .. } = &target.kind {
                    effects.field_write = Some(key.name.to_string());
                }
            }
            SemanticStatementKind::Assign { target, value } => {
                effects.partial_write = Self::root(target, id);
                effects.visit(Some(target), id);
                effects.visit(Some(value), id);
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    effects.argument(Some(argument), id);
                }
            }
            _ => {
                for root in CoreWalk::roots(statement) {
                    effects.visit(Some(&root), id);
                }
            }
        }
        effects
    }

    /// 写目标 `v.f.….g` 的最外层字段 f（不以 v 起头为 null）。
    fn root(target: &SemanticExpression, id: i32) -> Option<String> {
        let mut current = target;
        while let SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            key,
        } = &current.kind
        {
            if matches!(&receiver.kind, SemanticExpressionKind::Local { id: receiver_id, .. } if *receiver_id == id)
            {
                return Some(key.name.to_string());
            }
            current = receiver;
        }
        None
    }

    fn visit(&mut self, expression: Option<&SemanticExpression>, id: i32) {
        let Some(expression) = expression else {
            return;
        };
        match &expression.kind {
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                key,
            } if matches!(&receiver.kind, SemanticExpressionKind::Local { id: receiver_id, .. } if *receiver_id == id) =>
            {
                self.reads.insert(key.name.to_string());
            }
            SemanticExpressionKind::Local { id: local_id, .. } => {
                self.whole_read |= *local_id == id;
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "&" | "ref" | "out")
                    && matches!(&operand.kind, SemanticExpressionKind::Local { id: taken_id, .. } if *taken_id == id) =>
            {
                self.opaque = true;
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                structure_return,
                inlined_accessor,
                ..
            } => {
                if let Some(receiver_node) = receiver
                    && matches!(&receiver_node.kind, SemanticExpressionKind::Local { id: self_id, .. } if *self_id == id)
                {
                    // 内联 getter 只读；别的实例方法可能改写值类型的 this。
                    self.whole_read = true;
                    self.opaque |= *inlined_accessor != InlinedAccessorKind::Getter;
                } else {
                    self.visit(receiver.as_deref(), id);
                }

                for (index, argument) in arguments.iter().enumerate() {
                    if matches!(&argument.kind, SemanticExpressionKind::Local { id: passed_id, .. } if *passed_id == id)
                    {
                        let declared =
                            if !parameter_types.is_empty() && index < parameter_types.len() {
                                Some(&parameter_types[index])
                            } else {
                                None
                            };
                        self.pass(declared);
                    } else {
                        self.visit(Some(argument), id);
                    }
                }

                self.argument(structure_return.as_deref(), id);
            }
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                for child in CoreWalk::children(expression) {
                    self.argument(Some(&child), id);
                }
            }
            SemanticExpressionKind::Lambda { .. } => {
                let wrapped = Arc::new(expression.clone());
                self.opaque |= CoreWalk::all(Some(&wrapped)).iter().any(|item| {
                    matches!(&item.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
                });
            }
            _ => {
                for child in CoreWalk::children(expression) {
                    self.visit(Some(&child), id);
                }
            }
        }
    }

    /// 实参位上直接是 v：按声明的传法定读写；声明不明一律看不清。
    fn pass(&mut self, declared: Option<&TypeConstraint>) {
        match declared {
            Some(TypeConstraint::ManagedByRef {
                direction: ByRefDirection::Out,
                ..
            }) => {
                self.whole_write = true;
            }
            Some(TypeConstraint::ManagedByRef {
                direction: ByRefDirection::In,
                ..
            }) => {
                self.whole_read = true;
            }
            Some(TypeConstraint::ManagedByRef { .. })
            | None
            | Some(TypeConstraint::Unknown { .. }) => {
                self.opaque = true;
            }
            Some(_) => {
                self.whole_read = true;
            }
        }
    }

    /// 内建 / sret 槽的实参：直接是 v 时可能被写进去，看不清；否则照常找读。
    fn argument(&mut self, argument: Option<&SemanticExpression>, id: i32) {
        if let Some(argument) = argument
            && matches!(&argument.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
        {
            self.opaque = true;
            return;
        }
        self.visit(argument, id);
    }
}
