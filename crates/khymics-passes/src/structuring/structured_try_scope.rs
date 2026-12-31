//! Port of `Khymics.Decompiler/Structuring/StructuredTryScope.cs` (290 lines):
//! 把标签体抄 / 搬到 goto 处的那些整理趟共用的一条语义约束：goto 若在某个 try 体里、标签不在，
//! 抄过去的代码就进了 try。里面有会抛的东西时，它抛出的异常原来不归那个 catch 管，抄进去就会被接住——行为变了
//! （Newtonsoft PopulateList 循环之后的 `OnDeserialized(…); return list;` 曾被抄进 try 里 `tokenType == EndArray` 那一臂）。
//! catch 体、finally 体里抛出照常往外传，不算。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatement,
    SemanticStatementKind,
};

use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_expression_walk::StructuredExpressionWalk;

/// C# `StructuredTryScope`（internal static）。
pub struct StructuredTryScope;

impl StructuredTryScope {
    /// 某处 `goto label` 比标签多套着 try/catch、try/finally、using 或 foreach 体：
    /// - 若多套着 finally/using/foreach 清理边界：绝不可把任何语句（哪怕不抛异常的 `return this.field;` 或赋值）
    ///   搬进去，否则会在 `finally`/`Dispose` 执行之前就提前求值或写入；
    /// - 若仅多套着 try/catch 边界：抄过去的代码可能抛异常时同样不可搬入。
    pub fn copy_enters_try(
        body: &StructuredStatement,
        label: &str,
        copied: &[StructuredStatement],
    ) -> bool {
        let label_depth = Self::depths(
            body,
            &|statement| {
                matches!(statement, StructuredStatement::Label { name, .. } if &**name == label)
            },
            ScopeDepth::default(),
        )
        .into_iter()
        .next();
        let Some(target_depth) = label_depth else {
            return false;
        };

        let mut enters_cleanup = false;
        let mut enters_catch = false;
        for goto_depth in Self::depths(
            body,
            &|statement| matches!(statement, StructuredStatement::Goto { target_label, .. } if &**target_label == label),
            ScopeDepth::default(),
        ) {
            let source_depth = goto_depth;

            if source_depth.cleanup > target_depth.cleanup {
                enters_cleanup = true;
            }

            if source_depth.catch > target_depth.catch {
                enters_catch = true;
            }
        }

        if enters_cleanup {
            // 若搬进 finally/using/foreach 清理区的片段含任何抛出、堆读写、调用、return、或写到任意清理块读写的局部，
            // 绝不可提前搬到清理动作之前执行；仅纯无副作用的局部赋值 + continue/break（不碰清理区局部）才等价。
            if copied
                .iter()
                .any(|item| Self::may_throw(item) || Self::has_cleanup_ordering_hazard(item))
            {
                return true;
            }

            let cleanup_locals = Self::collect_cleanup_locals(body);
            if copied
                .iter()
                .any(|item| Self::touches_any_local(item, &cleanup_locals))
            {
                return true;
            }

            return false;
        }

        enters_catch && copied.iter().any(Self::may_throw)
    }

    fn has_cleanup_ordering_hazard(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                SemanticStatementKind::Return { .. }
                | SemanticStatementKind::Throw { .. }
                | SemanticStatementKind::StoreIntrinsic { .. } => true,
                SemanticStatementKind::Assign { target, value } => {
                    !matches!(target.kind, SemanticExpressionKind::Local { .. })
                        || Self::has_heap_or_call_effect(value)
                }
                SemanticStatementKind::Expression { value } => Self::has_heap_or_call_effect(value),
                _ => true,
            },
            StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
            | StructuredStatement::Goto { .. }
            | StructuredStatement::GotoCase { .. }
            | StructuredStatement::Label { .. } => false,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::has_cleanup_ordering_hazard)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::has_heap_or_call_effect(condition)
                    || Self::has_cleanup_ordering_hazard(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::has_cleanup_ordering_hazard(otherwise))
            }
            _ => true,
        }
    }

    fn has_heap_or_call_effect(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Dereference { .. }
                | SemanticExpressionKind::AddressOf { .. }
                | SemanticExpressionKind::StackAlloc { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Lambda { .. } => true,
                SemanticExpressionKind::Unary { operator, .. } => matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ),
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    &**name != "Default" && !SemanticSubstitution::is_select(name)
                }
                _ => false,
            })
    }

    fn collect_cleanup_locals(root: &StructuredStatement) -> HashSet<i32> {
        let mut locals = HashSet::new();
        Self::visit_cleanup(root, &mut locals);
        locals
    }

    fn visit_cleanup(statement: &StructuredStatement, locals: &mut HashSet<i32>) {
        if let StructuredStatement::Block { statements, .. } = statement {
            for inner in statements.iter() {
                Self::visit_cleanup(inner, locals);
            }

            return;
        }

        match statement {
            StructuredStatement::Using { resource, .. } => {
                if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                    locals.insert(*id);
                }
            }
            StructuredStatement::ForEach {
                item, collection, ..
            } => {
                if let Some(item) = item
                    && let SemanticExpressionKind::Local { id, .. } = &item.kind
                {
                    locals.insert(*id);
                }

                for node in SemanticExpressionWalk::all(Some(collection)).iter() {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        locals.insert(*id);
                    }
                }
            }
            StructuredStatement::Try { .. } => {
                if let Some(fin) = effective_finally_ref(statement) {
                    for expr in StructuredExpressionWalk::all(fin).iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                            locals.insert(*id);
                        }
                    }
                }
            }
            _ => {}
        }

        for child in children_ref(statement) {
            Self::visit_cleanup(child, locals);
        }
    }

    fn touches_any_local(statement: &StructuredStatement, locals: &HashSet<i32>) -> bool {
        !locals.is_empty()
            && StructuredExpressionWalk::all(statement)
                .iter()
                .any(|local| {
                    matches!(&local.kind, SemanticExpressionKind::Local { id, .. } if locals.contains(id))
                })
    }

    /// 满足条件的每个语句外面套着几层 try/catch 与 try/finally/using/foreach 清理边界。
    fn depths(
        statement: &StructuredStatement,
        match_fn: &dyn Fn(&StructuredStatement) -> bool,
        depth: ScopeDepth,
    ) -> Vec<ScopeDepth> {
        let mut output = Vec::new();
        if match_fn(statement) {
            output.push(depth);
        }

        for (child, inner) in Self::children(statement, depth) {
            output.extend(Self::depths(child, match_fn, inner));
        }
        output
    }

    fn children<'a>(
        statement: &'a StructuredStatement,
        depth: ScopeDepth,
    ) -> Vec<(&'a StructuredStatement, ScopeDepth)> {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().map(|item| (item, depth)).collect()
            }
            StructuredStatement::Try {
                body,
                handler,
                is_finally,
                catches,
                finally,
                ..
            } => {
                let has_finally = *is_finally || finally.is_some();
                let has_catch = !*is_finally || !catches.is_empty();
                let body_depth = ScopeDepth {
                    catch: depth.catch + if has_catch { 1 } else { 0 },
                    cleanup: depth.cleanup + if has_finally { 1 } else { 0 },
                };
                let mut output = vec![(body.as_ref(), body_depth)];
                // 组合 try-catch-finally 中，catch 体同样受外层 finally 保护（离开 catch 前必执行 finally）。
                let catch_depth = ScopeDepth {
                    catch: depth.catch,
                    cleanup: depth.cleanup + if finally.is_some() { 1 } else { 0 },
                };
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        output.push((clause.body.as_ref(), catch_depth));
                    }

                    if let Some(multi_finally) = effective_finally_ref(statement) {
                        output.push((multi_finally, depth));
                    }
                } else {
                    output.push((
                        handler.as_ref(),
                        if *is_finally { depth } else { catch_depth },
                    ));
                    if let Some(finally_block) = finally
                        && !std::ptr::eq(finally_block.as_ref(), handler.as_ref())
                    {
                        output.push((finally_block.as_ref(), depth));
                    }
                }

                output
            }
            StructuredStatement::Using { body, .. } => vec![(
                body.as_ref(),
                ScopeDepth {
                    cleanup: depth.cleanup + 1,
                    ..depth
                },
            )],
            StructuredStatement::ForEach { body, .. } => vec![(
                body.as_ref(),
                ScopeDepth {
                    cleanup: depth.cleanup + 1,
                    ..depth
                },
            )],
            _ => children_ref(statement)
                .into_iter()
                .map(|nested| (nested, depth))
                .collect(),
        }
    }

    /// 调用、new、throw、解引用、stackalloc、除模、强转/拆箱/装箱/自增、await、数组访问、读写非 this 成员或触发 .cctor 的静态字段都可能抛。
    pub fn may_throw(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. }
                if matches!(statement.kind, SemanticStatementKind::Throw { .. }) =>
            {
                true
            }
            StructuredStatement::Semantic { statement, .. } => Self::may_throw_semantic(statement),
            StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
            | StructuredStatement::Goto { .. }
            | StructuredStatement::GotoCase { .. }
            | StructuredStatement::Label { .. } => false,
            StructuredStatement::Block { statements, .. } => statements.iter().any(Self::may_throw),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::may_throw_expression(condition)
                    || Self::may_throw(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::may_throw(otherwise))
            }
            StructuredStatement::While {
                condition, body, ..
            } => Self::may_throw_expression(condition) || Self::may_throw(body),
            StructuredStatement::DoWhile {
                body, condition, ..
            } => Self::may_throw(body) || Self::may_throw_expression(condition),
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                Self::may_throw_semantic(initializer)
                    || (!extra_initializers.is_empty()
                        && extra_initializers.iter().any(Self::may_throw_semantic))
                    || Self::may_throw_expression(condition)
                    || Self::may_throw_semantic(iterator)
                    || (!extra_iterators.is_empty()
                        && extra_iterators.iter().any(Self::may_throw_semantic))
                    || Self::may_throw(body)
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => Self::may_throw_expression(collection) || Self::may_throw(body),
            StructuredStatement::Using {
                initializer, body, ..
            } => Self::may_throw_expression(initializer) || Self::may_throw(body),
            StructuredStatement::Switch { selector, .. } => {
                Self::may_throw_expression(selector)
                    || StructuredBlocks::children(statement)
                        .iter()
                        .any(Self::may_throw)
            }
            StructuredStatement::Try { catches, .. } => {
                (!catches.is_empty()
                    && catches.iter().any(|clause| {
                        clause
                            .filter
                            .as_ref()
                            .is_some_and(|filter| Self::may_throw_expression(filter))
                    }))
                    || StructuredBlocks::children(statement)
                        .iter()
                        .any(Self::may_throw)
            }
            _ => StructuredBlocks::children(statement)
                .iter()
                .any(Self::may_throw),
        }
    }

    fn may_throw_semantic(statement: &SemanticStatement) -> bool {
        matches!(
            statement.kind,
            SemanticStatementKind::Throw { .. } | SemanticStatementKind::StoreIntrinsic { .. }
        ) || SemanticExpressionWalk::roots(statement)
            .iter()
            .any(|root| Self::may_throw_expression(root))
    }

    fn may_throw_expression(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Dereference { .. }
                | SemanticExpressionKind::StackAlloc { .. }
                | SemanticExpressionKind::Await { .. } => true,
                SemanticExpressionKind::Binary { operator, .. } => {
                    matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                }
                SemanticExpressionKind::Unary { operator, .. } => matches!(
                    operator.as_ref(),
                    "cast"
                        | "unbox"
                        | "box"
                        | "++"
                        | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ),
                SemanticExpressionKind::Field {
                    is_static: true, ..
                } => true,
                SemanticExpressionKind::Field {
                    receiver,
                    is_static: false,
                    ..
                } => !matches!(
                    receiver.as_ref().map(|receiver| &receiver.kind),
                    Some(&SemanticExpressionKind::Parameter { index: -1, .. })
                ),
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    &**name != "Default"
                        && !SemanticSubstitution::is_select(name)
                        && !name.starts_with("metadata.")
                        && !name.starts_with("typeof:")
                }
                _ => false,
            })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ScopeDepth {
    catch: i32,
    cleanup: i32,
}

/// C# `Try.EffectiveFinally`（`structured_ast.rs::try_effective_finally` 的按引用版，
/// 不克隆 finally 块；C# 的引用比较在引用版上才成立）。
fn effective_finally_ref(statement: &StructuredStatement) -> Option<&StructuredStatement> {
    let StructuredStatement::Try {
        handler,
        is_finally,
        finally,
        ..
    } = statement
    else {
        return None;
    };
    if let Some(finally_block) = finally {
        Some(finally_block.as_ref())
    } else if *is_finally {
        Some(handler.as_ref())
    } else {
        None
    }
}

/// `StructuredBlocks::children` 的按引用版（原版返回克隆值；这里只需引用与本地编号）。
fn children_ref<'a>(statement: &'a StructuredStatement) -> Vec<&'a StructuredStatement> {
    match statement {
        StructuredStatement::Block { .. } => vec![statement],
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut children = vec![then.as_ref()];
            if let Some(otherwise) = otherwise {
                children.push(otherwise.as_ref());
            }
            children
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![body.as_ref()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut children: Vec<&StructuredStatement> = cases
                .iter()
                .filter_map(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        return None;
                    };
                    Some(body.as_ref())
                })
                .collect();
            children.push(default.as_ref());
            children
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } => {
            let mut children = vec![body.as_ref()];
            if !catches.is_empty() {
                for clause in catches.iter() {
                    children.push(clause.body.as_ref());
                }
                if let Some(finally_block) = effective_finally_ref(statement) {
                    children.push(finally_block);
                }
                children
            } else {
                children.push(handler.as_ref());
                if let Some(finally_block) = finally
                    && !std::ptr::eq(finally_block.as_ref(), handler.as_ref())
                {
                    children.push(finally_block.as_ref());
                }
                children
            }
        }
        _ => Vec::new(),
    }
}
