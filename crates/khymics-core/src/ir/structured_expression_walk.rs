//! Port of `Khymics.Decompiler/Structuring/StructuredExpressionWalk.cs`
//! (202 lines): 结构化树里每个语义表达式的先序遍历（语句、条件、选择子、
//! for 的初值 / 步进、foreach / using / catch 声明的局部）。

use std::sync::Arc;

use indexmap::IndexMap;

use super::semantic_expression_walk::SemanticExpressionWalk;
use super::semantic_ir::{SemanticExpression, SemanticExpressionKind, SemanticStatement};
use super::structured_ast::StructuredStatement;

/// C# `StructuredExpressionWalk`。
pub struct StructuredExpressionWalk;

impl StructuredExpressionWalk {
    /// C# `All`：整棵结构化树里全部语义表达式（先序，含 lambda 体展开）。
    pub fn all(statement: &StructuredStatement) -> Vec<Arc<SemanticExpression>> {
        let mut output = Vec::new();
        Self::collect_all(statement, &mut output);
        output
    }

    fn collect_all(statement: &StructuredStatement, output: &mut Vec<Arc<SemanticExpression>>) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                output.extend(SemanticExpressionWalk::all_statement(statement));
            }
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    Self::collect_all(item, output);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                output.extend(SemanticExpressionWalk::all(Some(condition)));
                Self::collect_all(then, output);
                if let Some(otherwise) = otherwise {
                    Self::collect_all(otherwise, output);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                output.extend(SemanticExpressionWalk::all(Some(condition)));
                Self::collect_all(body, output);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::collect_all(body, output);
                output.extend(SemanticExpressionWalk::all(Some(condition)));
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
                output.extend(SemanticExpressionWalk::all_statement(initializer));
                for extra in extra_initializers.iter() {
                    output.extend(SemanticExpressionWalk::all_statement(extra));
                }
                output.extend(SemanticExpressionWalk::all(Some(condition)));
                output.extend(SemanticExpressionWalk::all_statement(iterator));
                for extra in extra_iterators.iter() {
                    output.extend(SemanticExpressionWalk::all_statement(extra));
                }
                Self::collect_all(body, output);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                output.extend(SemanticExpressionWalk::all(item.as_ref()));
                output.extend(SemanticExpressionWalk::all(Some(collection)));
                Self::collect_all(body, output);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                output.extend(SemanticExpressionWalk::all(Some(resource)));
                output.extend(SemanticExpressionWalk::all(Some(initializer)));
                Self::collect_all(body, output);
            }
            StructuredStatement::GotoCase { case_value, .. } => {
                output.extend(SemanticExpressionWalk::all(case_value.as_ref()));
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                output.extend(SemanticExpressionWalk::all(Some(selector)));
                for case in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = case else {
                        continue;
                    };
                    for matched in matches.iter() {
                        output.extend(SemanticExpressionWalk::all(Some(&Arc::new(
                            matched.clone(),
                        ))));
                    }
                    Self::collect_all(body, output);
                }
                Self::collect_all(default, output);
            }
            StructuredStatement::Try { .. } => {
                let StructuredStatement::Try { body, .. } = statement else {
                    unreachable!("matched Try above")
                };
                Self::collect_all(body, output);
                for clause in statement.try_all_catches().iter() {
                    output.extend(SemanticExpressionWalk::all(clause.exception.as_ref()));
                    if let Some(filter) = &clause.filter {
                        output.extend(SemanticExpressionWalk::all(Some(filter)));
                    }
                    Self::collect_all(&clause.body, output);
                }
                if let Some(finally_block) = statement.try_effective_finally() {
                    Self::collect_all(&finally_block, output);
                }
            }
            _ => {}
        }
    }

    /// Allocation-free pre-order traversal that stops at the first expression
    /// where `predicate` returns true (same coverage as `for_each`).
    pub fn any_expression(
        statement: &StructuredStatement,
        predicate: &mut impl FnMut(&SemanticExpression) -> bool,
    ) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                SemanticExpressionWalk::any_statement(statement, predicate)
            }
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::any_expression(item, predicate)),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                SemanticExpressionWalk::any(Some(condition), predicate)
                    || Self::any_expression(then, predicate)
                    || otherwise
                        .as_deref()
                        .is_some_and(|otherwise| Self::any_expression(otherwise, predicate))
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                SemanticExpressionWalk::any(Some(condition), predicate)
                    || Self::any_expression(body, predicate)
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::any_expression(body, predicate)
                    || SemanticExpressionWalk::any(Some(condition), predicate)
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
                SemanticExpressionWalk::any_statement(initializer, predicate)
                    || extra_initializers
                        .iter()
                        .any(|extra| SemanticExpressionWalk::any_statement(extra, predicate))
                    || SemanticExpressionWalk::any(Some(condition), predicate)
                    || SemanticExpressionWalk::any_statement(iterator, predicate)
                    || extra_iterators
                        .iter()
                        .any(|extra| SemanticExpressionWalk::any_statement(extra, predicate))
                    || Self::any_expression(body, predicate)
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                item.as_ref()
                    .is_some_and(|item| SemanticExpressionWalk::any(Some(item), predicate))
                    || SemanticExpressionWalk::any(Some(collection), predicate)
                    || Self::any_expression(body, predicate)
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                SemanticExpressionWalk::any(Some(resource), predicate)
                    || SemanticExpressionWalk::any(Some(initializer), predicate)
                    || Self::any_expression(body, predicate)
            }
            StructuredStatement::GotoCase { case_value, .. } => case_value
                .as_ref()
                .is_some_and(|value| SemanticExpressionWalk::any(Some(value), predicate)),
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                SemanticExpressionWalk::any(Some(selector), predicate)
                    || cases.iter().any(|case| match case {
                        StructuredStatement::SwitchCase { matches, body, .. } => {
                            matches.iter().any(|matched| {
                                SemanticExpressionWalk::any_ref(matched, predicate)
                            }) || Self::any_expression(body, predicate)
                        }
                        other => Self::any_expression(other, predicate),
                    })
                    || Self::any_expression(default, predicate)
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catch_type: _,
                is_finally,
                catches,
                finally,
                ..
            } => {
                if Self::any_expression(body, predicate) {
                    return true;
                }
                if catches.is_empty() {
                    if !*is_finally
                        && (exception
                            .as_ref()
                            .is_some_and(|e| SemanticExpressionWalk::any(Some(e), predicate))
                            || Self::any_expression(handler, predicate))
                    {
                        return true;
                    }
                } else if catches.iter().any(|clause| {
                    clause
                        .exception
                        .as_ref()
                        .is_some_and(|e| SemanticExpressionWalk::any(Some(e), predicate))
                        || clause
                            .filter
                            .as_ref()
                            .is_some_and(|f| SemanticExpressionWalk::any(Some(f), predicate))
                        || Self::any_expression(&clause.body, predicate)
                }) {
                    return true;
                }
                if let Some(finally) = finally {
                    Self::any_expression(finally, predicate)
                } else {
                    *is_finally && Self::any_expression(handler, predicate)
                }
            }
            _ => false,
        }
    }

    /// Allocation-free pre-order traversal of every semantic expression in the
    /// structured tree (same order as `all`).
    pub fn for_each(statement: &StructuredStatement, visit: &mut impl FnMut(&SemanticExpression)) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                SemanticExpressionWalk::for_each_statement(statement, visit);
            }
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    Self::for_each(item, visit);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                SemanticExpressionWalk::for_each(Some(condition), visit);
                Self::for_each(then, visit);
                if let Some(otherwise) = otherwise {
                    Self::for_each(otherwise, visit);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                SemanticExpressionWalk::for_each(Some(condition), visit);
                Self::for_each(body, visit);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::for_each(body, visit);
                SemanticExpressionWalk::for_each(Some(condition), visit);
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
                SemanticExpressionWalk::for_each_statement(initializer, visit);
                for extra in extra_initializers.iter() {
                    SemanticExpressionWalk::for_each_statement(extra, visit);
                }
                SemanticExpressionWalk::for_each(Some(condition), visit);
                SemanticExpressionWalk::for_each_statement(iterator, visit);
                for extra in extra_iterators.iter() {
                    SemanticExpressionWalk::for_each_statement(extra, visit);
                }
                Self::for_each(body, visit);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                if let Some(item) = item {
                    SemanticExpressionWalk::for_each(Some(item), visit);
                }
                SemanticExpressionWalk::for_each(Some(collection), visit);
                Self::for_each(body, visit);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                SemanticExpressionWalk::for_each(Some(resource), visit);
                SemanticExpressionWalk::for_each(Some(initializer), visit);
                Self::for_each(body, visit);
            }
            StructuredStatement::GotoCase { case_value, .. } => {
                if let Some(case_value) = case_value {
                    SemanticExpressionWalk::for_each(Some(case_value), visit);
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                SemanticExpressionWalk::for_each(Some(selector), visit);
                for case in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = case else {
                        continue;
                    };
                    for matched in matches.iter() {
                        SemanticExpressionWalk::for_each_ref(matched, visit);
                    }
                    Self::for_each(body, visit);
                }
                Self::for_each(default, visit);
            }
            StructuredStatement::Try { .. } => {
                let StructuredStatement::Try { body, .. } = statement else {
                    unreachable!("matched Try above")
                };
                Self::for_each(body, visit);
                for clause in statement.try_all_catches().iter() {
                    if let Some(exception) = &clause.exception {
                        SemanticExpressionWalk::for_each(Some(exception), visit);
                    }
                    if let Some(filter) = &clause.filter {
                        SemanticExpressionWalk::for_each(Some(filter), visit);
                    }
                    Self::for_each(&clause.body, visit);
                }
                if let Some(finally_block) = statement.try_effective_finally() {
                    Self::for_each(&finally_block, visit);
                }
            }
            _ => {}
        }
    }

    /// C# `DirectRoots`：结构化树直接持有的语义表达式根（不展开每个根的子表达式）。
    pub fn direct_roots(statement: &StructuredStatement) -> Vec<Arc<SemanticExpression>> {
        let mut output = Vec::new();
        Self::collect_direct_roots(statement, &mut output);
        output
    }

    fn collect_direct_roots(
        statement: &StructuredStatement,
        output: &mut Vec<Arc<SemanticExpression>>,
    ) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                output.extend(SemanticExpressionWalk::roots(statement));
            }
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    Self::collect_direct_roots(item, output);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                output.push(condition.clone());
                Self::collect_direct_roots(then, output);
                if let Some(otherwise) = otherwise {
                    Self::collect_direct_roots(otherwise, output);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                output.push(condition.clone());
                Self::collect_direct_roots(body, output);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::collect_direct_roots(body, output);
                output.push(condition.clone());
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
                output.extend(SemanticExpressionWalk::roots(initializer));
                for extra in extra_initializers.iter() {
                    output.extend(SemanticExpressionWalk::roots(extra));
                }
                output.push(condition.clone());
                output.extend(SemanticExpressionWalk::roots(iterator));
                for extra in extra_iterators.iter() {
                    output.extend(SemanticExpressionWalk::roots(extra));
                }
                Self::collect_direct_roots(body, output);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                if let Some(item) = item {
                    output.push(item.clone());
                }
                output.push(collection.clone());
                Self::collect_direct_roots(body, output);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                output.push(resource.clone());
                output.push(initializer.clone());
                Self::collect_direct_roots(body, output);
            }
            StructuredStatement::GotoCase { case_value, .. } => {
                if let Some(label) = case_value {
                    output.push(label.clone());
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                output.push(selector.clone());
                for case in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = case else {
                        continue;
                    };
                    for matched in matches.iter() {
                        output.push(Arc::new(matched.clone()));
                    }
                    Self::collect_direct_roots(body, output);
                }
                Self::collect_direct_roots(default, output);
            }
            StructuredStatement::Try { body, .. } => {
                Self::collect_direct_roots(body, output);
                for clause in statement.try_all_catches().iter() {
                    if let Some(exception) = &clause.exception {
                        output.push(exception.clone());
                    }
                    if let Some(filter) = &clause.filter {
                        output.push(filter.clone());
                    }
                    Self::collect_direct_roots(&clause.body, output);
                }
                if let Some(finally_block) = statement.try_effective_finally() {
                    Self::collect_direct_roots(&finally_block, output);
                }
            }
            _ => {}
        }
    }

    /// C# `Evaluated`：和 `All` 一样，只是不进 lambda 的体。
    pub fn evaluated(statement: &StructuredStatement) -> Vec<Arc<SemanticExpression>> {
        let mut output = Vec::new();
        Self::collect_evaluated(statement, &mut output);
        output
    }

    fn collect_evaluated(
        statement: &StructuredStatement,
        output: &mut Vec<Arc<SemanticExpression>>,
    ) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                output.extend(SemanticExpressionWalk::evaluated_statement(statement));
            }
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    Self::collect_evaluated(item, output);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                output.extend(SemanticExpressionWalk::evaluated(Some(condition)));
                Self::collect_evaluated(then, output);
                if let Some(otherwise) = otherwise {
                    Self::collect_evaluated(otherwise, output);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                output.extend(SemanticExpressionWalk::evaluated(Some(condition)));
                Self::collect_evaluated(body, output);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::collect_evaluated(body, output);
                output.extend(SemanticExpressionWalk::evaluated(Some(condition)));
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
                output.extend(SemanticExpressionWalk::evaluated_statement(initializer));
                for extra in extra_initializers.iter() {
                    output.extend(SemanticExpressionWalk::evaluated_statement(extra));
                }
                output.extend(SemanticExpressionWalk::evaluated(Some(condition)));
                output.extend(SemanticExpressionWalk::evaluated_statement(iterator));
                for extra in extra_iterators.iter() {
                    output.extend(SemanticExpressionWalk::evaluated_statement(extra));
                }
                Self::collect_evaluated(body, output);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                output.extend(SemanticExpressionWalk::evaluated(item.as_ref()));
                output.extend(SemanticExpressionWalk::evaluated(Some(collection)));
                Self::collect_evaluated(body, output);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                output.extend(SemanticExpressionWalk::evaluated(Some(resource)));
                output.extend(SemanticExpressionWalk::evaluated(Some(initializer)));
                Self::collect_evaluated(body, output);
            }
            StructuredStatement::GotoCase { case_value, .. } => {
                output.extend(SemanticExpressionWalk::evaluated(case_value.as_ref()));
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                output.extend(SemanticExpressionWalk::evaluated(Some(selector)));
                for case in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = case else {
                        continue;
                    };
                    for matched in matches.iter() {
                        output.extend(SemanticExpressionWalk::evaluated(Some(&Arc::new(
                            matched.clone(),
                        ))));
                    }
                    Self::collect_evaluated(body, output);
                }
                Self::collect_evaluated(default, output);
            }
            StructuredStatement::Try { body, .. } => {
                Self::collect_evaluated(body, output);
                for clause in statement.try_all_catches().iter() {
                    output.extend(SemanticExpressionWalk::evaluated(clause.exception.as_ref()));
                    if let Some(filter) = &clause.filter {
                        output.extend(SemanticExpressionWalk::evaluated(Some(filter)));
                    }
                    Self::collect_evaluated(&clause.body, output);
                }
                if let Some(finally_block) = statement.try_effective_finally() {
                    Self::collect_evaluated(&finally_block, output);
                }
            }
            _ => {}
        }
    }

    /// C# `Semantics`：结构化树里的每一句语义语句（含 for 的初值和步进）。
    pub fn semantics(statement: &StructuredStatement) -> Vec<SemanticStatement> {
        let mut output = Vec::new();
        Self::collect_semantics(statement, &mut output);
        output
    }

    fn collect_semantics(statement: &StructuredStatement, output: &mut Vec<SemanticStatement>) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                output.push(statement.clone());
            }
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    Self::collect_semantics(item, output);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_semantics(then, output);
                if let Some(otherwise) = otherwise {
                    Self::collect_semantics(otherwise, output);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => {
                Self::collect_semantics(body, output);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                output.push(initializer.clone());
                output.extend(extra_initializers.iter().cloned());
                output.push(iterator.clone());
                output.extend(extra_iterators.iter().cloned());
                Self::collect_semantics(body, output);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for case in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        continue;
                    };
                    Self::collect_semantics(body, output);
                }
                Self::collect_semantics(default, output);
            }
            StructuredStatement::Try { body, .. } => {
                Self::collect_semantics(body, output);
                for clause in statement.try_all_catches().iter() {
                    Self::collect_semantics(&clause.body, output);
                }
                if let Some(finally_block) = statement.try_effective_finally() {
                    Self::collect_semantics(&finally_block, output);
                }
            }
            _ => {}
        }
    }

    /// C# `CountLocals`：每个局部编号在整树里出现的次数（读写都算）。
    pub fn count_locals(statement: &StructuredStatement) -> IndexMap<i32, i32> {
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        Self::for_each(statement, &mut |expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                *counts.entry(*id).or_insert(0) += 1;
            }
        });
        counts
    }
}
