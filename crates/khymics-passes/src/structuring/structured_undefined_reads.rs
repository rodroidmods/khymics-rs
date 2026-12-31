//! Port of `Khymics.Decompiler/Structuring/StructuredUndefinedReads.cs` (205 lines):
//! 结构化体里「读的时候沿哪条路走到这里都还没有写过」的局部读，按局部计数。
//!
//! NOTE(port): C# `LocalScopeNormalizer.WrittenLocals` 尚未在 Rust 侧落地文件，
//! 这里按其 C# 原文内联等价面 `written_locals`（`CSharpSymbolNames.DefinedLocals`
//! 的直接赋值 / out 实参 / 头定义收集 + `SemanticDefUse.PossiblyDefined`）
//! 与 `Headers` 枚举逐字移植；其中 `NestedLambdaBodies.Of` 按 C# 口径取
//! `Lambda.StructuredBody`（有结构化体时走 `StructuredExpressionWalk::all`，
//! 否则走 `BodyStatements`）。
//! NOTE(port): C# `Dictionary<int, int>` 返回面收为 `IndexMap<i32, i32>`
//! （与 `control_flow_structurer.rs` 既有桩 `structured_undefined_reads_count`
//! 的返回面一致），键序为计数插入序。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    ByRefDirection, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use crate::semantics::semantic_def_use::SemanticDefUse;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_expression_walk::StructuredExpressionWalk;

/// C# `StructuredUndefinedReads`（internal static）。
pub struct StructuredUndefinedReads;

impl StructuredUndefinedReads {
    /// C# `Count(body) -> Dictionary<int, int>`。
    pub fn count(body: &StructuredStatement) -> IndexMap<i32, i32> {
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        let everywhere = Self::written_locals(body);
        let mut written: HashSet<i32> = if Self::has_goto(body) {
            everywhere.iter().copied().collect()
        } else {
            HashSet::new()
        };
        Self::walk(body, &mut written, &everywhere, &mut counts);
        counts
    }

    fn has_goto(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Goto { .. } | StructuredStatement::GotoCase { .. } => true,
            StructuredStatement::Block { statements, .. } => statements.iter().any(Self::has_goto),
            _ => StructuredBlocks::child_refs(statement)
                .iter()
                .any(|child| Self::has_goto(child)),
        }
    }

    fn writes(statement: &StructuredStatement) -> HashSet<i32> {
        if matches!(statement, StructuredStatement::Block { .. }) {
            Self::written_locals(statement)
        } else {
            let wrapped = StructuredStatement::Block {
                statements: Arc::from(vec![statement.clone()]),
                evidence: statement.evidence().clone(),
            };
            Self::written_locals(&wrapped)
        }
    }

    fn note(
        reads: impl IntoIterator<Item = i32>,
        written: &HashSet<i32>,
        counts: &mut IndexMap<i32, i32>,
    ) {
        for id in reads {
            if !written.contains(&id) {
                *counts.entry(id).or_insert(0) += 1;
            }
        }
    }

    /// lambda 体里出现的局部：体以后才跑，按整个体里有没有写过算。
    fn deferred(evaluated: &[Arc<SemanticExpression>]) -> Vec<i32> {
        let mut seen: IndexSet<i32> = IndexSet::new();
        for lambda in evaluated
            .iter()
            .filter(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
        {
            // C#：有结构化体走 `StructuredExpressionWalk.All(structured)`，否则
            // 走 `BodyStatements`。
            if let SemanticExpressionKind::Lambda {
                structured_body: Some(structured),
                ..
            } = &lambda.kind
            {
                for node in StructuredExpressionWalk::all(structured) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        seen.insert(*id);
                    }
                }
            } else {
                for statement in lambda.body_statements() {
                    for node in SemanticExpressionWalk::all_statement(statement) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            seen.insert(*id);
                        }
                    }
                }
            }
        }

        seen.into_iter().collect()
    }

    fn header(
        expression: &Arc<SemanticExpression>,
        written: &mut HashSet<i32>,
        everywhere: &HashSet<i32>,
        counts: &mut IndexMap<i32, i32>,
    ) {
        let (reads, defined) = SemanticDefUse::effect_header(expression);
        Self::note(reads, written, counts);
        Self::note(
            Self::deferred(&SemanticExpressionWalk::evaluated(Some(expression))),
            everywhere,
            counts,
        );
        written.extend(defined);
    }

    fn leaf(
        statement: &SemanticStatement,
        written: &mut HashSet<i32>,
        everywhere: &HashSet<i32>,
        counts: &mut IndexMap<i32, i32>,
    ) {
        let (reads, _) = SemanticDefUse::effect_statement(statement);
        Self::note(reads, written, counts);
        Self::note(
            Self::deferred(&SemanticExpressionWalk::evaluated_statement(statement)),
            everywhere,
            counts,
        );
        let wrapper = StructuredStatement::Semantic {
            statement: statement.clone(),
            evidence: statement.evidence.clone(),
        };
        written.extend(Self::writes(&wrapper));
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(
        statement: &StructuredStatement,
        written: &mut HashSet<i32>,
        everywhere: &HashSet<i32>,
        counts: &mut IndexMap<i32, i32>,
    ) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                Self::leaf(statement, written, everywhere, counts);
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::walk(child, written, everywhere, counts);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::header(condition, written, everywhere, counts);
                let mut then_written = written.clone();
                Self::walk(then, &mut then_written, everywhere, counts);
                if let Some(otherwise) = otherwise {
                    Self::walk(otherwise, written, everywhere, counts);
                }

                written.extend(then_written);
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                written.extend(Self::writes(statement));
                Self::header(condition, written, everywhere, counts);
                Self::walk(body, written, everywhere, counts);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                written.extend(Self::writes(statement));
                Self::walk(body, written, everywhere, counts);
                Self::header(condition, written, everywhere, counts);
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
                Self::leaf(initializer, written, everywhere, counts);
                if !extra_initializers.is_empty() {
                    for extra_init in extra_initializers.iter() {
                        Self::leaf(extra_init, written, everywhere, counts);
                    }
                }

                written.extend(Self::writes(statement));
                Self::header(condition, written, everywhere, counts);
                Self::walk(body, written, everywhere, counts);
                Self::leaf(iterator, written, everywhere, counts);
                if !extra_iterators.is_empty() {
                    for extra_iter in extra_iterators.iter() {
                        Self::leaf(extra_iter, written, everywhere, counts);
                    }
                }
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                Self::header(collection, written, everywhere, counts);
                written.extend(Self::writes(statement));
                Self::walk(body, written, everywhere, counts);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                Self::header(initializer, written, everywhere, counts);
                if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                    written.insert(*id);
                }
                Self::walk(body, written, everywhere, counts);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::header(selector, written, everywhere, counts);
                let mut reached = written.clone();
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = item else {
                        continue;
                    };
                    for matched in matches.iter() {
                        Self::header(&Arc::new(matched.clone()), &mut reached, everywhere, counts);
                    }

                    Self::walk(body, &mut reached, everywhere, counts);
                }

                Self::walk(default, &mut reached, everywhere, counts);
                written.extend(reached);
            }
            StructuredStatement::Try { body, .. } => {
                let body_writes = Self::writes(body.as_ref());
                let mut after_body = written.clone();
                Self::walk(body, &mut after_body, everywhere, counts);

                let mut merged = after_body.clone();
                for clause in statement.try_all_catches().iter() {
                    let mut handler = written.clone();
                    handler.extend(body_writes.iter().copied());
                    if let Some(caught) = &clause.exception
                        && let SemanticExpressionKind::Local { id, .. } = &caught.kind
                    {
                        handler.insert(*id);
                    }

                    if let Some(filter) = &clause.filter {
                        Self::header(filter, &mut handler, everywhere, counts);
                    }

                    Self::walk(&clause.body, &mut handler, everywhere, counts);
                    merged.extend(handler);
                }

                if let Some(finally_block) = statement.try_effective_finally() {
                    let mut fin = merged.clone();
                    fin.extend(body_writes.iter().copied());
                    Self::walk(&finally_block, &mut fin, everywhere, counts);
                    merged.extend(fin);
                }

                written.extend(merged);
            }
            _ => {}
        }
    }

    // ------------------------------------------------------------------
    // NOTE(port): `LocalScopeNormalizer.WrittenLocals(Block)` 的内联等价面
    // （该文件未落地，见文件头 NOTE）。口径同 C# 原文：
    // `CSharpSymbolNames.DefinedLocals(body)` ∪
    // `SemanticDefUse.PossiblyDefined(Semantics(body), Headers(body))`。

    fn written_locals(body: &StructuredStatement) -> HashSet<i32> {
        let mut written = Self::defined_locals(body);
        let semantics = StructuredExpressionWalk::semantics(body);
        let headers = Self::headers(body);
        let defined = SemanticDefUse::possibly_defined(semantics.iter(), headers.iter());
        written.extend(defined);
        written
    }

    fn local_id(expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    /// C# `CSharpSymbolNames.DefinedLocals`（经 `CollectDefinitions`）。
    fn defined_locals(body: &StructuredStatement) -> HashSet<i32> {
        let mut result: HashSet<i32> = HashSet::new();
        Self::collect_definitions(body, &mut result);
        result
    }

    fn collect_definitions(statement: &StructuredStatement, result: &mut HashSet<i32>) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                Self::collect_from_statement(statement, result);
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_definitions(child, result);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::collect_from_header(condition, result);
                Self::collect_definitions(then, result);
                if let Some(otherwise) = otherwise {
                    Self::collect_definitions(otherwise, result);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            }
            | StructuredStatement::DoWhile {
                condition, body, ..
            } => {
                Self::collect_from_header(condition, result);
                Self::collect_definitions(body, result);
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
                Self::collect_from_statement(initializer, result);
                if !extra_initializers.is_empty() {
                    for extra in extra_initializers.iter() {
                        Self::collect_from_statement(extra, result);
                    }
                }

                Self::collect_from_header(condition, result);
                Self::collect_from_statement(iterator, result);
                if !extra_iterators.is_empty() {
                    for extra in extra_iterators.iter() {
                        Self::collect_from_statement(extra, result);
                    }
                }

                Self::collect_definitions(body, result);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                // foreach 的循环变量由语句自己定义。
                if let Some(element) = item
                    && let Some(id) = Self::local_id(element.as_ref())
                {
                    result.insert(id);
                }

                Self::collect_from_header(collection, result);
                Self::collect_definitions(body, result);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                // using 的资源局部由语句自己定义。
                if let Some(id) = Self::local_id(resource.as_ref()) {
                    result.insert(id);
                }

                Self::collect_from_header(initializer, result);
                Self::collect_definitions(body, result);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::collect_from_header(selector, result);
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        Self::collect_definitions(body, result);
                    }
                }

                Self::collect_definitions(default, result);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catches,
                finally,
                ..
            } => {
                if let Some(caught) = exception
                    && let Some(id) = Self::local_id(caught.as_ref())
                {
                    result.insert(id);
                }

                Self::collect_definitions(body, result);
                Self::collect_definitions(handler, result);
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        if let Some(clause_caught) = &clause.exception
                            && let Some(id) = Self::local_id(clause_caught.as_ref())
                        {
                            result.insert(id);
                        }

                        if let Some(filter) = &clause.filter {
                            Self::collect_from_header(filter, result);
                        }

                        Self::collect_definitions(&clause.body, result);
                    }
                }

                if let Some(fin) = finally {
                    Self::collect_definitions(fin.as_ref(), result);
                }
            }
            _ => {}
        }
    }

    /// 语句头上的式子（条件、集合、选择子）：out 实参，和式子里 lambda 体的赋值。
    /// 对应 C# `CSharpSymbolNames.CollectFromHeader`：`CollectOutLocals` 之后对
    /// `NestedLambdaBodies.Of(expression)` 的每个结构化体递归 `CollectDefinitions`。
    fn collect_from_header(expression: &Arc<SemanticExpression>, result: &mut HashSet<i32>) {
        Self::collect_out_locals_in(Some(expression), result);
        for item in SemanticExpressionWalk::all(Some(expression)) {
            if let SemanticExpressionKind::Lambda {
                structured_body: Some(structured),
                ..
            } = &item.kind
            {
                Self::collect_definitions(structured, result);
            }
        }
    }

    fn collect_from_statement(statement: &SemanticStatement, result: &mut HashSet<i32>) {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let Some(id) = Self::local_id(target.as_ref())
        {
            result.insert(id);
        }

        let all = SemanticExpressionWalk::all_statement(statement);
        for item in all.iter() {
            Self::collect_out_locals_of(item, result);
        }
        // C# `NestedLambdaBodies.Of(statement)`：语句里带结构化体的 lambda。
        for item in all.iter() {
            if let SemanticExpressionKind::Lambda {
                structured_body: Some(structured),
                ..
            } = &item.kind
            {
                Self::collect_definitions(structured, result);
            }
        }
    }

    /// C# `CollectOutLocals`：Call / NewObject 实参里形参类型是
    /// ManagedByRef 且方向不是 In 的同位局部实参。
    fn collect_out_locals_in(
        expression: Option<&Arc<SemanticExpression>>,
        result: &mut HashSet<i32>,
    ) {
        if let Some(expression) = expression {
            for item in SemanticExpressionWalk::all(Some(expression)).iter() {
                Self::collect_out_locals_of(item, result);
            }
        }
    }

    fn collect_out_locals_of(item: &Arc<SemanticExpression>, result: &mut HashSet<i32>) {
        let (args, param_types): (&[SemanticExpression], &[TypeConstraint]) = match &item.kind {
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => (arguments, parameter_types),
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => (arguments, parameter_types),
            _ => return,
        };
        if param_types.is_empty() || args.is_empty() {
            return;
        }

        let count = args.len().min(param_types.len());
        for index in 0..count {
            if let TypeConstraint::ManagedByRef { direction, .. } = &param_types[index]
                && *direction != ByRefDirection::In
                && let Some(id) = Self::local_id(&args[index])
            {
                result.insert(id);
            }
        }
    }

    /// C# `LocalScopeNormalizer.WrittenLocals` 里的静态 `Headers` 枚举。
    fn headers(statement: &StructuredStatement) -> Vec<Arc<SemanticExpression>> {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().flat_map(Self::headers).collect()
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                let mut output = vec![condition.clone()];
                output.extend(Self::headers(then));
                if let Some(otherwise) = otherwise {
                    output.extend(Self::headers(otherwise));
                }
                output
            }
            StructuredStatement::While {
                condition, body, ..
            }
            | StructuredStatement::DoWhile {
                condition, body, ..
            }
            | StructuredStatement::For {
                condition, body, ..
            } => {
                let mut output = vec![condition.clone()];
                output.extend(Self::headers(body));
                output
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                let mut output = vec![collection.clone()];
                output.extend(Self::headers(body));
                output
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                let mut output = vec![initializer.clone()];
                output.extend(Self::headers(body));
                output
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                let mut output = vec![selector.clone()];
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        output.extend(Self::headers(body));
                    }
                }
                output.extend(Self::headers(default));
                output
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                let mut output = Self::headers(body);
                output.extend(Self::headers(handler));
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        if let Some(filter) = &clause.filter {
                            output.push(filter.clone());
                        }
                        output.extend(Self::headers(&clause.body));
                    }
                }
                if let Some(fin) = finally {
                    output.extend(Self::headers(fin.as_ref()));
                }
                output
            }
            _ => Vec::new(),
        }
    }
}
