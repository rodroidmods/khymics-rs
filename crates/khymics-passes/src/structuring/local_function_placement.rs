//! Port of `Khymics.Decompiler/Structuring/LocalFunctionPlacement.cs` (626 lines):
//! 局部函数声明的位置：所有调用点的最近公共块的末尾。
//!
//! 折叠时声明插在入口块开头，可 C# 按文本位置查局部：局部函数体里用到的外层局部，声明必须在它之前、在它所在块或外层块里
//! （在后面 CS0841，在兄弟块里 CS0103）。外层局部的首次赋值多在方法中段，局部函数留在开头就一定写不成源码。
//! 调用点的公共块盖得住每一处调用（局部函数的名字在整个所在块里都可见），放在块末尾时外层局部的声明都已经过去；
//! 声明到不了的由 `LocalScopeNormalizer::normalize_final` 按这个位置补（它把局部函数体里的出现记在声明处）。
//! 局部函数调局部函数时，被调者的使用点还包括调用者的位置。switch / dispatcher 的分支不放（往外到那条语句所在的块）。
//! 只搬声明语句本身，别的语句不动。
//!
//! `lambda.StructuredBody` 非空时走结构化语句流（`StructuredStatementStream`）加头部
//! 表达式（`HeaderExpressions`），否则走 `BodyStatements`（与 C# 一致）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatement, SemanticStatementKind,
};

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_blocks::StructuredBlocks;
use super::structured_expression_walk::StructuredExpressionWalk as TreeWalk;

/// C# `LocalFunctionCaptures` 记录（LocalFunctionPlacement.cs:8）：
/// `All` 是体里出现的全部局部，`Reads` 是读到的局部（按编号 → 出现处的局部表达式）。
#[derive(Clone, Debug)]
pub struct LocalFunctionCaptures {
    pub all: HashMap<i32, SemanticExpression>,
    pub reads: HashMap<i32, SemanticExpression>,
}

/// C# `Emit.CSharpStatementEmitter.LocalFunctionPrefix`（`local.function:`）。
const LOCAL_FUNCTION_PREFIX: &str = "local.function:";

/// C# `LocalFunctionPlacement`（internal static class）。
pub struct LocalFunctionPlacement;

impl LocalFunctionPlacement {
    /// C# `Apply(Block)`。
    pub fn apply(body: &StructuredStatement) -> StructuredStatement {
        let mut scan = Scan::new();
        scan.visit_block(body, -1, true);
        if scan.declarations.is_empty() {
            return body.clone();
        }
        let targets = scan.targets();
        let mut appended: HashMap<i32, Vec<StructuredStatement>> = HashMap::new();
        for (name, declaration) in &scan.declarations {
            let target = targets[name.as_str()];
            appended
                .entry(target)
                .or_default()
                .push(declaration.clone());
        }
        let mut next = 0;
        Self::rebuild(body, &mut next, &appended)
    }

    /// C# `IsDeclaration(statement, out name, out lambda)`：
    /// 局部函数声明语句 `<c>local.function:Name(lambda)</c>`。
    /// 返回 `(name, lambda)`（lambda 为出现处表达式的拥有值克隆）。
    pub fn is_declaration(statement: &StructuredStatement) -> Option<(String, SemanticExpression)> {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Expression { value },
                    ..
                },
            ..
        } = statement
        else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if arguments.len() == 1
            && matches!(arguments[0].kind, SemanticExpressionKind::Lambda { .. })
            && let Some(function_name) = name.strip_prefix(LOCAL_FUNCTION_PREFIX)
        {
            return Some((function_name.to_string(), arguments[0].clone()));
        }
        None
    }

    /// C# `Calls(expression)`：表达式里调到的局部函数名（含里层 lambda 体里的调用）。
    pub fn calls(expression: &SemanticExpression) -> Vec<String> {
        let root: Arc<SemanticExpression> = Arc::new(expression.clone());
        let mut result: Vec<String> = Vec::new();
        for item in CoreWalk::all(Some(&root)) {
            if let SemanticExpressionKind::Call {
                dispatch: CallDispatch::LocalFunction,
                display_name,
                ..
            } = &item.kind
            {
                result.push(display_name.to_string());
            }
        }
        result
    }

    /// C# `Captures(body)`：体里每个局部函数用到的局部：`All` 是体里出现的全部
    /// （声明处要在它们的作用域里），`Reads` 是读到的（除了直接赋值的目标都算读），
    /// 并上它调到的局部函数读到的——C# 要求每个调用点上这些局部都已明确赋值
    /// （只被写的不要求，调用可以在它的声明之前）。
    pub fn captures(body: &StructuredStatement) -> HashMap<String, LocalFunctionCaptures> {
        let mut lambdas: HashMap<String, SemanticExpression> = HashMap::new();
        for expression in TreeWalk::all(body) {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && arguments.len() == 1
                && matches!(arguments[0].kind, SemanticExpressionKind::Lambda { .. })
                && let Some(function_name) = name.strip_prefix(LOCAL_FUNCTION_PREFIX)
            {
                lambdas
                    .entry(function_name.to_string())
                    .or_insert_with(|| arguments[0].clone());
            }
        }

        let mut result: HashMap<String, LocalFunctionCaptures> = HashMap::new();
        if lambdas.is_empty() {
            return result;
        }

        let mut callees: HashMap<String, HashSet<String>> = HashMap::new();
        for (name, lambda) in &lambdas {
            let mut all: HashMap<i32, SemanticExpression> = HashMap::new();
            let mut reads: HashMap<i32, SemanticExpression> = HashMap::new();
            let mut calls_set: HashSet<String> = HashSet::new();
            // C#：`lambda.StructuredBody` 非空时走 `StructuredStatementStream(structuredBody)`，
            // 否则走 `BodyStatements`。
            let structured_body = match &lambda.kind {
                SemanticExpressionKind::Lambda {
                    structured_body: Some(structured),
                    ..
                } => Some(structured.as_ref()),
                _ => None,
            };
            let body_statements: Vec<SemanticStatement> = match structured_body {
                Some(structured) => LocalFunctionPlacement::structured_statement_stream(structured),
                None => lambda.body_statements().into_iter().cloned().collect(),
            };
            for statement in &body_statements {
                for expression in CoreWalk::all_statement(statement) {
                    match &expression.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            all.entry(*id).or_insert_with(|| (*expression).clone());
                        }
                        SemanticExpressionKind::Call {
                            dispatch: CallDispatch::LocalFunction,
                            display_name,
                            ..
                        } if display_name.as_ref() != name.as_str() => {
                            calls_set.insert(display_name.to_string());
                        }
                        _ => {}
                    }
                }
                let read_roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        vec![value.clone()]
                    }
                    _ => CoreWalk::roots(statement),
                };
                for root in &read_roots {
                    for expression in CoreWalk::all(Some(root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                            reads.entry(*id).or_insert_with(|| (*expression).clone());
                        }
                    }
                }
            }
            if let Some(structured) = structured_body {
                for header_expr in LocalFunctionPlacement::header_expressions(structured) {
                    for expression in CoreWalk::all(Some(&header_expr)) {
                        match &expression.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                all.entry(*id).or_insert_with(|| (*expression).clone());
                                reads.entry(*id).or_insert_with(|| (*expression).clone());
                            }
                            SemanticExpressionKind::Call {
                                dispatch: CallDispatch::LocalFunction,
                                display_name,
                                ..
                            } if display_name.as_ref() != name.as_str() => {
                                calls_set.insert(display_name.to_string());
                            }
                            _ => {}
                        }
                    }
                }
            }
            result.insert(name.clone(), LocalFunctionCaptures { all, reads });
            callees.insert(name.clone(), calls_set);
        }

        let mut changed = true;
        while changed {
            changed = false;
            for (name, calls) in &callees {
                for callee in calls {
                    let Some(inner) = result.get(callee) else {
                        continue;
                    };
                    let inner_reads: Vec<(i32, SemanticExpression)> = inner
                        .reads
                        .iter()
                        .map(|(id, local)| (*id, local.clone()))
                        .collect();
                    let target = result.get_mut(name).expect("自己刚登记");
                    for (id, local) in inner_reads {
                        if !target.reads.contains_key(&id) {
                            target.reads.insert(id, local);
                            changed = true;
                        }
                    }
                }
            }
        }

        result
    }

    /// C# `StructuredStatementStream(root)`。
    fn structured_statement_stream(root: &StructuredStatement) -> Vec<SemanticStatement> {
        let mut result: Vec<SemanticStatement> = Vec::new();
        Self::collect_stream(root, &mut result);
        result
    }

    fn collect_stream(root: &StructuredStatement, result: &mut Vec<SemanticStatement>) {
        match root {
            StructuredStatement::Block { statements, .. } => {
                for statement in statements.iter() {
                    Self::collect_stream(statement, result);
                }
            }
            StructuredStatement::Semantic { statement, .. } => {
                result.push(statement.clone());
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                result.push(initializer.clone());
                for extra in extra_initializers.iter() {
                    result.push(extra.clone());
                }
                result.push(iterator.clone());
                for extra in extra_iterators.iter() {
                    result.push(extra.clone());
                }
                Self::collect_stream(body, result);
            }
            _ => {
                for child in StructuredBlocks::children(root).iter() {
                    Self::collect_stream(child, result);
                }
            }
        }
    }

    /// C# `HeaderExpressions(root)`。
    fn header_expressions(root: &StructuredStatement) -> Vec<Arc<SemanticExpression>> {
        let mut result: Vec<Arc<SemanticExpression>> = Vec::new();
        Self::collect_headers(root, &mut result);
        result
    }

    fn collect_headers(root: &StructuredStatement, result: &mut Vec<Arc<SemanticExpression>>) {
        if let StructuredStatement::Block { statements, .. } = root {
            for statement in statements.iter() {
                Self::collect_headers(statement, result);
            }
            return;
        }
        match root {
            StructuredStatement::If { condition, .. } => result.push(condition.clone()),
            StructuredStatement::While { condition, .. } => result.push(condition.clone()),
            StructuredStatement::DoWhile { condition, .. } => result.push(condition.clone()),
            StructuredStatement::For { condition, .. } => result.push(condition.clone()),
            StructuredStatement::ForEach { collection, .. } => result.push(collection.clone()),
            StructuredStatement::Using { initializer, .. } => result.push(initializer.clone()),
            StructuredStatement::Switch {
                selector, cases, ..
            } => {
                result.push(selector.clone());
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { matches, .. } = item {
                        for matched in matches.iter() {
                            result.push(Arc::new(matched.clone()));
                        }
                    }
                }
            }
            StructuredStatement::Try { catches, .. } if !catches.is_empty() => {
                for clause in catches.iter() {
                    if let Some(filter) = &clause.filter {
                        result.push(filter.clone());
                    }
                }
            }
            _ => {}
        }
        for child in StructuredBlocks::children(root).iter() {
            Self::collect_headers(child, result);
        }
    }

    fn rebuild(
        block: &StructuredStatement,
        next: &mut i32,
        appended: &HashMap<i32, Vec<StructuredStatement>>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let id = *next;
        *next += 1;
        let mut rebuilt: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            if Self::is_declaration(statement).is_some() {
                continue;
            }
            rebuilt.push(Self::rebuild_statement(statement, next, appended));
        }
        if let Some(declarations) = appended.get(&id) {
            rebuilt.extend(declarations.iter().cloned());
        }
        StructuredStatement::Block {
            statements: Arc::from(rebuilt),
            evidence: evidence.clone(),
        }
    }

    fn rebuild_statement(
        statement: &StructuredStatement,
        next: &mut i32,
        appended: &HashMap<i32, Vec<StructuredStatement>>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rebuild(statement, next, appended),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rebuild(then, next, appended)),
                otherwise: otherwise
                    .as_ref()
                    .map(|other| Box::new(Self::rebuild(other, next, appended))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rebuild(body, next, appended)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rebuild(body, next, appended)),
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
                body: Box::new(Self::rebuild(body, next, appended)),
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
                body: Box::new(Self::rebuild(body, next, appended)),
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
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(Self::rebuild(body, next, appended)),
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
                                matches: matches.clone(),
                                body: Box::new(Self::rebuild(body, next, appended)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        } else {
                            item.clone()
                        }
                    })
                    .collect();
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(rebuilt_cases),
                    default: Box::new(Self::rebuild(default, next, appended)),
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
                let protected_body = Self::rebuild(body, next, appended);
                if !catches.is_empty() {
                    let rebuilt_catches: Arc<[CatchClause]> = Arc::from(
                        catches
                            .iter()
                            .map(|clause| CatchClause {
                                body: Box::new(Self::rebuild(&clause.body, next, appended)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    );
                    let fin = finally
                        .as_ref()
                        .map(|fin_block| Box::new(Self::rebuild(fin_block, next, appended)));
                    StructuredStatement::Try {
                        body: Box::new(protected_body),
                        handler: handler.clone(),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: rebuilt_catches,
                        finally: fin,
                        is_fault: *is_fault,
                    }
                } else {
                    let rebuilt_handler = Self::rebuild(handler, next, appended);
                    let fin = finally
                        .as_ref()
                        .map(|fin_block| Box::new(Self::rebuild(fin_block, next, appended)));
                    StructuredStatement::Try {
                        body: Box::new(protected_body),
                        handler: Box::new(rebuilt_handler),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: fin,
                        is_fault: *is_fault,
                    }
                }
            }
            other => other.clone(),
        }
    }
}

/// 与 `rebuild` 同一顺序给块编号，记下声明、直接调用点与局部函数之间的调用。
struct Scan {
    blocks: Vec<(i32, bool)>,
    uses: HashMap<String, HashSet<i32>>,
    callers: HashMap<String, HashSet<String>>,
    /// 按出现顺序；同名的只留第一份（复制出来的重复声明一并去掉）。
    declarations: Vec<(String, StructuredStatement)>,
    declared: HashSet<String>,
}

impl Scan {
    fn new() -> Self {
        Self {
            blocks: Vec::new(),
            uses: HashMap::new(),
            callers: HashMap::new(),
            declarations: Vec::new(),
            declared: HashSet::new(),
        }
    }

    fn visit_block(&mut self, block: &StructuredStatement, parent: i32, allowed: bool) {
        let id = self.blocks.len() as i32;
        self.blocks.push((parent, allowed));
        if let StructuredStatement::Block { statements, .. } = block {
            for statement in statements.iter() {
                self.visit(statement, id);
            }
        }
    }

    fn visit(&mut self, statement: &StructuredStatement, block: i32) {
        if let Some((name, lambda)) = LocalFunctionPlacement::is_declaration(statement) {
            if self.declared.insert(name.clone()) {
                self.declarations.push((name.clone(), statement.clone()));
            }
            // C#：`lambda.StructuredBody` 非空时走结构化语句流 + 头部表达式，
            // 否则只走 `BodyStatements`。
            let structured_body = match &lambda.kind {
                SemanticExpressionKind::Lambda {
                    structured_body: Some(structured),
                    ..
                } => Some(structured.as_ref()),
                _ => None,
            };
            let mut body_expressions: Vec<Arc<SemanticExpression>> = Vec::new();
            match structured_body {
                Some(structured) => {
                    for body_statement in LocalFunctionPlacement::structured_statement_stream(structured) {
                        body_expressions.extend(CoreWalk::all_statement(&body_statement));
                    }
                    for header_expr in LocalFunctionPlacement::header_expressions(structured) {
                        body_expressions.extend(CoreWalk::all(Some(&header_expr)));
                    }
                }
                None => {
                    for body_statement in lambda.body_statements() {
                        body_expressions.extend(CoreWalk::all_statement(body_statement));
                    }
                }
            }
            for expression in body_expressions {
                if let SemanticExpressionKind::Call {
                    dispatch: CallDispatch::LocalFunction,
                    display_name,
                    ..
                } = &expression.kind
                    && display_name.as_ref() != name.as_str()
                {
                    add_to(&mut self.callers, display_name.to_string(), name.clone());
                }
            }
            return;
        }

        for expression in Self::heads(statement) {
            for callee in LocalFunctionPlacement::calls(&expression) {
                add_to(&mut self.uses, callee, block);
            }
        }

        match statement {
            StructuredStatement::Block { .. } => {
                self.visit_block(statement, block, true);
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                self.visit_block(then, block, true);
                if let Some(otherwise) = otherwise {
                    self.visit_block(otherwise, block, true);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => {
                self.visit_block(body, block, true);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        self.visit_block(body, block, false);
                    }
                }
                self.visit_block(default, block, false);
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                self.visit_block(body, block, true);
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        self.visit_block(&clause.body, block, true);
                    }
                    if let Some(fin) = finally {
                        self.visit_block(fin, block, true);
                    }
                } else {
                    self.visit_block(handler, block, true);
                    if let Some(extra_fin) = finally {
                        self.visit_block(extra_fin, block, true);
                    }
                }
            }
            _ => {}
        }
    }

    /// 这条语句自己（不含子块）求值的表达式。
    fn heads(statement: &StructuredStatement) -> Vec<Arc<SemanticExpression>> {
        match statement {
            StructuredStatement::Semantic { statement, .. } => CoreWalk::roots(statement),
            StructuredStatement::If { condition, .. } => vec![condition.clone()],
            StructuredStatement::While { condition, .. } => vec![condition.clone()],
            StructuredStatement::DoWhile { condition, .. } => vec![condition.clone()],
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                ..
            } => {
                let mut heads: Vec<Arc<SemanticExpression>> = Vec::new();
                heads.extend(CoreWalk::roots(initializer));
                for extra in extra_initializers.iter() {
                    heads.extend(CoreWalk::roots(extra));
                }
                heads.push(condition.clone());
                heads.extend(CoreWalk::roots(iterator));
                for extra in extra_iterators.iter() {
                    heads.extend(CoreWalk::roots(extra));
                }
                heads
            }
            StructuredStatement::ForEach { collection, .. } => vec![collection.clone()],
            StructuredStatement::Using { initializer, .. } => vec![initializer.clone()],
            StructuredStatement::Switch {
                selector, cases, ..
            } => {
                let mut heads: Vec<Arc<SemanticExpression>> = vec![selector.clone()];
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { matches, .. } = item {
                        for matched in matches.iter() {
                            heads.push(Arc::new(matched.clone()));
                        }
                    }
                }
                heads
            }
            StructuredStatement::Try { catches, .. } if !catches.is_empty() => catches
                .iter()
                .filter_map(|clause| clause.filter.clone())
                .collect(),
            _ => Vec::new(),
        }
    }

    /// 每个局部函数的落点块：直接调用点与调用它的局部函数的落点的最近公共块，
    /// 往外跳过 switch / dispatcher 的分支。落点只会往外走，迭代到不动点；
    /// 没有任何使用的放在方法体顶层。
    fn targets(&self) -> HashMap<String, i32> {
        let mut targets: HashMap<String, i32> = HashMap::new();
        for _round in 0..=self.declarations.len() {
            let mut changed = false;
            for (name, _) in &self.declarations {
                let mut lca: Option<i32> = None;
                if let Some(uses) = self.uses.get(name) {
                    for use_block in uses.iter() {
                        lca = Some(match lca {
                            Some(current) => self.lca(current, *use_block),
                            None => *use_block,
                        });
                    }
                }
                if let Some(callers) = self.callers.get(name) {
                    for caller in callers.iter() {
                        if let Some(placed) = targets.get(caller) {
                            let placed = *placed;
                            lca = Some(match lca {
                                Some(current) => self.lca(current, placed),
                                None => placed,
                            });
                        }
                    }
                }
                let target = self.allowed(lca.unwrap_or(0));
                if targets.get(name) != Some(&target) {
                    targets.insert(name.clone(), target);
                    changed = true;
                }
            }
            if !changed {
                return targets;
            }
        }
        // 局部函数互相调用成环、落点还在变：都放到方法体顶层。
        for (name, _) in &self.declarations {
            targets.insert(name.clone(), 0);
        }
        targets
    }

    fn allowed(&self, mut block: i32) -> i32 {
        while block > 0 && !self.blocks[block as usize].1 {
            block = self.blocks[block as usize].0;
        }
        block.max(0)
    }

    fn lca(&self, left: i32, right: i32) -> i32 {
        let mut ancestors: HashSet<i32> = HashSet::new();
        let mut block = left;
        loop {
            ancestors.insert(block);
            if block < 0 {
                break;
            }
            block = self.blocks[block as usize].0;
        }
        let mut block = right;
        loop {
            if ancestors.contains(&block) {
                return block;
            }
            if block < 0 {
                break;
            }
            block = self.blocks[block as usize].0;
        }
        0
    }
}

fn add_to<T: Eq + std::hash::Hash>(map: &mut HashMap<String, HashSet<T>>, key: String, value: T) {
    map.entry(key).or_default().insert(value);
}
