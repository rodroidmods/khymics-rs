//! Port of `Khymics.Decompiler/Structuring/StructuredConstantLocalPropagationPass.cs`
//! (474 lines): 只赋一次、值是数值 / 字串字面量、之后从未改写的局部，把字面量回填到各个读处
//! 并删掉声明。
//!
//! clang 会把多处出现的同一个常量放进常量池、装进一个寄存器复用（`fmov d8, #500.0` 然后
//! 十几处 `str d8`），结构化之后就成了 `double num = 500.0;` 加一串 `num`。源码里写的是
//! 字面量本身。单次使用的已经由 `ExpressionInliningPass` 内联，这里补多次使用的那一类。
//! 只动纯读：被当赋值目标、`++`/`--` 操作数、byref 实参的都算改写，不碰。
//!
//! 赋了不止一次、但每次都是同一个字面量（值与类型都相同）的局部同理：clang 把各臂里同一个常数
//! 实参合并成汇合处的 φ。每次读时 C# 都能证明已赋值（`StructuredDefiniteAssignment`），读到的
//! 就只能是那个字面量。声明占位（`v = Uninitialized()`）不算写——它发射成不带初值的声明，
//! 定值分析也不把它当写。
//!
//! NOTE(port): C# `Emit.CSharpTypeRenderer.RenderName` 尚未落地，`type_render_name` 暂以
//! `semantics::semantic_dump::type_name` 为桩（与 `pass_hits.rs` 同口径），Emit 波次落地后换回。
//! NOTE(port): C# `lambda.StructuredBody` 对应核心 `SemanticExpressionKind::Lambda`
//! 的 `structured_body` 字段；`Scan::expression` 的 Lambda 分支按 C# 优先走
//! `StructuredExpressionWalk::all(structured_body)`，无结构化体时才走 `BodyStatements`。
//! NOTE(port): C# `Scan` 的路径按 Block 引用身份比较；Rust 以 Block 的
//! `Arc<[StructuredStatement]>` 指针地址作身份键（扫描期间树不变，身份稳定）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_blocks::StructuredBlocks;
use super::structured_definite_assignment::StructuredDefiniteAssignment;
use super::structured_labels::StructuredLabels;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// NOTE(port): `Emit.CSharpTypeRenderer.RenderName` 桩（见文件头）。
fn type_render_name(ty: &TypeConstraint) -> String {
    crate::semantics::semantic_dump::type_name(ty)
}

// ---------- Scan 路径条目：(block 身份, 索引, block 语句表) ----------
type BlockRef = (usize, i32, Arc<[StructuredStatement]>);

fn block_ref(block: &StructuredStatement, index: i32) -> Option<BlockRef> {
    let StructuredStatement::Block { statements, .. } = block else {
        return None;
    };
    Some((
        Arc::as_ptr(statements) as *const StructuredStatement as usize,
        index,
        statements.clone(),
    ))
}

fn block_identity(statements: &Arc<[StructuredStatement]>) -> usize {
    Arc::as_ptr(statements) as *const StructuredStatement as usize
}

fn collect_goto_paths(
    root: &StructuredStatement,
) -> HashMap<Arc<str>, Vec<Vec<(usize, i32)>>> {
    let mut result: HashMap<Arc<str>, Vec<Vec<(usize, i32)>>> = HashMap::new();
    let mut path: Vec<(usize, i32)> = Vec::new();
    fn walk_block(
        block: &StructuredStatement,
        path: &mut Vec<(usize, i32)>,
        result: &mut HashMap<Arc<str>, Vec<Vec<(usize, i32)>>>,
    ) {
        let StructuredStatement::Block { statements, .. } = block else {
            return;
        };
        let id = block_identity(statements);
        for index in 0..statements.len() {
            path.push((id, index as i32));
            walk_stmt(&statements[index], path, result);
            path.pop();
        }
    }
    fn walk_stmt(
        statement: &StructuredStatement,
        path: &mut Vec<(usize, i32)>,
        result: &mut HashMap<Arc<str>, Vec<Vec<(usize, i32)>>>,
    ) {
        if let StructuredStatement::Goto { target_label, .. } = statement {
            result
                .entry(target_label.clone())
                .or_default()
                .push(path.clone());
            return;
        }
        if matches!(statement, StructuredStatement::Block { .. }) {
            walk_block(statement, path, result);
            return;
        }
        for child in StructuredBlocks::children(statement) {
            walk_block(&child, path, result);
        }
    }
    walk_block(root, &mut path, &mut result);
    result
}

/// C# `StructuredConstantLocalPropagationPass : IStructuredResugaringPass`。
pub struct StructuredConstantLocalPropagationPass;

impl Default for StructuredConstantLocalPropagationPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredConstantLocalPropagationPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_block(
        block: &StructuredStatement,
        propagate: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, .. },
                        ..
                    },
                ..
            } = statement
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && propagate.contains_key(id)
            {
                continue;
            }
            output.push(Self::rewrite_statement(statement, propagate));
        }
        StructuredStatementFactory::block(output)
    }

    fn rewrite_statement(
        statement: &StructuredStatement,
        propagate: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> StructuredStatement {
        fn substitute(
            expression: Arc<SemanticExpression>,
            propagate: &HashMap<i32, Arc<SemanticExpression>>,
        ) -> Arc<SemanticExpression> {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(constant) = propagate.get(id)
            {
                let mut rewritten = (**constant).clone();
                rewritten.evidence = rewritten.evidence.union(&expression.evidence);
                return Arc::new(rewritten);
            }
            expression
        }

        fn rewrite_semantic(
            semantic: &SemanticStatement,
            propagate: &HashMap<i32, Arc<SemanticExpression>>,
        ) -> SemanticStatement {
            SemanticExpressionRewrite::statement_reads(
                semantic,
                &|expression: Arc<SemanticExpression>| substitute(expression, propagate),
                false,
            )
        }

        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: rewrite_semantic(semantic, propagate),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, propagate),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: SemanticExpressionRewrite::expression(
                    condition.clone(),
                    &|expression: Arc<SemanticExpression>| substitute(expression, propagate),
                    false,
                ),
                then: Box::new(Self::rewrite_block(then, propagate)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise, propagate))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: SemanticExpressionRewrite::expression(
                    condition.clone(),
                    &|expression: Arc<SemanticExpression>| substitute(expression, propagate),
                    false,
                ),
                body: Box::new(Self::rewrite_block(body, propagate)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, propagate)),
                condition: SemanticExpressionRewrite::expression(
                    condition.clone(),
                    &|expression: Arc<SemanticExpression>| substitute(expression, propagate),
                    false,
                ),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                evidence,
            } => StructuredStatement::For {
                initializer: rewrite_semantic(initializer, propagate),
                extra_initializers: if extra_initializers.is_empty() {
                    extra_initializers.clone()
                } else {
                    Arc::from(
                        extra_initializers
                            .iter()
                            .map(|init| rewrite_semantic(init, propagate))
                            .collect::<Vec<_>>(),
                    )
                },
                condition: SemanticExpressionRewrite::expression(
                    condition.clone(),
                    &|expression: Arc<SemanticExpression>| substitute(expression, propagate),
                    false,
                ),
                iterator: rewrite_semantic(iterator, propagate),
                extra_iterators: if extra_iterators.is_empty() {
                    extra_iterators.clone()
                } else {
                    Arc::from(
                        extra_iterators
                            .iter()
                            .map(|iter| rewrite_semantic(iter, propagate))
                            .collect::<Vec<_>>(),
                    )
                },
                body: Box::new(Self::rewrite_block(body, propagate)),
                evidence: evidence.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: SemanticExpressionRewrite::expression(
                    collection.clone(),
                    &|expression: Arc<SemanticExpression>| substitute(expression, propagate),
                    false,
                ),
                body: Box::new(Self::rewrite_block(body, propagate)),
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
                initializer: SemanticExpressionRewrite::expression(
                    initializer.clone(),
                    &|expression: Arc<SemanticExpression>| substitute(expression, propagate),
                    false,
                ),
                body: Box::new(Self::rewrite_block(body, propagate)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: SemanticExpressionRewrite::expression(
                    selector.clone(),
                    &|expression: Arc<SemanticExpression>| substitute(expression, propagate),
                    false,
                ),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(body, propagate)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default, propagate)),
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
                body: Box::new(Self::rewrite_block(body, propagate)),
                handler: Box::new(Self::rewrite_block(handler, propagate)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause: &CatchClause| CatchClause {
                                body: Box::new(Self::rewrite_block(&clause.body, propagate)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.as_ref().map(|filter| {
                                    SemanticExpressionRewrite::expression(
                                        filter.clone(),
                                        &|expression: Arc<SemanticExpression>| {
                                            substitute(expression, propagate)
                                        },
                                        false,
                                    )
                                }),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(Self::rewrite_block(fin, propagate))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn is_literal_value(value: &ConstValue) -> bool {
        matches!(
            value,
            ConstValue::Str(_)
                | ConstValue::F64(_)
                | ConstValue::F32(_)
                | ConstValue::I64(_)
                | ConstValue::U64(_)
                | ConstValue::I32(_)
                | ConstValue::U32(_)
                | ConstValue::I16(_)
                | ConstValue::U16(_)
                | ConstValue::U8(_)
                | ConstValue::I8(_)
                | ConstValue::Bool(_)
                | ConstValue::Char(_)
        )
    }
}

impl IStructuredResugaringPass for StructuredConstantLocalPropagationPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let captured_symbols: HashSet<i32> = context
            .semantic
            .locals
            .symbols()
            .values()
            .filter(|symbol| symbol.is_captured)
            .map(|symbol| symbol.id)
            .collect();
        let goto_paths = collect_goto_paths(&body);
        let mut state = Scan {
            goto_paths,
            ..Scan::default()
        };
        state.block(&body, &mut Vec::new());
        // 没有读的常量写不是这里的事（留给 UnusedAssign 按它的规矩判）。
        let mut propagate: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (key, value) in state.constants.iter() {
            if !captured_symbols.contains(key)
                && state.writes.get(key).copied().unwrap_or(0) == 1
                && state.reads.get(key).copied().unwrap_or(0) > 0
                && !state.mutated.contains(key)
                && !state.read_outside_dominance.contains(key)
            {
                propagate.insert(*key, value.clone());
            }
        }
        let repeated: HashSet<i32> = state
            .constants
            .keys()
            .copied()
            .filter(|key| {
                !captured_symbols.contains(key)
                    && state.writes.get(key).copied().unwrap_or(0) > 1
                    && state.reads.get(key).copied().unwrap_or(0) > 0
                    && !state.mutated.contains(key)
            })
            .collect();
        if !repeated.is_empty() {
            let (unproven, supported) =
                StructuredDefiniteAssignment::unproven_supported(&body, &repeated, None);
            if supported {
                for id in repeated.difference(&unproven) {
                    if let Some(value) = state.constants.get(id) {
                        propagate.insert(*id, value.clone());
                    }
                }
            }
        }

        if propagate.is_empty() {
            return body;
        }

        Box::new(StructuredConstantLocalPropagationPass::rewrite_block(
            &body, &propagate,
        ))
    }
}

/// 一遍扫描：每个局部的写次数、首个字面量写、被改写的、以及"有读不在写的支配范围内"的。
/// 支配按结构判：写在块 B 第 i 句，读必须落在 B 的第 j 句（j > i）之内（含嵌套），
/// 且第 i 句之后到读之间没有 goto 的落点（从标签进来的路径没走过那句写）。
/// 循环里先读后写、写在 if 一臂而读在另一臂 / 之后，都不算被支配。
#[derive(Default)]
struct Scan {
    goto_paths: HashMap<Arc<str>, Vec<Vec<(usize, i32)>>>,
    writes: HashMap<i32, i32>,
    constants: HashMap<i32, Arc<SemanticExpression>>,
    mutated: HashSet<i32>,
    read_outside_dominance: HashSet<i32>,
    reads: HashMap<i32, i32>,
    write_site: HashMap<i32, (usize, i32)>,
}

impl Scan {
    fn block(&mut self, block: &StructuredStatement, path: &mut Vec<BlockRef>) {
        let StructuredStatement::Block { statements, .. } = block else {
            return;
        };
        for index in 0..statements.len() {
            if let Some(entry) = block_ref(block, index as i32) {
                path.push(entry);
            }
            // path 末项就是 (block, index)；statement 借用 statements 的元素。
            let statement = &statements[index];
            self.statement(statement, path);
            path.pop();
        }
    }

    fn statement(&mut self, statement: &StructuredStatement, path: &mut Vec<BlockRef>) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                self.semantic(statement, path);
            }
            StructuredStatement::Block { .. } => {
                self.block(statement, path);
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                self.expression(condition, path);
                self.block(then, path);
                if let Some(otherwise) = otherwise {
                    self.block(otherwise, path);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                // 条件在体之后也会再算：先按体扫，再扫条件，才能发现"循环里先读后写"。
                self.expression(condition, path);
                self.block(body, path);
                self.expression(condition, path);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                self.block(body, path);
                self.expression(condition, path);
                self.block(body, path);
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
                if let SemanticStatementKind::Assign { target, .. } = &initializer.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    self.mutated.insert(*id);
                }
                self.semantic(initializer, path);
                for extra in extra_initializers.iter() {
                    if let SemanticStatementKind::Assign { target, .. } = &extra.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        self.mutated.insert(*id);
                    }
                    self.semantic(extra, path);
                }
                self.expression(condition, path);
                self.block(body, path);
                self.semantic(iterator, path);
                for extra in extra_iterators.iter() {
                    if let SemanticStatementKind::Assign { target, .. } = &extra.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        self.mutated.insert(*id);
                    }
                    self.semantic(extra, path);
                }
                self.expression(condition, path);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                self.expression(collection, path);
                if let Some(item) = item
                    && let SemanticExpressionKind::Local { id, .. } = &item.kind
                {
                    self.mutated.insert(*id);
                }
                self.block(body, path);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                self.expression(initializer, path);
                if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                    self.mutated.insert(*id);
                }
                self.block(body, path);
            }
            StructuredStatement::GotoCase { case_value, .. } => {
                if let Some(label) = case_value {
                    self.expression(label, path);
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                self.expression(selector, path);
                for case_item in cases.iter() {
                    if let StructuredStatement::SwitchCase {
                        matches, body, ..
                    } = case_item
                    {
                        for matched in matches.iter() {
                            self.expression(matched, path);
                        }
                        self.block(body, path);
                    }
                }
                self.block(default, path);
            }
            StructuredStatement::Try { .. } => {
                if let StructuredStatement::Try { body, .. } = statement {
                    self.block(body, path);
                }
                for clause in statement.try_all_catches().iter() {
                    if let Some(ex) = &clause.exception
                        && let SemanticExpressionKind::Local { id, .. } = &ex.kind
                    {
                        self.mutated.insert(*id);
                    }
                    if let Some(filter) = &clause.filter {
                        self.expression(filter, path);
                    }
                    self.block(&clause.body, path);
                }
                if let Some(fin) = statement.try_effective_finally() {
                    self.block(&fin, path);
                }
            }
            _ => {}
        }
    }

    fn semantic(&mut self, statement: &SemanticStatement, path: &mut Vec<BlockRef>) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            let target_id = *id;
            // 声明占位不是写（发射成不带初值的声明）。
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
                && name.as_ref() == "Uninitialized"
                && arguments.is_empty()
            {
                return;
            }

            self.expression(value, path);
            *self.writes.entry(target_id).or_insert(0) += 1;
            let const_value: Option<&ConstValue> = match &value.kind {
                SemanticExpressionKind::Constant { value, .. } => Some(value),
                _ => None,
            };
            let stored = const_value.is_some_and(|v| {
                !matches!(v, ConstValue::Null)
                    && StructuredConstantLocalPropagationPass::is_literal_value(v)
                    && !self.constants.contains_key(&target_id)
                    && !path.is_empty()
            });
            if stored {
                self.constants.insert(target_id, value.clone());
                if let Some(last) = path.last() {
                    self.write_site.insert(target_id, (last.0, last.1));
                }
            } else {
                let mutated = match (&value.kind, const_value, self.constants.get(&target_id)) {
                    (
                        SemanticExpressionKind::Constant {
                            value: again_value, ..
                        },
                        Some(_),
                        Some(first),
                    ) => {
                        !matches!(&first.kind, SemanticExpressionKind::Constant { value: first_value, .. } if first_value == again_value)
                            || type_render_name(&first.ty) != type_render_name(&value.ty)
                    }
                    _ => true,
                };
                // C# 第二支的完整式子：值不是 Constant、或还没收进首个字面量、
                // 或首个字面量的值/类型与这次不同。
                let mutated = mutated
                    || !matches!(&value.kind, SemanticExpressionKind::Constant { .. })
                    || !self.constants.contains_key(&target_id);
                if mutated {
                    self.mutated.insert(target_id);
                }
            }
            return;
        }

        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                self.expression(target, path);
                self.expression(value, path);
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    self.expression(argument, path);
                }
            }
            _ => {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    self.expression(&expression, path);
                    break;
                }
            }
        }
    }

    /// 读：记下不在写支配范围内的；被 `++`/`--`、byref 实参、lambda 体内改写的算改写。
    fn expression(&mut self, expression: &SemanticExpression, path: &mut Vec<BlockRef>) {
        let wrapped = Arc::new(expression.clone());
        for node in SemanticExpressionWalk::all(Some(&wrapped)) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    *self.reads.entry(*id).or_insert(0) += 1;
                    if !self.dominated(*id, path) {
                        self.read_outside_dominance.insert(*id);
                    }
                }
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
                        self.mutated.insert(*id);
                    }
                }
                SemanticExpressionKind::AddressOf { target }
                    if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        self.mutated.insert(*id);
                    }
                }
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for (index, argument) in arguments.iter().enumerate() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                            let by_ref =
                                if parameter_types.is_empty() || index >= parameter_types.len() {
                                    matches!(
                                        argument.ty,
                                        TypeConstraint::ManagedValue { .. }
                                            | TypeConstraint::ManagedByRef { .. }
                                    )
                                } else {
                                    matches!(
                                        parameter_types[index],
                                        TypeConstraint::ManagedByRef { .. }
                                    )
                                };
                            if by_ref {
                                self.mutated.insert(*id);
                            }
                        }
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for (index, argument) in arguments.iter().enumerate() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            && !parameter_types.is_empty()
                            && index < parameter_types.len()
                            && matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
                        {
                            self.mutated.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::Lambda { .. } => {
                    for captured in SemanticExpressionWalk::all(Some(&node)) {
                        if let SemanticExpressionKind::Local { id, .. } = &captured.kind {
                            self.mutated.insert(*id);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// 读点的路径要经过写所在的块、且在写那一句之后。写还没见到（读在前）也不算。
    fn dominated(&self, local_id: i32, path: &[BlockRef]) -> bool {
        // 还没见到字面量写就先读到了：读在写之前，不受支配（不是候选的局部记进去也无妨）。
        let Some(site) = self.write_site.get(&local_id) else {
            return false;
        };

        for (block_id, index, statements) in path {
            if block_id == &site.0 {
                if index <= &site.1 {
                    return false;
                }
                // 写和读之间有 goto 的落点：除非从 site.Index + 1 起直到首个外部可达标签前的闭区间内所有标签都仅由区间内部跳入。
                let mut labels: Vec<Arc<str>> = Vec::new();
                for between in (site.1 + 1)..=*index {
                    StructuredLabels::collect_labels(&statements[between as usize], &mut labels);
                }
                if labels.is_empty() {
                    return true;
                }
                return self.is_closed_post_write_window(statements, site.0, site.1, *index);
            }
        }

        false
    }

    fn is_closed_post_write_window(
        &self,
        statements: &Arc<[StructuredStatement]>,
        site_block: usize,
        write_index: i32,
        read_index: i32,
    ) -> bool {
        let mut first_foreign = statements.len();
        let mut scratch: Vec<Arc<str>> = Vec::new();
        for pos in (write_index + 1) as usize..statements.len() {
            scratch.clear();
            StructuredLabels::collect_labels(&statements[pos], &mut scratch);
            if scratch
                .iter()
                .any(|label| self.has_goto_outside_suffix(label, site_block, write_index))
            {
                first_foreign = pos;
                break;
            }
        }

        if read_index >= first_foreign as i32 {
            return false;
        }

        for pos in (write_index + 1) as usize..first_foreign {
            scratch.clear();
            StructuredLabels::collect_labels(&statements[pos], &mut scratch);
            for label in scratch.iter() {
                let Some(jumps) = self.goto_paths.get(label) else {
                    continue;
                };
                for jump_path in jumps {
                    let in_closed_interval = jump_path.iter().any(|(block, index)| {
                        *block == site_block
                            && *index > write_index
                            && *index < first_foreign as i32
                    });
                    if !in_closed_interval {
                        return false;
                    }
                }
            }
        }

        true
    }

    fn has_goto_outside_suffix(&self, label: &Arc<str>, site_block: usize, write_index: i32) -> bool {
        let Some(jumps) = self.goto_paths.get(label) else {
            return false;
        };
        for jump_path in jumps {
            let in_suffix = jump_path
                .iter()
                .any(|(block, index)| *block == site_block && *index > write_index);
            if !in_suffix {
                return true;
            }
        }
        false
    }
}
