//! Port of `Khymics.Decompiler/Structuring/StructuredHeadReadLoopPass.cs` (405 lines):
//! 循环头上先读后测的 `while (true)` 写回循环条件：
//! `while (true) { data = DataFortune.data; arr = data.rewards_state; if (num >= arr.Length) break; arr[num] = false; num++; }`
//! → `while (num < DataFortune.data.rewards_state.Length) { arr' = DataFortune.data.rewards_state; arr'[num] = false; num++; } data = DataFortune.data; …
//! （FortuneManager.NewDayEvent，源码 `for (…; i < DataFortune.data.rewards_state.Length; i++) DataFortune.data.rewards_state[i] = false;`）。
//! 编译器把条件里的读和体里同一个读并成一次、放在每圈开头；条件一测就出口，结构化只能写成 `while (true)` + break。
//!
//! 循环头 H 是一串「局部 = 纯读」（字面量、局部、形参、字段、下标简单的数组元素、纯取值访问器和它们的运算，不调用、不分配）：
//! 代进条件 C 里求值的读与 H 那次是同一些读（C 测完到体的开头、break 到循环后的第一句之间都没有别的求值），所以条件写成
//! `!C[v := e]`，体开头照抄一份 H（换成新局部，后面的单次使用内联才能把它代掉），循环之后要用 v 时再抄一份（用原来的局部）。
//! 每个 v 第一次出现得在 C 不带短路的那一段（`a || b` 只算 a）：H 无条件地读，编译器不会把可能抛异常的读提到短路之前，
//! 条件里也就得无条件地读到它。体里还有别的 break 时，循环后的 v 不是出口那一刻重读的值，不收（v 循环后不用时照收）；
//! H 读到上一圈留下的头局部（`i = i + 1`）、循环里有标签 / goto、体里有 lambda 读 v 时不动。
//! H 的第一句可以是一次调用（`int count = list.Count;`，Car.RefreshOutlineTargets、TrackSection 的 `sharedMesh.subMeshCount`，源码
//! `for (…; i < list.Count; i++)`）：它的值只在条件里读一次、体里和循环后都不用，代进条件之后每圈仍只调用一次
//! （连同它的接收者、实参一起挪，求值的次数与先后不变）；不按地址交出局部。H 里其余的读在原程序里排在调用之后，代进条件时也得在调用之后求值——
//! 条件里按求值次序排在调用之前的只能是寄存器上的值（局部、形参、常量、局部数组的长度与不会抛的二元运算，且不是 lambda 体里会写的局部），
//! 体开头、循环后抄的那几句读本来就在条件之后。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreExpressionMap, SemanticExpressionWalk as CoreExpressionWalk,
    SemanticLocalRenumbering, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::known_pure_calls::KnownPureCalls;

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredHeadReadLoopPass : IStructuredResugaringPass`。
pub struct StructuredHeadReadLoopPass;

impl Default for StructuredHeadReadLoopPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredHeadReadLoopPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredHeadReadLoopPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let counts = StructuredExpressionWalk::count_locals(&body);
        let mut next: HashMap<i32, i32> = HashMap::new();
        for local in StructuredExpressionWalk::all(&body) {
            if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                let bucket = SemanticLocalRenumbering::bucket(*id);
                let entry = next.entry(bucket).or_insert(0);
                if *id + 1 > *entry {
                    *entry = *id + 1;
                }
            }
        }

        let rewriter = Rewriter {
            counts,
            next: RefCell::new(next),
            lambda_written: lambda_written(&body),
        };
        Box::new(rewriter.block(&body))
    }
}

/// C# `LambdaWritten`：lambda 体（直线体，或块图的各块）里被改写的局部。
fn lambda_written(body: &StructuredStatement) -> HashSet<i32> {
    let mut out = HashSet::new();
    for expression in StructuredExpressionWalk::all(body) {
        let SemanticExpressionKind::Lambda {
            structured_body, ..
        } = &expression.kind
        else {
            continue;
        };
        for inner in expression.body_statements() {
            let mut candidates: HashSet<i32> = HashSet::new();
            for node in CoreExpressionWalk::all_statement(inner) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    candidates.insert(*id);
                }
            }
            for id in candidates {
                if StructuredLocalWrites::writes_statement(inner, id) {
                    out.insert(id);
                }
            }
        }
        if let Some(structured) = structured_body {
            let mut candidates: HashSet<i32> = HashSet::new();
            for node in StructuredExpressionWalk::all(structured) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    candidates.insert(*id);
                }
            }
            for id in candidates {
                if StructuredLocalWrites::writes(structured, id) {
                    out.insert(id);
                }
            }
        }
    }
    out
}

struct Rewriter {
    counts: IndexMap<i32, i32>,
    next: RefCell<HashMap<i32, i32>>,
    lambda_written: HashSet<i32>,
}

impl Rewriter {
    fn block(&self, block: &StructuredStatement) -> StructuredStatement {
        let original = statements_of(block);
        let mut statements: Vec<StructuredStatement> = original
            .iter()
            .map(|statement| self.statement(statement))
            .collect();
        // NOTE(port): C# `!ReferenceEquals(statement, block.Statements[index])`；
        // Rust 值语义下以结构相等表达（见 structured_loop_counter_pass 文件头 NOTE）。
        let mut changed = statements
            .iter()
            .zip(original.iter())
            .any(|(new, old)| new != old);
        let mut index: i64 = 0;
        while index >= 0 && (index as usize) < statements.len() {
            let is_true_while = match &statements[index as usize] {
                StructuredStatement::While { condition, .. } => matches!(
                    &condition.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Bool(true),
                        ..
                    }
                ),
                _ => false,
            };
            if !is_true_while {
                index += 1;
                continue;
            }
            let loop_stmt = statements[index as usize].clone();
            let Some((rewritten_loop, after)) = self.rewrite_loop(&loop_stmt) else {
                index += 1;
                continue;
            };
            statements[index as usize] = rewritten_loop;
            let insert_at = index as usize + 1;
            let after_len = after.len() as i64;
            for (offset, item) in after.into_iter().enumerate() {
                statements.insert(insert_at + offset, item);
            }
            index += after_len;
            changed = true;
            index += 1;
        }

        if changed {
            with_statements(block, statements)
        } else {
            block.clone()
        }
    }

    fn rewrite_loop(
        &self,
        loop_stmt: &StructuredStatement,
    ) -> Option<(StructuredStatement, Vec<StructuredStatement>)> {
        let (body_block, loop_evidence) = match loop_stmt {
            StructuredStatement::While { body, evidence, .. } => {
                ((**body).clone(), evidence.clone())
            }
            _ => return None,
        };
        let body = statements_of(&body_block).to_vec();
        let mut head: Vec<SemanticStatement> = Vec::new();
        let mut called: Option<Arc<SemanticExpression>> = None;
        let mut at = 0usize;
        while at < body.len() {
            let assign_info = match &body[at] {
                StructuredStatement::Semantic {
                    statement:
                        assign @ SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {
                    Some((assign.clone(), value.clone()))
                }
                _ => None,
            };
            let Some((assign, value)) = assign_info else {
                break;
            };
            if !(is_pure(&value) || (at == 0 && is_plain_call(&value))) {
                break;
            }
            head.push(assign);
            if called.is_none() && at == 0 && !is_pure(&value) {
                called = Some(value.clone());
            }
            at += 1;
        }

        if head.is_empty() || at >= body.len() {
            return None;
        }
        let (condition, then_block) = match &body[at] {
            StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                ..
            } => (condition.clone(), (**then).clone()),
            _ => return None,
        };
        let visible: Vec<&StructuredStatement> = statements_of(&then_block)
            .iter()
            .filter(|statement| !StructuredContinuation::is_invisible(statement))
            .collect();
        if !(visible.len() == 1 && matches!(visible[0], StructuredStatement::Break { .. }))
            || jumps(&body_block, false)
        {
            return None;
        }

        let locals: Vec<i32> = head
            .iter()
            .map(|assign| match assign_target_local_id(assign) {
                Some(id) => id,
                None => unreachable!("checked above"),
            })
            .collect();
        // 同一个局部在 H 里赋两次：代入次序说不清，不动。
        {
            let distinct: HashSet<i32> = locals.iter().copied().collect();
            if distinct.len() != locals.len() {
                return None;
            }
        }

        // 只有一句、读自己的递推（`t = t.parent; if (!t) break; …`，I2 LanguageSource.GetSourceName 沿父链上溯）：
        // 每圈测试之前恰好求值一次，就是 `for (t = t.parent; t; t = t.parent) { … }`——初值和步进各是那一句，
        // 体里的 continue 落到步进再测，与回到循环头一样。整数的递推是计数器（`i = i + 1; if (i >= n) break;`），
        // 交给 StructuredLoopCounterPass 的头部步进收成 `for (i = 0; i < n; i++)`。
        let rest: Vec<StructuredStatement> = body[at + 1..].to_vec();
        let rest_block = with_statements(&body_block, rest.clone());
        if head.len() == 1 {
            let step = &head[0];
            let (target_arc, step_value) = assign_parts(step)?;
            let target_id = target_local_id_arc(&target_arc);
            if !matches!(
                target_arc.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::ManagedByRef { .. }
            )
                && called.is_none()
                && is_pure(&condition)
                && CoreExpressionWalk::all(Some(&step_value)).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if Some(*id) == target_id)
                })
                && !target_id.is_some_and(|id| self.lambda_written.contains(&id))
                && !target_id.is_some_and(|id| lambda_reads(&rest_block, &[id]))
            {
                return Some((
                    StructuredStatement::For {
                        initializer: step.clone(),
                        condition: StructuredStatementFactory::negate(&condition),
                        iterator: step.clone(),
                        body: Box::new(rest_block),
                        evidence: loop_evidence,
                        extra_initializers: Arc::from(Vec::<SemanticStatement>::new()),
                        extra_iterators: Arc::from(Vec::<SemanticStatement>::new()),
                    },
                    Vec::new(),
                ));
            }
        }

        // H 里的读只能读前面已经定义的头局部。读自己（CardsObject 的 num2 = num2 + 1）或排在后面的，读到的是上一圈留下的值：
        // 那是跨圈的状态，体里换成新局部抄一份就断了递推（循环里再也不加一），不动。
        for position in 0..head.len() {
            let (_, value) = assign_parts(&head[position])?;
            if CoreExpressionWalk::all(Some(&value))
                .iter()
                .filter_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .any(|id| {
                    locals
                        .iter()
                        .position(|local| *local == id)
                        .map_or(false, |pos| pos >= position)
                })
            {
                return None;
            }
        }

        // 调用的值只在条件里直接读一次（目标一次、条件里一次）：体里、循环后都不用抄它，H 里别的读也不读它（否则抄那句读时连调用一起抄）。
        if called.is_some()
            && (self.counts.get(&locals[0]).copied().unwrap_or(0) != 2
                || CoreExpressionWalk::all(Some(&condition))
                    .iter()
                    .filter(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == locals[0]))
                    .count()
                    != 1)
        {
            return None;
        }

        if !head.iter().all(|assign| {
            assign_parts(assign)
                .is_some_and(|(_, value)| cannot_throw(&value) && !has_heap_or_call_read(&value))
        }) && !is_pure(&condition)
        {
            return None;
        }
        let inside = StructuredExpressionWalk::count_locals(&body_block);
        let used_after: Vec<i32> = locals
            .iter()
            .copied()
            .filter(|id| {
                self.counts.get(id).copied().unwrap_or(0) > inside.get(id).copied().unwrap_or(0)
            })
            .collect();
        if (!used_after.is_empty() && breaks(&rest_block) > 0)
            || lambda_reads(&rest_block, &locals)
            || !in_unconditional_prefix(&condition, &head)
        {
            return None;
        }

        // 条件：H 自后往前代进 C（后面的定义可能读前面的局部）。
        let mut substituted = condition.clone();
        for position in (0..head.len()).rev() {
            let id = locals[position];
            let value = assign_parts(&head[position])?.1;
            substituted = CoreExpressionMap::map(substituted, &|expression| {
                if matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
                {
                    value.clone()
                } else {
                    expression
                }
            });
        }

        if let Some(call) = &called
            && !self.only_registers_before(&substituted, call)
        {
            return None;
        }

        // 体：H 换成新局部抄一份放在开头，体里对这些局部的读写一并换名。
        let mut renamed: HashMap<i32, i32> = HashMap::new();
        for id in &locals {
            let fresh = self.fresh(*id);
            renamed.insert(*id, fresh);
        }
        let rename = |expression: Arc<SemanticExpression>| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(fresh) = renamed.get(id)
            {
                let mut cloned = (*expression).clone();
                if let SemanticExpressionKind::Local { id: slot, .. } = &mut cloned.kind {
                    *slot = *fresh;
                }
                Arc::new(cloned)
            } else {
                expression
            }
        };
        // 只抄体里用到的头局部（连同它们读的前面那几个）：没人读的那句读不能留着——它可能抛异常，死代码删除也不敢删它。
        let rest_counts = StructuredExpressionWalk::count_locals(&rest_block);
        let wanted_in_body: Vec<i32> = locals
            .iter()
            .copied()
            .filter(|id| rest_counts.get(id).copied().unwrap_or(0) > 0)
            .collect();
        let copied_head: Vec<StructuredStatement> = needed(&head, &wanted_in_body)
            .into_iter()
            .map(|assign| StructuredStatement::Semantic {
                statement: CoreExpressionMap::map_statement(&assign, &rename),
                evidence: assign.evidence.clone(),
            })
            .collect();
        let mut new_statements: Vec<StructuredStatement> = copied_head;
        new_statements.extend(
            rest.iter()
                .map(|statement| {
                    StructuredExpressionMap::map(
                        statement,
                        &rename,
                        None::<&fn(&SemanticStatement) -> SemanticStatement>,
                    )
                })
                .collect::<Vec<_>>(),
        );
        let new_body = with_statements(&body_block, new_statements);
        let rewritten_loop = StructuredStatement::While {
            condition: StructuredStatementFactory::negate(&substituted),
            body: Box::new(new_body),
            evidence: loop_evidence,
        };
        let after: Vec<StructuredStatement> = needed(&head, &used_after)
            .into_iter()
            .map(|assign| StructuredStatement::Semantic {
                evidence: assign.evidence.clone(),
                statement: assign,
            })
            .collect();
        Some((rewritten_loop, after))
    }

    fn fresh(&self, id: i32) -> i32 {
        let bucket = SemanticLocalRenumbering::bucket(id);
        let mut next = self.next.borrow_mut();
        let fresh = next.get(&bucket).copied().unwrap_or(id + 1);
        next.insert(bucket, fresh + 1);
        fresh
    }

    /// 按求值次序（左到右、子先于父）走到 call 之前，求过值的都只是寄存器上的值。
    fn only_registers_before(
        &self,
        expression: &Arc<SemanticExpression>,
        call: &Arc<SemanticExpression>,
    ) -> bool {
        let reached = Cell::new(false);
        fn walk(
            node: &Arc<SemanticExpression>,
            call: &Arc<SemanticExpression>,
            lambda_written: &HashSet<i32>,
            reached: &Cell<bool>,
        ) -> bool {
            if Arc::ptr_eq(node, call) {
                reached.set(true);
                return true;
            }
            for child in operands(node) {
                if !walk(&child, call, lambda_written, reached) {
                    return false;
                }
                if reached.get() {
                    return true;
                }
            }
            match &node.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Parameter { .. } => true,
                SemanticExpressionKind::Local { id, .. } => !lambda_written.contains(id),
                SemanticExpressionKind::Field {
                    key,
                    is_static: false,
                    ..
                } if key.name.as_ref() == "Length" => {
                    (key.declaring_type.namespace.as_ref() == "System"
                        && key.declaring_type.name.as_ref() == "Array")
                        || ManagedArrayType::is_array_key(&key.declaring_type)
                }
                SemanticExpressionKind::Binary { operator, .. } => !matches!(
                    operator.as_ref(),
                    "/" | "%"
                        | "/u"
                        | "%u"
                        | "sdiv"
                        | "udiv"
                        | "srem"
                        | "urem"
                        | "div.un"
                        | "rem.un"
                ),
                _ => false,
            }
        }
        walk(expression, call, &self.lambda_written, &reached) && reached.get()
    }

    fn statement(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
                ..
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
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
                        .map(|item| match item {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(self.block(body)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.block(default)),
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
                body: Box::new(self.block(body)),
                handler: Box::new(self.block(handler)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }
}

/// C# `Needed`：头里 wanted 这些局部的定义，连同它们（递归地）读到的前面那些头局部的定义，按原顺序。
fn needed(head: &[SemanticStatement], wanted: &[i32]) -> Vec<SemanticStatement> {
    let mut needed: HashSet<i32> = wanted.iter().copied().collect();
    let mut kept: Vec<SemanticStatement> = Vec::new();
    for position in (0..head.len()).rev() {
        let Some(id) = assign_target_local_id(&head[position]) else {
            continue;
        };
        if !needed.contains(&id) {
            continue;
        }
        kept.insert(0, head[position].clone());
        let Some((_, value)) = assign_parts(&head[position]) else {
            continue;
        };
        for local in CoreExpressionWalk::all(Some(&value)) {
            if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                needed.insert(*id);
            }
        }
    }
    kept
}

/// C# `InUnconditionalPrefix`。
fn in_unconditional_prefix(
    condition: &Arc<SemanticExpression>,
    head: &[SemanticStatement],
) -> bool {
    let mut reached: HashSet<i32> = prefix(condition)
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    for position in (0..head.len()).rev() {
        let Some((target, value)) = assign_parts(&head[position]) else {
            return false;
        };
        let Some(id) = target_local_id_arc(&target) else {
            return false;
        };
        if !reached.contains(&id) {
            if cannot_throw(&value) {
                continue;
            }
            return false;
        }
        for local in CoreExpressionWalk::all(Some(&value)) {
            if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                reached.insert(*id);
            }
        }
    }
    true
}

fn prefix(expression: &Arc<SemanticExpression>) -> Vec<Arc<SemanticExpression>> {
    match &expression.kind {
        SemanticExpressionKind::Binary { operator, left, .. }
            if matches!(operator.as_ref(), "&&" | "||" | "??") =>
        {
            prefix(left)
        }
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
            prefix(operand)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ssa.select" | "select" | "cselect")
            && !arguments.is_empty() =>
        {
            prefix(&Arc::new(arguments[0].clone()))
        }
        _ => CoreExpressionWalk::all(Some(expression)),
    }
}

/// C# `HasHeapOrCallRead`。
fn has_heap_or_call_read(expression: &Arc<SemanticExpression>) -> bool {
    CoreExpressionWalk::all(Some(expression)).iter().any(|node| {
        matches!(
            node.kind,
            SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::Dereference { .. }
        )
    })
}

/// C# `IsPlainCall`：一次调用，不按地址交出局部。
/// NOTE(port): C# `ParameterTypes.IsDefault` 在 Rust 侧为零长 `Arc<[…]>`；
/// `IsDefault || !Any(ManagedByRef)` 与 `!Any(ManagedByRef)` 等价（空集 Any 为假）。
fn is_plain_call(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Call {
        parameter_types, ..
    } = &expression.kind
    else {
        return false;
    };
    !parameter_types
        .iter()
        .any(|ty| matches!(ty, TypeConstraint::ManagedByRef { .. }))
}

/// C# `Operands`（OnlyRegistersBefore 内）。
fn operands(node: &Arc<SemanticExpression>) -> Vec<Arc<SemanticExpression>> {
    match &node.kind {
        SemanticExpressionKind::Binary { left, right, .. } => {
            vec![left.clone(), right.clone()]
        }
        SemanticExpressionKind::Unary { operand, .. } => vec![operand.clone()],
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => vec![receiver.clone()],
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } => {
            if !extra_indices.is_empty() {
                let mut out = vec![array.clone(), index.clone()];
                out.extend(extra_indices.iter().map(|item| Arc::new(item.clone())));
                out
            } else if let Some(second) = second {
                vec![array.clone(), index.clone(), second.clone()]
            } else {
                vec![array.clone(), index.clone()]
            }
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            let mut out = Vec::new();
            if let Some(receiver) = receiver {
                out.push(receiver.clone());
            }
            out.extend(arguments.iter().map(|argument| Arc::new(argument.clone())));
            out
        }
        SemanticExpressionKind::NewObject { arguments, .. } => arguments
            .iter()
            .map(|argument| Arc::new(argument.clone()))
            .collect(),
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
            .iter()
            .map(|argument| Arc::new(argument.clone()))
            .collect(),
        _ => Vec::new(),
    }
}

/// C# `CannotThrow`：不会抛的读：常量、形参、局部、this 的实例字段（静态字段可能触发 .cctor）。
fn cannot_throw(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Local { .. } => true,
        SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            ..
        } => matches!(
            &receiver.kind,
            SemanticExpressionKind::Parameter { index, .. } if *index < 0
        ),
        _ => false,
    }
}

/// C# `IsPure`。
fn is_pure(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Field { receiver, .. } => match receiver {
            None => true,
            Some(receiver) => is_pure(receiver),
        },
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } => {
            is_pure(array)
                && is_pure(index)
                && second.as_ref().is_none_or(|second| is_pure(second))
                && extra_indices.iter().all(is_pure)
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } if KnownPureCalls::is_pure(expression) || KnownPureCalls::is_read_only(expression) => {
            (receiver.is_none() || receiver.as_ref().is_some_and(|receiver| is_pure(receiver)))
                && arguments.iter().all(is_pure)
        }
        SemanticExpressionKind::Call { receiver, .. } => {
            InlinedAccessorPurity::is_pure_load(expression)
                && receiver.as_ref().is_some_and(|receiver| is_pure(receiver))
        }
        SemanticExpressionKind::Unary { operator, operand } => {
            !matches!(
                operator.as_ref(),
                "as" | "cast"
                    | "unbox"
                    | "unbox_any"
                    | "checked_cast"
                    | "*"
                    | "deref"
                    | "box"
                    | "++"
                    | "--"
                    | "post++"
                    | "post--"
                    | "pre_inc"
                    | "post_inc"
                    | "pre_dec"
                    | "post_dec"
                    | "&"
                    | "ref"
                    | "out"
                    | "byref"
            ) && !operator.to_ascii_lowercase().contains("addr")
                && is_pure(operand)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            !matches!(
                operator.as_ref(),
                "/" | "%"
                    | "/u"
                    | "%u"
                    | "sdiv"
                    | "udiv"
                    | "srem"
                    | "urem"
                    | "div.un"
                    | "rem.un"
            ) && is_pure(left)
                && is_pure(right)
        }
        _ => false,
    }
}

/// C# `Breaks`：体里本循环的 break（内层循环、switch 里的不算）。
fn breaks(statement: &StructuredStatement) -> i32 {
    match statement {
        StructuredStatement::Break { .. } => 1,
        StructuredStatement::Block { statements, .. } => statements.iter().map(breaks).sum(),
        StructuredStatement::If {
            then, otherwise, ..
        } => breaks(then) + otherwise.as_ref().map_or(0, |otherwise| breaks(otherwise)),
        StructuredStatement::Using { body, .. } => breaks(body),
        StructuredStatement::Try { body, .. } => {
            breaks(body)
                + statement
                    .try_all_catches()
                    .iter()
                    .map(|clause| breaks(&clause.body))
                    .sum::<i32>()
                + statement
                    .try_effective_finally()
                    .map_or(0, |finally| breaks(&finally))
        }
        _ => 0,
    }
}

/// C# `Jumps`：循环里有标签 / goto / 外跳 goto case：别处可能跳进来或跳出。
fn jumps(statement: &StructuredStatement, inside_switch: bool) -> bool {
    match statement {
        StructuredStatement::Label { .. } | StructuredStatement::Goto { .. } => true,
        StructuredStatement::GotoCase { .. } => !inside_switch,
        StructuredStatement::Block { statements, .. } => statements
            .iter()
            .any(|child| jumps(child, inside_switch)),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            jumps(then, inside_switch)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| jumps(otherwise, inside_switch))
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => jumps(body, inside_switch),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| match item {
                StructuredStatement::SwitchCase { body, .. } => jumps(body, true),
                _ => false,
            }) || jumps(default, true)
        }
        StructuredStatement::Try { body, .. } => {
            jumps(body, inside_switch)
                || statement
                    .try_all_catches()
                    .iter()
                    .any(|clause| jumps(&clause.body, inside_switch))
                || statement
                    .try_effective_finally()
                    .is_some_and(|finally| jumps(&finally, inside_switch))
        }
        _ => false,
    }
}

fn lambda_reads(statement: &StructuredStatement, locals: &[i32]) -> bool {
    StructuredExpressionWalk::all(statement)
        .iter()
        .filter(|expression| matches!(expression.kind, SemanticExpressionKind::Lambda { .. }))
        .any(|lambda| {
            let SemanticExpressionKind::Lambda {
                body,
                structured_body,
                ..
            } = &lambda.kind
            else {
                return false;
            };
            let reads_body = body
                .iter()
                .flat_map(CoreExpressionWalk::all_statement)
                .any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if locals.contains(id))
                });
            let reads_structured = structured_body.as_ref().is_some_and(|structured| {
                StructuredExpressionWalk::all(structured)
                    .iter()
                    .any(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if locals.contains(id))
                    })
            });
            reads_body || reads_structured
        })
}

/// 一句整句赋值拆 (target, value)；非赋值给 None。
fn assign_parts(
    statement: &SemanticStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    Some((target.clone(), value.clone()))
}

fn assign_target_local_id(statement: &SemanticStatement) -> Option<i32> {
    let (target, _) = assign_parts(statement)?;
    target_local_id_arc(&target)
}

fn target_local_id_arc(expression: &Arc<SemanticExpression>) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// 块内语句切片；非 Block 按空片处理，本趟调用点恒为块。
fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

/// C# `block with { Statements = ... }`：保留原块证据。
fn with_statements(
    block: &StructuredStatement,
    statements: Vec<StructuredStatement>,
) -> StructuredStatement {
    match block {
        StructuredStatement::Block { evidence, .. } => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        },
        _ => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: block.evidence().clone(),
        },
    }
}
