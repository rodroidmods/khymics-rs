//! Port of `Khymics.Decompiler/Structuring/StructuredLatchReloadPass.cs` (289 lines):
//! 循环头上的读被 clang 的循环旋转拆成「循环前一份 + 回边上一份」，合回循环头：
//! `DataAds data = DataAds.data; while (true) { … data.… ; if (c) break; …; data = DataAds.data; }`
//! → `while (true) { DataAds data = DataAds.data; … }`（AdsRewardsManager / BonusLevelsManager）。
//! 体末最后几句（每次走回边之前都执行）的 `v = e` 与循环前同一块里同式的 `v = e` 是同一次求值的两份，挪到每圈开头
//! 求值取到的值相同：第一圈，循环前那份到循环入口之间只有不读写 v、不改写 e 所读的局部的局部赋值；之后每圈，上一圈末尾到这一圈开头之间
//! 什么也没有。还要求：v 在整个方法里只有这两处定义、没被取址；循环里没有本层的 continue（它回到头上，原来那条路不重读）；
//! e 只读局部 / 形参 / 字段 / 常量（没有调用、数组、运算）。几处这样的拷贝按原来的先后一起挪。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreExpressionWalk, SemanticStatement, SemanticStatementKind,
};

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredLatchReloadPass : IStructuredResugaringPass`。
pub struct StructuredLatchReloadPass;

impl Default for StructuredLatchReloadPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredLatchReloadPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredLatchReloadPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut definitions: HashMap<i32, i32> = HashMap::new();
        for id in definitions_of(&body) {
            *definitions.entry(id).or_insert(0) += 1;
        }

        let rewriter = Rewriter {
            definitions,
            taken: taken(&body),
        };
        Box::new(rewriter.block(&body))
    }
}

/// C# `Definitions`：树里每一次对局部的整句定义（赋值、for 初值 / 步进、foreach / using / catch 的变量）。
fn definitions_of(root: &StructuredStatement) -> Vec<i32> {
    let mut found = Vec::new();
    visit(root, &mut found);
    found
}

fn visit(current: &StructuredStatement, found: &mut Vec<i32>) {
    match current {
        StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, .. },
                    ..
                },
            ..
        } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {
            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                found.push(*id);
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                visit(child, found);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            visit(then, found);
            if let Some(otherwise) = otherwise {
                visit(otherwise, found);
            }
        }
        StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
            visit(body, found);
        }
        StructuredStatement::For {
            initializer,
            iterator,
            body,
            evidence,
            ..
        } => {
            visit(
                &StructuredStatement::Semantic {
                    statement: initializer.clone(),
                    evidence: evidence.clone(),
                },
                found,
            );
            visit(
                &StructuredStatement::Semantic {
                    statement: iterator.clone(),
                    evidence: evidence.clone(),
                },
                found,
            );
            visit(body, found);
        }
        StructuredStatement::ForEach { item, body, .. } => {
            if let Some(element) = item
                && let SemanticExpressionKind::Local { id, .. } = &element.kind
            {
                found.push(*id);
            }
            visit(body, found);
        }
        StructuredStatement::Using { resource, body, .. } => {
            if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                found.push(*id);
            }
            visit(body, found);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for arm in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = arm {
                    visit(body, found);
                }
            }
            visit(default, found);
        }
        StructuredStatement::Try {
            body,
            handler,
            exception,
            ..
        } => {
            if let Some(exception) = exception
                && let SemanticExpressionKind::Local { id, .. } = &exception.kind
            {
                found.push(*id);
            }
            visit(body, found);
            visit(handler, found);
        }
        _ => {}
    }
}

/// C# `Taken`：取址 / ref / out 交出去的局部，以及 lambda 里提到的局部（都可能被别处改写）。
fn taken(root: &StructuredStatement) -> HashSet<i32> {
    let mut out = HashSet::new();
    for expression in StructuredExpressionWalk::all(root) {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "&" | "ref" | "out") =>
            {
                if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                    out.insert(*id);
                }
            }
            SemanticExpressionKind::Lambda { .. } => {
                for local in CoreExpressionWalk::all(Some(&expression)) {
                    if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                        out.insert(*id);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

struct Rewriter {
    definitions: HashMap<i32, i32>,
    taken: HashSet<i32>,
}

impl Rewriter {
    fn block(&self, block: &StructuredStatement) -> StructuredStatement {
        let original = statements_of(block);
        let mut statements: Vec<StructuredStatement> = original
            .iter()
            .map(|statement| self.statement(statement))
            .collect();
        let mut changed = statements.as_slice() != original;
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
            let Some((hoisted_loop, removed)) = self.hoist(&statements, index as usize, &loop_stmt)
            else {
                index += 1;
                continue;
            };
            statements[index as usize] = hoisted_loop;
            let mut descending = removed.clone();
            descending.sort_by(|a, b| b.cmp(a));
            for removed_at in descending {
                statements.remove(removed_at);
                index -= 1;
            }
            changed = true;
            index += 1;
        }

        if changed {
            with_statements(block, statements)
        } else {
            block.clone()
        }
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

    fn hoist(
        &self,
        siblings: &[StructuredStatement],
        at: usize,
        loop_stmt: &StructuredStatement,
    ) -> Option<(StructuredStatement, Vec<usize>)> {
        let (condition, body_block, loop_evidence) = match loop_stmt {
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => (condition.clone(), (**body).clone(), evidence.clone()),
            _ => return None,
        };
        let body = statements_of(&body_block).to_vec();
        let mut start = body.len();
        while start > 0 && reload(&body[start - 1]).is_some() {
            start -= 1;
        }

        if start == body.len() || start == 0 || contains_own_continue(&body) {
            return None;
        }

        let tail: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = body[start..]
            .iter()
            .map(|statement| reload(statement).expect("checked above"))
            .collect();
        let mut ids: HashSet<i32> = HashSet::new();
        for (local, _) in &tail {
            if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                ids.insert(*id);
            }
        }
        if ids.len() != tail.len() {
            return None;
        }

        // 每个 v 在整个方法里只有两处定义（循环前那一句、体末这一句），没被取址。循环之后的读不影响：
        // while (true) 一定先执行挪到头上的这句再走到任何 break，出循环时 v 仍是最后一圈开头取到的那份。
        for (local, _) in &tail {
            let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                return None;
            };
            if self.definitions.get(id).copied().unwrap_or(0) != 2
                || self.taken.contains(id)
                || defines(&body[..start], *id)
            {
                return None;
            }
        }

        // 循环前：倒着找同式的定义（与体末同序），中间只许不碰 v、不改写 e 所读局部的局部赋值。
        let mut reads: HashSet<i32> = HashSet::new();
        for (_, value) in &tail {
            for node in CoreExpressionWalk::all(Some(value)) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    reads.insert(*id);
                }
            }
        }
        let mut removed: Vec<usize> = Vec::new();
        let mut next: i64 = tail.len() as i64 - 1;
        let mut index: i64 = at as i64 - 1;
        while index >= 0 && next >= 0 {
            let sibling = &siblings[index as usize];
            if let Some((earlier_local, earlier_value)) = reload(sibling)
                && let SemanticExpressionKind::Local { id: earlier_id, .. } = &earlier_local.kind
                && *earlier_id
                    == match &tail[next as usize].0.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!("checked above"),
                    }
                && StructuralEquality::equal_expression(&earlier_value, &tail[next as usize].1)
            {
                removed.push(index as usize);
                next -= 1;
                index -= 1;
                continue;
            }

            if !quiet(sibling, &ids, &reads) {
                return None;
            }
            index -= 1;
        }

        if next >= 0 {
            return None;
        }

        let mut new_statements: Vec<StructuredStatement> = body[start..].to_vec();
        new_statements.extend(body[..start].iter().cloned());
        Some((
            StructuredStatement::While {
                condition,
                body: Box::new(with_statements(&body_block, new_statements)),
                evidence: loop_evidence,
            },
            removed,
        ))
    }
}

/// C# `Reload`：体末 / 循环前的一句 `v = e`：v 是普通局部，e 只读局部 / 形参 / 字段 / 常量。
fn reload(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        ..
    } = statement
    else {
        return None;
    };
    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) || !readable(value) {
        return None;
    }
    Some((target.clone(), value.clone()))
}

fn readable(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Constant { value, .. } => !matches!(value, ConstValue::Str(_)),
        SemanticExpressionKind::Field { receiver: None, .. } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => readable(receiver),
        _ => false,
    }
}

/// C# `Quiet`：循环前夹着的一句：给别的局部赋一个可读值（不碰 v、不改写 e 读的局部），或声明占位。
fn quiet(statement: &StructuredStatement, ids: &HashSet<i32>, reads: &HashSet<i32>) -> bool {
    let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        ..
    } = statement
    else {
        return false;
    };
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return false;
    };
    if ids.contains(id) || reads.contains(id) {
        return false;
    }
    let value_ok = readable(value)
        || matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                ..
            } if matches!(name.as_ref(), "Uninitialized" | "Default") && arguments.is_empty()
        );
    value_ok
        && !CoreExpressionWalk::all(Some(value))
            .iter()
            .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if ids.contains(id)))
}

/// C# `Defines`：这些语句里对局部 id 的整句赋值。
fn defines(statements: &[StructuredStatement], id: i32) -> bool {
    statements
        .iter()
        .any(|statement| definitions_of(statement).contains(&id))
}

/// C# `ContainsOwnContinue`：作用于这层循环的 continue（不进内层循环；switch / try / using 里的照算）。
fn contains_own_continue(statements: &[StructuredStatement]) -> bool {
    statements.iter().any(|statement| match statement {
        StructuredStatement::Continue { .. } => true,
        StructuredStatement::Block { statements, .. } => contains_own_continue(statements),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            contains_own_continue(statements_of(then))
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| contains_own_continue(statements_of(otherwise)))
        }
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| match item {
                StructuredStatement::SwitchCase { body, .. } => {
                    contains_own_continue(statements_of(body))
                }
                _ => false,
            }) || contains_own_continue(statements_of(default))
        }
        StructuredStatement::Try { body, handler, .. } => {
            contains_own_continue(statements_of(body))
                || contains_own_continue(statements_of(handler))
        }
        StructuredStatement::Using { body, .. } => contains_own_continue(statements_of(body)),
        StructuredStatement::Label { .. } | StructuredStatement::Goto { .. } => true,
        _ => false,
    })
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
