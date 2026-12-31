//! Port of `Khymics.Decompiler/Structuring/StructuredGotoLatchLoopPass.cs` (1301 lines):
//! 归约失败后的 counted for：`L: 体; i = i+1 / t+1; if (i < n) goto L`。
//! il2cpp（2020–6000）把源码 `for (i = 0; i < Length; i++)` 编成入口
//! 守卫 + 体末步进 + 回边；切边超时或循环里夹 try 时整方法摊成 goto。
//! 按标签图收回 for，不绑脚本、类型名或 Unity 版本。
//!
//! switch 臂常被铺在 latch 后面、甚至包住循环的 if 后面。那些尾巴只跳回
//! 步进标签，一并收进循环体，`goto latch` 改成 continue。
//! 循环出口 `return` 有时夹在 latch 和这些臂之间；出口必须留在 for
//! 外面，否则 SharedGotoTail 会把 return 后的 goto 当死代码抄走再删标签体。
//! 后面紧挨的独立循环不能算同一圈：它们自己也是闭集，吞进去会无限套 for。
//! 步进和回边 if 之间如果还有循环体（先 `i++` 再写 `a[i]`），
//! 不能收成头测试的 for，否则第一圈用的是步进前的值。那种按
//! `do { … } while (cond)` 收回，条件和体的顺序跟 ARM64 回边一致，
//! 不绑脚本或 Unity 版本。
//!
//! NOTE(port): C# `ReferenceEquals` 判「副本同一对象」（RemainderStealsSiblingTails）
//! 在 Rust 值语义下以结构相等表达；其余引用身份（GotoSites 的 Loop 归属、
//! 条件代入的 Call 节点不在本趟）均在同一棵原树上按指针比较。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreExpressionWalk,
    SemanticStatement, SemanticStatementKind, SyntheticNoreturn,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_jump_scopes::{FreeJumps, JumpScope};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredGotoLatchLoopPass : IControlFlowRewrite`。
pub struct StructuredGotoLatchLoopPass;

impl Default for StructuredGotoLatchLoopPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredGotoLatchLoopPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredGotoLatchLoopPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let run = Runner {
            read_locals: Some(read_locals(&body)),
        };
        Box::new(run.recover(&run.rewrite_nested_block(&body)))
    }
}

impl IControlFlowRewrite for StructuredGotoLatchLoopPass {}

struct Runner {
    /// C# `readLocals`：本方法体里被读过的局部（不算整句赋值的目标）。
    read_locals: Option<HashSet<i32>>,
}

/// C# `Latch` 记录（私有）。
struct Latch {
    if_index: usize,
    range_start: usize,
    step_index: usize,
    label: Option<Arc<str>>,
    step: SemanticStatement,
    iterator: Arc<SemanticExpression>,
    condition: Arc<SemanticExpression>,
    back_edge_copies: Vec<StructuredStatement>,
    evidence: EvidenceSet,
}

/// C# `ReadLocals`。
fn read_locals(body: &StructuredStatement) -> HashSet<i32> {
    let mut mentioned: HashMap<i32, i32> = HashMap::new();
    count_mentions(body, &mut mentioned);
    mentioned.into_keys().collect()
}

// 局部作为右值 / 条件 / 下标等被读的次数；整句赋值的局部目标不算读（for 的步进目标保守地算）。
fn count_mentions(statement: &StructuredStatement, mentioned: &mut HashMap<i32, i32>) {
    if let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        ..
    } = statement
        && matches!(target.kind, SemanticExpressionKind::Local { .. })
    {
        count_reads(value, mentioned);
        return;
    }

    if let StructuredStatement::Semantic { statement, .. } = statement {
        for node in CoreExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                *mentioned.entry(*id).or_insert(0) += 1;
            }
        }
        return;
    }

    let mut shallow: Vec<Arc<SemanticExpression>> = Vec::new();
    match statement {
        StructuredStatement::If { condition, .. } => shallow.push(condition.clone()),
        StructuredStatement::While { condition, .. }
        | StructuredStatement::DoWhile { condition, .. } => shallow.push(condition.clone()),
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            ..
        } => {
            if let Some((_, value)) = assign_parts(initializer) {
                shallow.push(value);
            }
            shallow.push(condition.clone());
            if let Some((_, value)) = assign_parts(iterator) {
                shallow.push(value);
            }
            if let Some((target, _)) = assign_parts(initializer) {
                shallow.push(target);
            }
            if let Some((target, _)) = assign_parts(iterator) {
                shallow.push(target);
            }
        }
        StructuredStatement::ForEach {
            item, collection, ..
        } => {
            shallow.push(collection.clone());
            if let Some(item) = item {
                shallow.push(item.clone());
            }
        }
        StructuredStatement::Using {
            resource,
            initializer,
            ..
        } => {
            shallow.push(initializer.clone());
            shallow.push(resource.clone());
        }
        StructuredStatement::Switch {
            selector, cases, ..
        } => {
            shallow.push(selector.clone());
            for item in cases.iter() {
                if let StructuredStatement::SwitchCase { matches, .. } = item {
                    for matched in matches.iter() {
                        shallow.push(Arc::new(matched.clone()));
                    }
                }
            }
        }
        StructuredStatement::Try {
            exception: Some(exception),
            ..
        } => shallow.push(exception.clone()),
        _ => {}
    }
    for expression in &shallow {
        count_reads(expression, mentioned);
    }

    for (child, _) in JumpScope::children(statement, JumpScope::root(None)) {
        for item in statements_of(child) {
            count_mentions(item, mentioned);
        }
    }
}

fn count_reads(expression: &SemanticExpression, mentioned: &mut HashMap<i32, i32>) {
    let owned = Arc::new(expression.clone());
    for node in CoreExpressionWalk::all(Some(&owned)) {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
            *mentioned.entry(*id).or_insert(0) += 1;
        }
    }
}

impl Runner {
    /// C# `DeadBackEdgeCopies`：回边 if 里 goto 头之前的语句都是「目标局部在整个方法里没人读」的
    /// 局部 / 常量拷贝：收成 for 时自然回边上丢掉它们、continue 处提前执行它们都看不出差别。
    fn dead_back_edge_copies(&self, copies: &[StructuredStatement]) -> bool {
        copies.iter().all(|copy| {
            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } = copy
            else {
                return false;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                return false;
            };
            if !matches!(
                value.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Constant { .. }
            ) {
                return false;
            }
            match &self.read_locals {
                Some(read) => !read.contains(id),
                None => false,
            }
        })
    }

    fn rewrite_nested_block(&self, block: &StructuredStatement) -> StructuredStatement {
        let mapped: Vec<StructuredStatement> = statements_of(block)
            .iter()
            .map(|statement| self.rewrite_nested(statement))
            .collect();
        StructuredBlocks::flatten(&StructuredStatementFactory::block(mapped))
    }

    fn rewrite_nested(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.rewrite_nested_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.rewrite_nested_block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.rewrite_nested_block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
                ..
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.rewrite_nested_block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.rewrite_nested_block(body)),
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
                body: Box::new(self.rewrite_nested_block(body)),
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
                body: Box::new(self.rewrite_nested_block(body)),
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
                body: Box::new(self.rewrite_nested_block(body)),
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
                                body: Box::new(self.rewrite_nested_block(body)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.rewrite_nested_block(default)),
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
                body: Box::new(self.rewrite_nested_block(body)),
                handler: Box::new(self.rewrite_nested_block(handler)),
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

    fn recover(&self, body: &StructuredStatement) -> StructuredStatement {
        self.recover_with_uses(body, count_gotos(body))
    }

    fn recover_with_uses(
        &self,
        body: &StructuredStatement,
        uses: HashMap<String, i32>,
    ) -> StructuredStatement {
        let mut statements: Vec<StructuredStatement> = statements_of(body).to_vec();
        self.recover_list(&mut statements, uses);
        StructuredStatementFactory::block(statements)
    }

    fn recover_list(&self, statements: &mut Vec<StructuredStatement>, uses: HashMap<String, i32>) {
        let mut uses = uses;
        let mut rounds = 0;
        // C#: limit = Math.Max(8, statements.Count + 4)
        let limit = (statements.len() + 4).max(8);
        while self.try_recover_once(statements, &uses) {
            rounds += 1;
            if rounds >= limit {
                break;
            }
            uses = count_gotos(&StructuredStatementFactory::block(statements.clone()));
        }

        for index in 0..statements.len() {
            let current = statements[index].clone();
            statements[index] = self.recover_nested(&current, &uses);
        }
    }

    fn recover_nested(
        &self,
        statement: &StructuredStatement,
        uses: &HashMap<String, i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.recover_with_uses(statement, uses.clone()),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.recover_with_uses(then, uses.clone())),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.recover_with_uses(otherwise, uses.clone()))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
                ..
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.recover_with_uses(body, uses.clone())),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.recover_with_uses(body, uses.clone())),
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
                body: Box::new(self.recover_with_uses(body, uses.clone())),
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
                body: Box::new(self.recover_with_uses(body, uses.clone())),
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
                body: Box::new(self.recover_with_uses(body, uses.clone())),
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
                                body: Box::new(self.recover_with_uses(body, uses.clone())),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.recover_with_uses(default, uses.clone())),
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
                body: Box::new(self.recover_with_uses(body, uses.clone())),
                handler: Box::new(self.recover_with_uses(handler, uses.clone())),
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

    fn try_recover_once(
        &self,
        statements: &mut Vec<StructuredStatement>,
        uses: &HashMap<String, i32>,
    ) -> bool {
        if self.try_recover_in_list(statements, uses, &[]) {
            return true;
        }

        for index in 0..statements.len() {
            let tails = sibling_tails(statements, index + 1);
            if tails.is_empty() || !detachable_tails(statements, index + 1, &tails) {
                continue;
            }

            // If.Then
            let then_attempt = match &statements[index] {
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } => Some((
                    condition.clone(),
                    (**then).clone(),
                    otherwise.clone(),
                    evidence.clone(),
                )),
                _ => None,
            };
            if let Some((condition, then, otherwise, evidence)) = then_attempt
                && let Some((then_body, consumed)) =
                    self.try_recover_in_container(&then, &tails, uses)
            {
                statements[index] = StructuredStatement::If {
                    condition,
                    then: Box::new(then_body),
                    otherwise,
                    evidence,
                };
                let start = index + 1 + leading_transfers(statements, index + 1);
                statements.drain(start..start + consumed);
                return true;
            }

            // If.Else
            let else_attempt = match &statements[index] {
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise: Some(otherwise),
                    evidence,
                } => Some((
                    condition.clone(),
                    then.clone(),
                    (**otherwise).clone(),
                    evidence.clone(),
                )),
                _ => None,
            };
            if let Some((condition, then, otherwise_block, evidence)) = else_attempt
                && let Some((else_body, consumed)) =
                    self.try_recover_in_container(&otherwise_block, &tails, uses)
            {
                statements[index] = StructuredStatement::If {
                    condition,
                    then,
                    otherwise: Some(Box::new(else_body)),
                    evidence,
                };
                let start = index + 1 + leading_transfers(statements, index + 1);
                statements.drain(start..start + consumed);
                return true;
            }

            // Try.Body
            let try_attempt = match &statements[index] {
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
                } => Some((
                    (**body).clone(),
                    handler.clone(),
                    evidence.clone(),
                    exception.clone(),
                    catch_type.clone(),
                    *is_finally,
                    catches.clone(),
                    finally.clone(),
                    *is_fault,
                )),
                _ => None,
            };
            if let Some((
                try_body_block,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            )) = try_attempt
                && let Some((try_body, consumed)) =
                    self.try_recover_in_container(&try_body_block, &tails, uses)
            {
                statements[index] = StructuredStatement::Try {
                    body: Box::new(try_body),
                    handler,
                    evidence,
                    exception,
                    catch_type,
                    is_finally,
                    catches,
                    finally,
                    is_fault,
                };
                let start = index + 1 + leading_transfers(statements, index + 1);
                statements.drain(start..start + consumed);
                return true;
            }
        }

        false
    }

    fn try_recover_in_container(
        &self,
        container: &StructuredStatement,
        tails: &[StructuredStatement],
        uses: &HashMap<String, i32>,
    ) -> Option<(StructuredStatement, usize)> {
        let mut statements: Vec<StructuredStatement> = statements_of(container).to_vec();
        statements.extend(tails.iter().cloned());
        if !self.try_recover_in_list(&mut statements, uses, tails) {
            return None;
        }
        Some((StructuredStatementFactory::block(statements), tails.len()))
    }

    fn try_recover_in_list(
        &self,
        statements: &mut Vec<StructuredStatement>,
        uses: &HashMap<String, i32>,
        extra_tails: &[StructuredStatement],
    ) -> bool {
        for header_index in 0..statements.len() {
            let (header_name, header_evidence) = match &statements[header_index] {
                StructuredStatement::Label { name, evidence } => (name.clone(), evidence.clone()),
                _ => continue,
            };
            let Some(latch) = try_find_latch(statements, header_index, &header_name) else {
                continue;
            };
            let header_stmt = StructuredStatement::Label {
                name: header_name.clone(),
                evidence: header_evidence.clone(),
            };
            let Some((count, emitted)) = self.try_emit_loop(
                statements,
                header_index,
                &header_stmt,
                &latch,
                uses,
                extra_tails,
            ) else {
                continue;
            };
            statements.drain(header_index..header_index + count);
            for (offset, item) in emitted.into_iter().enumerate() {
                statements.insert(header_index + offset, item);
            }
            return true;
        }
        false
    }

    fn try_emit_loop(
        &self,
        statements: &[StructuredStatement],
        header_index: usize,
        header: &StructuredStatement,
        latch: &Latch,
        uses: &HashMap<String, i32>,
        extra_tails: &[StructuredStatement],
    ) -> Option<(usize, Vec<StructuredStatement>)> {
        if has_real_gap(statements, latch) {
            return self.try_emit_gap_do_while(
                statements,
                header_index,
                header,
                latch,
                uses,
                extra_tails,
            );
        }
        let (header_name, header_evidence) = match header {
            StructuredStatement::Label { name, evidence } => (name.clone(), evidence.clone()),
            _ => return None,
        };
        let body: Vec<StructuredStatement> =
            statements[header_index + 1..latch.range_start].to_vec();
        let post: Vec<StructuredStatement> = statements[latch.if_index + 1..].to_vec();
        let mut cluster: HashSet<String> = HashSet::new();
        cluster.insert(header_name.to_string());
        if let Some(label) = &latch.label {
            cluster.insert(label.to_string());
        }

        // 只认循环体里已经发出的标签。把整个方法的标签都算进圈，
        // 尾巴里跳到尚未发出的块时 TailsBelongToLoop 会整段拒绝，
        // 已发出的 switch 臂也被扔到 for 外面。
        add_labels(&body, &mut cluster);
        let mut pre_header: HashSet<String> = HashSet::new();
        add_labels(&statements[..header_index], &mut pre_header);
        let (tails, remainder) = split_loop_tails(&post, &cluster, &pre_header);
        if !latch_uses_covered(latch.label.as_deref(), &body, &tails, uses)
            || remainder_steals_sibling_tails(&remainder, extra_tails)
        {
            return None;
        }

        // 体里属于外层循环 / switch 的 break / continue 包进新 for 就改跳 for 了。
        // 内层循环里的 goto latch 改成 continue 会绑到内层循环；那种情况都不收。
        // 回边 if 里 goto 头之前的语句（外层头抄过来的内层计数器复位之类）在 for 的自然回边上
        // 没处放，收成 for 就丢了；除非它们是没人读的死拷贝，否则不收。
        let mut loop_body_statements: Vec<StructuredStatement> = body.clone();
        loop_body_statements.extend(tails.iter().cloned());
        let loop_body = StructuredStatementFactory::block(loop_body_statements);
        let latch_site_conflict = match &latch.label {
            Some(latch_label) => {
                let marker = &loop_body as *const StructuredStatement as usize;
                JumpScope::goto_sites(&loop_body, JumpScope::root(Some(marker)), latch_label)
                    .iter()
                    .any(|site| site.loop_ != Some(marker))
            }
            None => false,
        };
        if !self.dead_back_edge_copies(&latch.back_edge_copies)
            || FreeJumps::of(&loop_body).any()
            || latch_site_conflict
        {
            return None;
        }

        let rewritten = rewrite_latch_continues(
            &loop_body,
            latch.label.as_deref(),
            &latch.back_edge_copies,
            &latch.evidence,
        );
        let initializer = find_initializer(statements, header_index, &header_name, &latch.iterator);
        let loop_stmt = StructuredStatement::For {
            initializer,
            condition: latch.condition.clone(),
            iterator: latch.step.clone(),
            body: Box::new(rewritten),
            evidence: header_evidence.union(&latch.evidence),
            extra_initializers: Arc::from(Vec::<SemanticStatement>::new()),
            extra_iterators: Arc::from(Vec::<SemanticStatement>::new()),
        };
        let exit = latch_exit(&statements[latch.if_index]);
        let mut emitted = vec![header.clone(), loop_stmt];
        emitted.extend(exit);
        emitted.extend(remainder);
        let count = statements.len() - header_index;
        Some((count, emitted))
    }

    fn try_emit_gap_do_while(
        &self,
        statements: &[StructuredStatement],
        header_index: usize,
        header: &StructuredStatement,
        latch: &Latch,
        uses: &HashMap<String, i32>,
        extra_tails: &[StructuredStatement],
    ) -> Option<(usize, Vec<StructuredStatement>)> {
        let (header_name, header_evidence) = match header {
            StructuredStatement::Label { name, evidence } => (name.clone(), evidence.clone()),
            _ => return None,
        };
        if let Some(latch_label) = &latch.label
            && latch_label.as_ref() != header_name.as_ref()
        {
            return None;
        }

        let mut body: Vec<StructuredStatement> =
            statements[header_index + 1..latch.if_index].to_vec();
        let post: Vec<StructuredStatement> = statements[latch.if_index + 1..].to_vec();
        let mut cluster: HashSet<String> = HashSet::new();
        cluster.insert(header_name.to_string());
        add_labels(&body, &mut cluster);
        let mut pre_header: HashSet<String> = HashSet::new();
        add_labels(&statements[..header_index], &mut pre_header);
        let (tails, remainder) = split_loop_tails(&post, &cluster, &pre_header);
        if !tails.is_empty()
            || remainder_steals_sibling_tails(&remainder, extra_tails)
            || FreeJumps::of_statements(body.iter()).any()
        {
            return None;
        }

        if !latch.back_edge_copies.is_empty() {
            body.push(StructuredStatement::If {
                condition: latch.condition.clone(),
                then: Box::new(StructuredStatementFactory::block(
                    latch.back_edge_copies.clone(),
                )),
                otherwise: None,
                evidence: latch.evidence.clone(),
            });
        }

        let loop_stmt = StructuredStatement::DoWhile {
            body: Box::new(StructuredStatementFactory::block(body)),
            condition: latch.condition.clone(),
            evidence: header_evidence.union(&latch.evidence),
        };
        let exit = latch_exit(&statements[latch.if_index]);
        let listed = count_gotos(&StructuredStatementFactory::block(statements.to_vec()));
        let known = listed
            .get(header_name.as_ref())
            .copied()
            .unwrap_or(0)
            .max(uses.get(header_name.as_ref()).copied().unwrap_or(0));
        let mut emitted = Vec::new();
        if known > 1 {
            emitted.push(header.clone());
        }
        emitted.push(loop_stmt);
        emitted.extend(exit);
        emitted.extend(remainder);
        let count = statements.len() - header_index;
        Some((count, emitted))
    }
}

/// C# `DetachableTails`。
fn detachable_tails(
    statements: &[StructuredStatement],
    start: usize,
    tails: &[StructuredStatement],
) -> bool {
    if leading_transfers(statements, start) == 0
        && !StructuredContinuation::always_transfers(&statements[start - 1])
    {
        return false;
    }
    let last = &tails[tails.len() - 1];
    StructuredContinuation::always_transfers(last)
        || matches!(
            last,
            StructuredStatement::Semantic { statement, .. }
                if SyntheticNoreturn::is_terminator(statement)
        )
}

fn leading_transfers(statements: &[StructuredStatement], start: usize) -> usize {
    let mut count = 0;
    while start + count < statements.len()
        && !matches!(statements[start + count], StructuredStatement::Label { .. })
        && StructuredContinuation::always_transfers(&statements[start + count])
    {
        count += 1;
    }
    count
}

fn sibling_tails(statements: &[StructuredStatement], start: usize) -> Vec<StructuredStatement> {
    let index = start + leading_transfers(statements, start);
    if index >= statements.len() {
        Vec::new()
    } else {
        statements[index..].to_vec()
    }
}

fn try_find_latch(
    statements: &[StructuredStatement],
    header_index: usize,
    header: &str,
) -> Option<Latch> {
    let mut found: Option<Latch> = None;
    for index in header_index + 1..statements.len() {
        let (guard_condition, guard_evidence, then_block) = match &statements[index] {
            StructuredStatement::If {
                condition,
                then,
                evidence,
                ..
            } => (condition.clone(), evidence.clone(), (**then).clone()),
            _ => continue,
        };
        let Some(skip) = trailing_goto(&then_block) else {
            continue;
        };
        if skip.1 != header {
            continue;
        }
        let Some((step_index, step, iterator)) =
            try_step_before(statements, index, header, &guard_condition)
        else {
            continue;
        };
        let mut range_start = step_index;
        let mut label: Option<Arc<str>> = None;
        if step_index > 0
            && let StructuredStatement::Label { name, .. } = &statements[step_index - 1]
        {
            label = Some(name.clone());
            range_start = step_index - 1;
        }
        found = Some(Latch {
            if_index: index,
            range_start,
            step_index,
            label,
            step: step.clone(),
            iterator,
            condition: guard_condition,
            back_edge_copies: skip.0,
            evidence: guard_evidence.union(&step.evidence),
        });
    }
    found
}

fn latch_uses_covered(
    latch_label: Option<&str>,
    body: &[StructuredStatement],
    tails: &[StructuredStatement],
    uses: &HashMap<String, i32>,
) -> bool {
    let Some(latch_label) = latch_label else {
        return true;
    };
    let mut owned_statements: Vec<StructuredStatement> = body.to_vec();
    owned_statements.extend(tails.iter().cloned());
    let owned = count_gotos(&StructuredStatementFactory::block(owned_statements));
    let local = owned.get(latch_label).copied().unwrap_or(0);
    let global = uses.get(latch_label).copied().unwrap_or(0);
    local == global
}

fn split_loop_tails(
    post: &[StructuredStatement],
    cluster: &HashSet<String>,
    pre_header: &HashSet<String>,
) -> (Vec<StructuredStatement>, Vec<StructuredStatement>) {
    let mut index = 0;
    while index < post.len() && is_loop_exit(&post[index], pre_header) {
        index += 1;
    }
    let mut remainder: Vec<StructuredStatement> = post[..index].to_vec();
    let candidate: Vec<StructuredStatement> = post[index..].to_vec();
    if candidate.is_empty() || !tails_belong_to_loop(&candidate, cluster, pre_header) {
        remainder.extend(candidate);
        return (Vec::new(), remainder);
    }
    let (tails, exits) = peel_embedded_exits(&candidate, pre_header);
    remainder.extend(exits);
    (tails, remainder)
}

/// C# `PeelEmbeddedExits`。
fn peel_embedded_exits(
    candidate: &[StructuredStatement],
    pre_header: &HashSet<String>,
) -> (Vec<StructuredStatement>, Vec<StructuredStatement>) {
    let mut tails: Vec<StructuredStatement> = Vec::new();
    let mut exits: Vec<StructuredStatement> = Vec::new();
    let mut setup: Vec<StructuredStatement> = Vec::new();
    for statement in candidate.iter().cloned() {
        if is_loop_exit(&statement, pre_header) {
            exits.extend(setup.drain(..));
            exits.push(statement);
            continue;
        }
        let is_assign = matches!(
            &statement,
            StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign { .. },
                    ..
                },
                ..
            }
        );
        if is_assign
            && setup
                .iter()
                .all(|item| matches!(item, StructuredStatement::Semantic { .. }))
        {
            setup.push(statement);
            continue;
        }
        tails.extend(setup.drain(..));
        tails.push(statement);
    }
    tails.extend(setup);
    (tails, exits)
}

/// C# `IsLoopExit`。
fn is_loop_exit(statement: &StructuredStatement, pre_header: &HashSet<String>) -> bool {
    match statement {
        StructuredStatement::Semantic { statement, .. } => matches!(
            statement.kind,
            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
        ),
        StructuredStatement::Goto { target_label, .. } => {
            pre_header.contains(target_label.as_ref())
        }
        StructuredStatement::If { .. } => {
            let mut targets: HashSet<String> = HashSet::new();
            collect_goto_targets(statement, &mut targets);
            !targets.is_empty() && targets.is_subset(pre_header)
        }
        _ => false,
    }
}

fn tails_belong_to_loop(
    tails: &[StructuredStatement],
    cluster: &HashSet<String>,
    pre_header: &HashSet<String>,
) -> bool {
    let mut targets: HashSet<String> = HashSet::new();
    collect_goto_targets(
        &StructuredStatementFactory::block(tails.to_vec()),
        &mut targets,
    );
    if targets.is_empty() {
        return false;
    }
    // 臂与臂之间互跳时目标标签在尾巴里，不在 header/latch。
    // 出口跳到头标签之前的 throw/return 汇合也算同一圈。
    let mut owned: HashSet<String> = cluster.clone();
    owned.extend(pre_header.iter().cloned());
    add_labels(tails, &mut owned);
    if !targets.is_subset(&owned) {
        return false;
    }
    // 后面紧挨的独立 counted for / while(true) 自己也是闭集（见 C# 原注）。
    targets.intersection(cluster).next().is_some()
}

fn rewrite_latch_continues(
    body: &StructuredStatement,
    latch_label: Option<&str>,
    copies: &[StructuredStatement],
    evidence: &EvidenceSet,
) -> StructuredStatement {
    let Some(latch_label) = latch_label else {
        return body.clone();
    };
    let mut replacement_statements: Vec<StructuredStatement> = copies.to_vec();
    replacement_statements.push(StructuredStatement::Continue {
        evidence: evidence.clone(),
    });
    let replacement = StructuredStatementFactory::block(replacement_statements);
    replace_goto(body, latch_label, &replacement)
}

/// C# `TryStepBefore`。
fn try_step_before(
    statements: &[StructuredStatement],
    if_index: usize,
    header: &str,
    condition: &Arc<SemanticExpression>,
) -> Option<(usize, SemanticStatement, Arc<SemanticExpression>)> {
    let mut index = skip_copies(statements, if_index as i64 - 1);
    if let Some(found) = try_read_step(statements, index, condition) {
        return Some(found);
    }
    let mut skipped = 0;
    while index >= 0 && skipped < 32 {
        if !is_gap_statement(&statements[index as usize], header) {
            return None;
        }
        if !is_bound_reload(&statements[index as usize])
            && !is_phi_copy(&statements[index as usize])
        {
            skipped += 1;
        }
        index = skip_copies(statements, index - 1);
        if let Some(found) = try_read_step(statements, index, condition) {
            return Some(found);
        }
    }
    None
}

fn skip_copies(statements: &[StructuredStatement], mut index: i64) -> i64 {
    while index >= 0
        && (is_bound_reload(&statements[index as usize])
            || is_phi_copy(&statements[index as usize]))
    {
        index -= 1;
    }
    index
}

fn try_read_step(
    statements: &[StructuredStatement],
    index: i64,
    condition: &Arc<SemanticExpression>,
) -> Option<(usize, SemanticStatement, Arc<SemanticExpression>)> {
    if index < 0 {
        return None;
    }
    let statement = &statements[index as usize];
    let StructuredStatement::Semantic {
        statement: assign, ..
    } = statement
    else {
        return None;
    };
    let (target, _) = assign_parts(assign)?;
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return None;
    };
    let local_id = *id;
    if !is_step(assign, local_id) || !uses_local(condition, local_id) {
        return None;
    }
    Some((index as usize, assign.clone(), target.clone()))
}

fn has_real_gap(statements: &[StructuredStatement], latch: &Latch) -> bool {
    for index in latch.step_index + 1..latch.if_index {
        if !is_bound_reload(&statements[index]) && !is_phi_copy(&statements[index]) {
            return true;
        }
    }
    false
}

/// C# `RemainderStealsSiblingTails`。
/// NOTE(port): C# `ReferenceEquals(statement, tail)`，Rust 侧以结构相等表达（见文件头）。
fn remainder_steals_sibling_tails(
    remainder: &[StructuredStatement],
    extra_tails: &[StructuredStatement],
) -> bool {
    !extra_tails.is_empty()
        && remainder
            .iter()
            .any(|statement| extra_tails.iter().any(|tail| statement == tail))
}

fn is_gap_statement(statement: &StructuredStatement, header: &str) -> bool {
    if !matches!(
        statement,
        StructuredStatement::Semantic { .. }
            | StructuredStatement::If { .. }
            | StructuredStatement::Block { .. }
    ) {
        return false;
    }
    !contains_goto(statement, header) && !contains_outer_transfer(statement)
}

fn contains_goto(statement: &StructuredStatement, label: &str) -> bool {
    let mut targets: HashSet<String> = HashSet::new();
    collect_goto_targets(statement, &mut targets);
    targets.contains(label)
}

fn contains_outer_transfer(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Break { .. } | StructuredStatement::Continue { .. } => true,
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            contains_outer_transfer(then)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| contains_outer_transfer(otherwise))
        }
        StructuredStatement::Block { statements, .. } => {
            statements.iter().any(contains_outer_transfer)
        }
        _ => false,
    }
}

fn is_bound_reload(statement: &StructuredStatement) -> bool {
    let Some((_, value)) = assign_parts_of_structured(statement) else {
        return false;
    };
    is_pure_bound(&value)
}

fn is_phi_copy(statement: &StructuredStatement) -> bool {
    let Some((target, value)) = assign_parts_of_structured(statement) else {
        return false;
    };
    matches!(target.kind, SemanticExpressionKind::Local { .. })
        && matches!(peel(&value).kind, SemanticExpressionKind::Local { .. })
}

fn assign_parts_of_structured(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    let StructuredStatement::Semantic { statement, .. } = statement else {
        return None;
    };
    assign_parts(statement)
}

fn is_pure_bound(expression: &Arc<SemanticExpression>) -> bool {
    let peeled = peel(expression);
    if let SemanticExpressionKind::Call {
        display_name,
        receiver,
        arguments,
        ..
    } = &peeled.kind
        && is_length_or_count_name(display_name)
        && arguments.len() <= 1
        && (receiver.is_none()
            || receiver
                .as_ref()
                .is_some_and(|receiver| is_pure_bound_operand(receiver)))
        && arguments
            .iter()
            .all(|argument| is_pure_bound_operand(&Arc::new(argument.clone())))
    {
        return true;
    }
    if let SemanticExpressionKind::Field { key, receiver, .. } = &peeled.kind
        && matches!(
            key.name.as_ref(),
            "Length" | "Count" | "_size" | "m_stringLength"
        )
    {
        return receiver.is_none()
            || receiver
                .as_ref()
                .is_some_and(|receiver| is_pure_bound_operand(receiver));
    }
    false
}

fn is_pure_bound_operand(expression: &Arc<SemanticExpression>) -> bool {
    let peeled = peel(expression);
    matches!(
        peeled.kind,
        SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. }
    ) || is_pure_bound(&peeled)
}

fn is_length_or_count_name(name: &str) -> bool {
    matches!(name, "get_Count" | "get_Length" | "Count" | "Length")
        || name.ends_with("get_Length")
        || name.ends_with("get_Count")
}

fn latch_exit(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::If {
            otherwise: Some(otherwise),
            ..
        } => statements_of(otherwise).to_vec(),
        _ => Vec::new(),
    }
}

fn is_step(assign: &SemanticStatement, local_id: i32) -> bool {
    let Some((_, value)) = assign_parts(assign) else {
        return false;
    };
    let peeled = peel(&value);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
    else {
        return false;
    };
    if !matches!(operator.as_ref(), "+" | "-" | "add" | "sub") {
        return false;
    }
    let left_peeled = peel(left);
    let right_peeled = peel(right);
    if matches!(operator.as_ref(), "-" | "sub") {
        return matches!(&left_peeled.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            && matches!(right_peeled.kind, SemanticExpressionKind::Constant { .. });
    }
    (matches!(left_peeled.kind, SemanticExpressionKind::Local { .. }) && is_one(&right_peeled))
        || (matches!(right_peeled.kind, SemanticExpressionKind::Local { .. })
            && is_one(&left_peeled))
}

fn is_one(expression: &Arc<SemanticExpression>) -> bool {
    let peeled = peel(expression);
    SemanticConstants::try_int64(&peeled) == Some(1)
}

fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    while let SemanticExpressionKind::Unary { operand, .. } = &current.kind {
        current = operand.clone();
    }
    current
}

fn find_initializer(
    statements: &[StructuredStatement],
    header_index: usize,
    header: &str,
    iterator: &Arc<SemanticExpression>,
) -> SemanticStatement {
    let SemanticExpressionKind::Local { id, .. } = &iterator.kind else {
        return SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: iterator.clone(),
                value: iterator.clone(),
            },
            evidence: iterator.evidence.clone(),
        };
    };
    let local_id = *id;
    let mut index: i64 = header_index as i64 - 1;
    while index >= 0 {
        let statement = &statements[index as usize];
        if let Some(assign) = try_assign_to(statement, local_id) {
            return assign;
        }
        if let StructuredStatement::If { then, .. } = statement
            && contains_goto(then, header)
            && let Some(assign) = try_assign_to(then, local_id)
        {
            return assign;
        }
        if matches!(statement, StructuredStatement::Label { .. }) {
            break;
        }
        index -= 1;
    }
    SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: iterator.clone(),
            value: iterator.clone(),
        },
        evidence: iterator.evidence.clone(),
    }
}

fn try_assign_to(statement: &StructuredStatement, local_id: i32) -> Option<SemanticStatement> {
    match statement {
        StructuredStatement::Semantic { statement, .. } => {
            let (target, _) = assign_parts(statement)?;
            match &target.kind {
                SemanticExpressionKind::Local { id, .. } if *id == local_id => {
                    Some(statement.clone())
                }
                _ => None,
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for index in (0..statements.len()).rev() {
                if let Some(assign) = try_assign_to(&statements[index], local_id) {
                    return Some(assign);
                }
            }
            None
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => try_assign_to(then, local_id).or_else(|| {
            otherwise
                .as_ref()
                .and_then(|otherwise| try_assign_to(otherwise, local_id))
        }),
        _ => None,
    }
}

/// C# `TrailingGoto`：返回 (前缀块语句, 跳转标签)。
fn trailing_goto(block: &StructuredStatement) -> Option<(Vec<StructuredStatement>, String)> {
    let flattened = StructuredBlocks::flatten(block);
    let mut visible: Vec<StructuredStatement> = statements_of(&flattened)
        .iter()
        .filter(|statement| !StructuredContinuation::is_invisible(statement))
        .cloned()
        .collect();
    if visible.is_empty() {
        return None;
    }
    let label = match visible.last() {
        Some(StructuredStatement::Goto { target_label, .. }) => target_label.to_string(),
        _ => return None,
    };
    visible.pop();
    Some((visible, label))
}

fn uses_local(expression: &Arc<SemanticExpression>, local_id: i32) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id == local_id,
        SemanticExpressionKind::Binary { left, right, .. } => {
            uses_local(left, local_id) || uses_local(right, local_id)
        }
        SemanticExpressionKind::Unary { operand, .. } => uses_local(operand, local_id),
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => uses_local(receiver, local_id),
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            uses_local(array, local_id)
                || uses_local(index, local_id)
                || second
                    .as_ref()
                    .is_some_and(|second| uses_local(second, local_id))
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            receiver
                .as_ref()
                .is_some_and(|receiver| uses_local(receiver, local_id))
                || arguments
                    .iter()
                    .any(|argument| uses_local(&Arc::new(argument.clone()), local_id))
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
            .iter()
            .any(|argument| uses_local(&Arc::new(argument.clone()), local_id)),
        _ => false,
    }
}

fn count_gotos(statement: &StructuredStatement) -> HashMap<String, i32> {
    let mut counts: HashMap<String, i32> = HashMap::new();
    for target in enumerate_gotos(statement) {
        *counts.entry(target).or_insert(0) += 1;
    }
    counts
}

fn enumerate_gotos(statement: &StructuredStatement) -> Vec<String> {
    let mut out = Vec::new();
    collect_gotos_into(statement, &mut out);
    out
}

fn collect_gotos_into(statement: &StructuredStatement, out: &mut Vec<String>) {
    match statement {
        StructuredStatement::Goto { target_label, .. } => {
            out.push(target_label.to_string());
        }
        StructuredStatement::Block { statements, .. } => {
            for item in statements.iter() {
                collect_gotos_into(item, out);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            collect_gotos_into(then, out);
            if let Some(otherwise) = otherwise {
                collect_gotos_into(otherwise, out);
            }
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => {
            collect_gotos_into(body, out);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for item in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = item {
                    collect_gotos_into(body, out);
                }
            }
            collect_gotos_into(default, out);
        }
        StructuredStatement::Try { body, handler, .. } => {
            collect_gotos_into(body, out);
            collect_gotos_into(handler, out);
        }
        _ => {}
    }
}

fn add_labels(statements: &[StructuredStatement], labels: &mut HashSet<String>) {
    for statement in statements {
        match statement {
            StructuredStatement::Label { name, .. } => {
                labels.insert(name.to_string());
            }
            StructuredStatement::Block { statements, .. } => {
                add_labels(statements, labels);
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                add_labels(statements_of(then), labels);
                if let Some(otherwise) = otherwise {
                    add_labels(statements_of(otherwise), labels);
                }
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        add_labels(statements_of(body), labels);
                    }
                }
                add_labels(statements_of(default), labels);
            }
            StructuredStatement::Try { body, handler, .. } => {
                add_labels(statements_of(body), labels);
                add_labels(statements_of(handler), labels);
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => {
                add_labels(statements_of(body), labels);
            }
            _ => {}
        }
    }
}

fn collect_goto_targets(statement: &StructuredStatement, targets: &mut HashSet<String>) {
    for target in enumerate_gotos(statement) {
        targets.insert(target);
    }
}

fn replace_goto(
    block: &StructuredStatement,
    target: &str,
    replacement: &StructuredStatement,
) -> StructuredStatement {
    let replacement_statements = statements_of(replacement).to_vec();
    let mut output: Vec<StructuredStatement> = Vec::new();
    for statement in statements_of(block) {
        if let StructuredStatement::Goto { target_label, .. } = statement
            && target_label.as_ref() == target
        {
            output.extend(replacement_statements.iter().cloned());
            continue;
        }
        output.push(replace_goto_nested(statement, target, replacement));
    }
    StructuredStatementFactory::block(output)
}

fn replace_goto_nested(
    statement: &StructuredStatement,
    target: &str,
    replacement: &StructuredStatement,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => replace_goto(statement, target, replacement),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(replace_goto(then, target, replacement)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(replace_goto(otherwise, target, replacement))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
            ..
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(replace_goto(body, target, replacement)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(replace_goto(body, target, replacement)),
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
            body: Box::new(replace_goto(body, target, replacement)),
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
            body: Box::new(replace_goto(body, target, replacement)),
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
            body: Box::new(replace_goto(body, target, replacement)),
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
                            body: Box::new(replace_goto(body, target, replacement)),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(replace_goto(default, target, replacement)),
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
            body: Box::new(replace_goto(body, target, replacement)),
            handler: Box::new(replace_goto(handler, target, replacement)),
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

/// 一句整句赋值拆 (target, value)；非赋值给 None。
fn assign_parts(
    statement: &SemanticStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    Some((target.clone(), value.clone()))
}

/// 块内语句切片；非 Block 按空片处理，本趟调用点恒为块。
fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}
