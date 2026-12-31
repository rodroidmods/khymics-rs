//! Port of `Khymics.Decompiler/Structuring/StructuredLandingPadCatchPass.cs` (3130 lines):
//! 把 fallback / 半归约留下的「每臂一个 try + goto 落地点」收成源码里的
//! 一个 `try/catch`，并剥掉 Itanium personality。
//!
//! il2cpp（2020–6000）把托管 catch 编成 `catch (Il2CppExceptionWrapper&)`。
//! clang 给 try 里每次 invoke 各发一个落地点蹦床，goto 形态就变成
//! `switch { case: try { … } catch { goto L; } } L: if (sel!=1) rethrow; else begin_catch; …`。
//! 源码是包住整个 switch 的一个 try。选择子只认 leftover 整数局部，
//! 不把用户的 `arr[i] == 1` / `field == 1` 当成 personality。
//! 不绑脚本、类型名或 Unity 版本。
//!
//! C# 类声明为 `IStructuredResugaringPass`（非 `IControlFlowRewrite`），故只实现
//! `rewrite`，无流等价标记面。
//!
//! NOTE(port): C# `SemanticExpression.Local`（带 Id/PreferredName/Type/Evidence 的
//! 记录）在 Rust 核心 IR 上是 `SemanticExpression { kind: Local{..}, ty, evidence }`；
//! 本文件凡 C# 的 `Local?` 形参/字段一律用 owned `SemanticExpression` 表达，
//! 塞进 `Try.exception`（`Option<Arc<SemanticExpression>>`）时再 `Arc::new()`。
//! NOTE(port): `HasExternalGoto` 里 C# 的 `ReferenceEquals(method, enclosingBlock)`
//! 与 `CountGotosTo(..., excluded: enclosingBlock)` 用引用相等排除子树；Rust 侧
//! 工作树是克隆，改为由 `rewrite_block` 显式传入「本块即方法根」标记，排除计数
//! 用「全方法计数 − 围合块计数」等价实现（围合块恒为方法树的子树，goto 计数可减）。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
    TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use crate::semantics::allocation_ctor_folding::{
    try_parse_type_usage_name, type_key_from_full_name,
};
use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_blocks::StructuredBlocks;
use super::structured_compiler_check::StructuredCompilerCheck;
use super::structured_continuation::StructuredContinuation;
use super::structured_cxx_personality::{CAUGHT_WRAPPER_NAME, StructuredCxxPersonality};
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredLandingPadCatchPass`。
pub struct StructuredLandingPadCatchPass {
    /// 进来时的整个方法体：判 catch 变量在处理器外面还有没有读（见 `read_outside`）。
    t_method: Option<Box<StructuredStatement>>,
    t_numbering: Option<StructuredLocalNumbering>,
}

impl Default for StructuredLandingPadCatchPass {
    fn default() -> Self {
        Self {
            t_method: None,
            t_numbering: None,
        }
    }
}

impl StructuredLandingPadCatchPass {
    pub fn new() -> Self {
        Self::default()
    }
}

impl IStructuredResugaringPass for StructuredLandingPadCatchPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut run = StructuredLandingPadCatchPass {
            t_method: Some(body.clone()),
            t_numbering: Some(StructuredLocalNumbering::new(&body)),
        };
        Box::new(run.rewrite_block(&body, false, true))
    }
}

impl StructuredLandingPadCatchPass {
    /// `handler`：这一块在 catch 处理器里面（见 `fold_personality`）。
    /// `is_method_root`：这一块就是进来时的方法体本身（C# 的
    /// `ReferenceEquals(method, enclosingBlock)`，见文件头 NOTE(port)）。
    fn rewrite_block(
        &mut self,
        block: &StructuredStatement,
        handler: bool,
        is_method_root: bool,
    ) -> StructuredStatement {
        let nested: Vec<StructuredStatement> = block_statements(block)
            .iter()
            .map(|statement| self.rewrite_nested(statement, handler))
            .collect();
        let statements = block_statements(&StructuredBlocks::flatten(
            &StructuredStatementFactory::block(nested),
        ));
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index = 0usize;
        while index < statements.len() {
            // C# 的 `||` 短路链，依次试五个折叠。
            let lifted = self
                .try_lift_from(block, is_method_root, &statements, index)
                .or_else(|| self.try_lift_from_linear(block, is_method_root, &statements, index))
                .or_else(|| Self::try_collapse_end_catch_pad(&statements, index))
                .or_else(|| Self::try_unwrap_throw_pad(&statements, index))
                .or_else(|| Self::try_collapse_personality_try(&statements, index));
            if let Some((rewritten, consumed)) = lifted {
                // 内层已经先把 try{end_catch;goto} 收成 goto 时，前一句
                // begin_catch 会落单。它仍是脚手架，不是用户绑定。
                if !rewritten.is_empty()
                    && matches!(rewritten[0], StructuredStatement::Goto { .. })
                    && output
                        .last()
                        .is_some_and(|last| Self::is_begin_catch_statement(last))
                {
                    output.pop();
                }

                output.extend(rewritten);
                index = consumed + 1;
                continue;
            }

            let statement = statements[index].clone();
            output.push(self.fold_personality(&statement, handler));
            index += 1;
        }

        Self::drop_orphan_begin_catch_before_goto(&mut output);
        StructuredStatementFactory::block(output)
    }

    /// 内层先把 end_catch 蹦床收成 goto 之后，前一句
    /// `x = begin_catch` 会落单。局部后面没人读就是脚手架。
    fn drop_orphan_begin_catch_before_goto(statements: &mut Vec<StructuredStatement>) {
        let mut index = 0usize;
        while index + 1 < statements.len() {
            let is_assign_local = matches!(
                &statements[index],
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, .. },
                            ..
                        },
                    ..
                } if matches!(target.kind, SemanticExpressionKind::Local { .. })
            );
            let is_expression = matches!(
                &statements[index],
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Expression { .. },
                        ..
                    },
                    ..
                }
            );
            if !Self::is_begin_catch_statement(&statements[index])
                || !matches!(statements[index + 1], StructuredStatement::Goto { .. })
                || (!is_assign_local && !is_expression)
            {
                index += 1;
                continue;
            }

            if is_assign_local
                && let StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target: assigned, ..
                                },
                            ..
                        },
                    ..
                } = &statements[index]
                && let Some(assigned_id) = local_id(assigned.as_ref())
                && Self::rest_reads_local(statements, index + 1, assigned_id)
            {
                index += 1;
                continue;
            }

            statements.remove(index);
            // C# 的 `index--` 后被 for 的 `index++` 抵消：原地重查下一句。
        }
    }

    fn rest_reads_local(statements: &[StructuredStatement], start: usize, local_id: i32) -> bool {
        for index in start..statements.len() {
            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Assign {
                                target,
                                value: assigned,
                            },
                        ..
                    },
                ..
            } = &statements[index]
                && local_id_of(target.as_ref()) == Some(local_id)
                && !uses_local_expr(assigned.as_ref(), local_id)
            {
                return false;
            }

            if Self::is_local_read(&statements[index], local_id, false) {
                return true;
            }
        }

        false
    }

    fn rewrite_nested(
        &mut self,
        statement: &StructuredStatement,
        handler: bool,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.rewrite_block(statement, handler, false),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.rewrite_block(then, handler, false)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.rewrite_block(otherwise, handler, false))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.rewrite_block(body, handler, false)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.rewrite_block(body, handler, false)),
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
                body: Box::new(self.rewrite_block(body, handler, false)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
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
                        .map(|case| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = case
                            else {
                                return case.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(self.rewrite_block(body, handler, false)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.rewrite_block(default, handler, false)),
                evidence: evidence.clone(),
            },
            // 已经收成 finally 或已拆成多 catch / finally 组合的 try：分别递归各子块，不覆盖已建好的多 catch 结构。
            StructuredStatement::Try {
                body,
                handler: try_handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } if *is_finally || !catches.is_empty() || finally.is_some() => {
                StructuredStatement::Try {
                    body: Box::new(self.rewrite_block(body, handler, false)),
                    handler: Box::new(self.rewrite_block(try_handler, handler, false)),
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
                                .map(|clause| {
                                    let stripped = self.strip_personality(&clause.body);
                                    CatchClause {
                                        body: Box::new(self.rewrite_block(&stripped, true, false)),
                                        evidence: clause.evidence.clone(),
                                        exception: clause.exception.clone(),
                                        catch_type: clause.catch_type.clone(),
                                        filter: clause.filter.clone(),
                                    }
                                })
                                .collect::<Vec<_>>(),
                        )
                    },
                    finally: finally
                        .as_ref()
                        .map(|fin| Box::new(self.rewrite_block(fin, handler, false))),
                    is_fault: *is_fault,
                }
            }
            StructuredStatement::Try { .. } => {
                if let Some(unwrapped) = Self::try_unwrap_throw_try(statement) {
                    return unwrapped;
                }
                let StructuredStatement::Try {
                    body,
                    handler: try_handler,
                    evidence,
                    exception,
                    catch_type,
                    ..
                } = statement
                else {
                    unreachable!("matched Try above")
                };
                let stripped = self.strip_personality(try_handler);
                let handler_block = self.rewrite_block(&stripped, true, false);
                let body_block = self.rewrite_block(body, handler, false);
                self.bind_try(
                    body_block,
                    handler_block,
                    evidence.clone(),
                    exception.clone(),
                    catch_type.clone(),
                )
            }
            _ => statement.clone(),
        }
    }

    /// 没有 jump table 时，clang 仍按调用点各发一个
    /// `try { … } catch { goto L }`。源码是包住这几句的一个 try。
    /// 中间不能夹用户语句——goto 回退把无关块排在一起，夹进去会把别的
    /// 基本块吞进 try。
    fn try_lift_from_linear(
        &mut self,
        enclosing_block: &StructuredStatement,
        enclosing_is_method: bool,
        statements: &[StructuredStatement],
        start: usize,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let first = &statements[start];
        let StructuredStatement::Try {
            handler: first_handler,
            evidence: first_evidence,
            ..
        } = first
        else {
            return None;
        };
        let label = StructuredCxxPersonality::is_catch_goto(first_handler.as_ref())?;

        let mut try_body: Vec<StructuredStatement> = Vec::new();
        let mut cursor = start;
        let mut saw_try = false;
        while cursor < statements.len() {
            let current = &statements[cursor];
            if let StructuredStatement::Try {
                body,
                handler: guarded_handler,
                ..
            } = current
                && StructuredCxxPersonality::is_catch_goto(guarded_handler.as_ref())
                    .is_some_and(|next| next.as_ref() == label.as_ref())
            {
                try_body.extend(block_statements(body.as_ref()));
                saw_try = true;
                cursor += 1;
                continue;
            }

            if Self::is_between_noise(current) {
                cursor += 1;
                continue;
            }

            break;
        }

        if !saw_try || cursor >= statements.len() {
            return None;
        }
        let StructuredStatement::Label { name: found, .. } = &statements[cursor] else {
            return None;
        };
        if found.as_ref() != label.as_ref() {
            return None;
        }

        let mut handler: Vec<StructuredStatement> = Vec::new();
        let mut last = cursor;
        let mut absorbed: HashSet<Arc<str>> = HashSet::from([label.clone()]);
        for index in cursor + 1..statements.len() {
            if matches!(statements[index], StructuredStatement::Label { .. }) {
                break;
            }

            handler.push(statements[index].clone());
            last = index;
        }

        // 普通合并点也会被标成 B*。只有落地点（选择子 / begin_catch /
        // personality）才能收——否则会把后面整段用户代码吞进 catch。
        if !Self::looks_like_landing_pad(&handler) {
            return None;
        }

        // 先计算紧随其后的尾部 personality 吸收范围，再检查该整体范围之外是否还有 goto 指向被吞并标签。
        last = Self::absorb_trailing_personality(statements, last, &mut absorbed);
        if self.has_external_goto(
            enclosing_block,
            enclosing_is_method,
            statements,
            start,
            last,
            &absorbed,
        ) {
            return None;
        }

        Self::drop_gotos_to(&mut handler, &absorbed);
        let folded = self.fold_personality_block(&StructuredStatementFactory::block(handler));
        let catch_body = self.strip_personality(&folded);
        let rewritten = vec![self.bind_try(
            StructuredStatementFactory::block(try_body),
            catch_body,
            first_evidence.clone(),
            None,
            None,
        )];
        Some((rewritten, last))
    }

    /// goto 回退里，clang 给 `__cxa_end_catch` 自己再套一层落地点：
    /// `begin_catch; try { end_catch; goto Next } catch { 只有 goto }`。
    /// 源码 catch 已经结束，这对 Itanium 脚手架不是嵌套 try。
    /// 2020–6000 的 personality 都是这个形状。
    fn try_collapse_end_catch_pad(
        statements: &[StructuredStatement],
        start: usize,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let mut index = start;
        if Self::is_begin_catch_statement(&statements[index]) {
            index += 1;
            if index >= statements.len() {
                return None;
            }
        }

        let guarded = &statements[index];
        let StructuredStatement::Try { evidence, .. } = guarded else {
            return None;
        };
        let next = Self::try_end_catch_continue(guarded)?;

        let mut rewritten = Vec::new();
        if let Some(label) = next {
            rewritten.push(StructuredStatement::Goto {
                target_label: label,
                evidence: evidence.clone(),
            });
        }

        Some((rewritten, index))
    }

    /// 落地点把 `throw x` 包进 `try { throw } catch { goto L }`。
    /// handler 只有蹦床，源码就是那一次抛。
    fn try_unwrap_throw_pad(
        statements: &[StructuredStatement],
        start: usize,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let guarded = &statements[start];
        if !matches!(guarded, StructuredStatement::Try { .. }) {
            return None;
        }
        let unwrapped = Self::try_unwrap_throw_try(guarded)?;
        if StructuredCxxPersonality::is_personality_try(guarded) {
            return None;
        }
        let mut rewritten = Vec::new();
        Self::add_unwrapped(&unwrapped, &mut rewritten);
        Some((rewritten, start))
    }

    /// 顶层 leftover 的 personality 蹦床：类型过滤再抛、空 resume。
    /// 已经能认成 `StructuredCxxPersonality.IsPersonalityTry`，
    /// 只是还停在 fallback 外面，StripPersonality 碰不到。
    fn try_collapse_personality_try(
        statements: &[StructuredStatement],
        start: usize,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let guarded = &statements[start];
        let StructuredStatement::Try {
            body,
            handler,
            is_finally,
            ..
        } = guarded
        else {
            return None;
        };
        if *is_finally || !StructuredCxxPersonality::is_personality_try(guarded) {
            return None;
        }

        if let Some(thrown) = Self::try_single_user_throw(body.as_ref())
            .or_else(|| Self::try_single_user_throw(handler.as_ref()))
        {
            let mut rewritten = Vec::new();
            Self::add_unwrapped(&thrown, &mut rewritten);
            return Some((rewritten, start));
        }

        // 体里还有 goto 的蹦床留给 end_catch 折叠。handler 的 catch-goto
        // 是 personality 本身，可以连同纯 resume / end_catch 一起删。
        if Self::contains_goto(body.as_ref()) {
            return None;
        }

        Some((Vec::new(), start))
    }

    fn contains_goto(block: &StructuredStatement) -> bool {
        flatten_statements(block)
            .iter()
            .any(|statement| matches!(statement, StructuredStatement::Goto { .. }))
    }

    fn try_unwrap_throw_try(guarded: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::Try {
            body,
            handler,
            is_finally,
            ..
        } = guarded
        else {
            return None;
        };
        if *is_finally {
            return None;
        }

        // personality 蹦床里常见 `end_catch; goto L`，必须先交给
        // TryCollapseEndCatchPad 抽出 goto，这里拆掉会把跳转丢掉。
        if StructuredCxxPersonality::is_personality_try(guarded) {
            return None;
        }

        if Self::is_trampoline_handler(handler.as_ref()) {
            Self::try_single_user_throw(body.as_ref())
        } else {
            None
        }
    }

    fn add_unwrapped(unwrapped: &StructuredStatement, rewritten: &mut Vec<StructuredStatement>) {
        if matches!(unwrapped, StructuredStatement::Block { .. }) {
            rewritten.extend(block_statements(unwrapped));
        } else {
            rewritten.push(unwrapped.clone());
        }
    }

    fn is_trampoline_handler(handler: &StructuredStatement) -> bool {
        StructuredCompilerCheck::is_empty(Some(handler))
            || StructuredCxxPersonality::is_personality_only(handler, true)
    }

    fn try_single_user_throw(body: &StructuredStatement) -> Option<StructuredStatement> {
        let mut found: Option<StructuredStatement> = None;
        for statement in flatten_statements(body) {
            if StructuredContinuation::is_invisible(&statement)
                || matches!(statement, StructuredStatement::Label { .. })
            {
                continue;
            }

            if !Self::is_throw_statement(&statement) {
                return None;
            }

            if found.is_some() {
                return None;
            }

            found = Some(statement);
        }

        found
    }

    fn is_throw_statement(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Throw { .. },
                        ..
                    },
                ..
            } => true,
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value },
                        ..
                    },
                ..
            } => StructuredCxxPersonality::is_cxa_throw(value.as_ref()),
            _ => false,
        }
    }

    fn is_begin_catch_statement(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => StructuredCxxPersonality::contains_begin_catch(semantic),
            _ => false,
        }
    }

    fn try_end_catch_continue(guarded: &StructuredStatement) -> Option<Option<Arc<str>>> {
        let StructuredStatement::Try {
            body,
            handler,
            is_finally,
            ..
        } = guarded
        else {
            return None;
        };
        if *is_finally {
            return None;
        }
        let next = Self::body_is_end_catch_then_goto(body.as_ref())?;
        if !Self::is_goto_only(handler.as_ref()) {
            return None;
        }
        Some(next)
    }

    fn body_is_end_catch_then_goto(body: &StructuredStatement) -> Option<Option<Arc<str>>> {
        let mut next: Option<Arc<str>> = None;
        let mut saw_end = false;
        for statement in flatten_statements(body) {
            if StructuredContinuation::is_invisible(&statement)
                || matches!(statement, StructuredStatement::Label { .. })
            {
                continue;
            }

            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = &statement
                && (Self::has_end_catch(semantic)
                    || StructuredCxxPersonality::is_personality_residue(semantic))
            {
                if StructuredCxxPersonality::contains_begin_catch(semantic) {
                    return None;
                }

                saw_end = saw_end || Self::has_end_catch(semantic);
                continue;
            }

            if let StructuredStatement::Goto { target_label, .. } = &statement {
                if next
                    .as_ref()
                    .is_some_and(|current| current.as_ref() != target_label.as_ref())
                {
                    return None;
                }

                next = Some(target_label.clone());
                continue;
            }

            return None;
        }

        if saw_end { Some(next) } else { None }
    }

    fn has_end_catch(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::evaluated_statement(statement)
            .iter()
            .any(|expression| StructuredCxxPersonality::is_end_catch(expression.as_ref()))
    }

    fn is_goto_only(block: &StructuredStatement) -> bool {
        for statement in flatten_statements(block) {
            match &statement {
                StructuredStatement::Label { .. } | StructuredStatement::Goto { .. } => continue,
                StructuredStatement::If {
                    then, otherwise, ..
                } if Self::is_goto_only(then.as_ref())
                    && otherwise
                        .as_ref()
                        .is_none_or(|otherwise| Self::is_goto_only(otherwise.as_ref())) =>
                {
                    continue;
                }
                _ => {
                    if StructuredContinuation::is_invisible(&statement) {
                        continue;
                    }
                    let probe = if matches!(statement, StructuredStatement::Block { .. }) {
                        statement.clone()
                    } else {
                        StructuredStatementFactory::block([statement.clone()])
                    };
                    if StructuredCompilerCheck::is_empty(Some(&probe)) {
                        continue;
                    }

                    return false;
                }
            }
        }

        true
    }

    fn looks_like_landing_pad(handler: &[StructuredStatement]) -> bool {
        let block = StructuredStatementFactory::block(handler.iter().cloned());
        if Self::contains_begin_catch(&block) || Self::contains_caught_binding(&block) {
            return true;
        }

        if StructuredCxxPersonality::is_personality_only(&block, true)
            && StructuredCxxPersonality::contains_unwind(&block, false)
        {
            return true;
        }

        for statement in handler {
            if StructuredContinuation::is_invisible(statement)
                || matches!(statement, StructuredStatement::Label { .. })
            {
                continue;
            }

            return matches!(statement, StructuredStatement::If { .. })
                && Self::try_selector_match(match statement {
                    StructuredStatement::If { condition, .. } => condition.as_ref(),
                    _ => unreachable!("checked above"),
                })
                .is_some();
        }

        false
    }

    fn try_lift_from(
        &mut self,
        enclosing_block: &StructuredStatement,
        enclosing_is_method: bool,
        statements: &[StructuredStatement],
        start: usize,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let StructuredStatement::Switch {
            evidence: selection_evidence,
            ..
        } = &statements[start]
        else {
            return None;
        };
        let (label, lifted) = Self::try_shared_catch_goto(&statements[start])?;

        let mut cursor = start + 1;
        let mut between: Vec<StructuredStatement> = Vec::new();
        while cursor < statements.len()
            && !matches!(statements[cursor], StructuredStatement::Label { .. })
        {
            if !Self::is_between_noise(&statements[cursor]) {
                between.push(statements[cursor].clone());
            }

            cursor += 1;
        }

        if cursor >= statements.len() {
            return None;
        }
        let StructuredStatement::Label { name: found, .. } = &statements[cursor] else {
            return None;
        };
        if found.as_ref() != label.as_ref() {
            return None;
        }

        // 绝不把 switch 之后可能抛出异常或修改外部状态的未受保护 between 语句并入 tryBody；
        // 仅允许绝不会抛出的纯退出/局部常量赋值（例如紧跟在 switch 后的 `return;`）。
        if !between.is_empty() && !between.iter().all(Self::is_non_throwing_between) {
            return None;
        }

        let mut handler: Vec<StructuredStatement> = Vec::new();
        let mut last = cursor;
        let mut absorbed: HashSet<Arc<str>> = HashSet::from([label.clone()]);
        for index in cursor + 1..statements.len() {
            if matches!(statements[index], StructuredStatement::Label { .. }) {
                break;
            }

            handler.push(statements[index].clone());
            last = index;
        }

        last = Self::absorb_trailing_personality(statements, last, &mut absorbed);
        if self.has_external_goto(
            enclosing_block,
            enclosing_is_method,
            statements,
            start,
            last,
            &absorbed,
        ) {
            return None;
        }

        Self::drop_gotos_to(&mut handler, &absorbed);
        let mut try_body: Vec<StructuredStatement> = vec![lifted];
        try_body.extend(between);
        let folded = self.fold_personality_block(&StructuredStatementFactory::block(handler));
        let catch_body = self.strip_personality(&folded);
        let rewritten = vec![self.bind_try(
            StructuredStatementFactory::block(try_body),
            catch_body,
            selection_evidence.clone(),
            None,
            None,
        )];
        Some((rewritten, last))
    }

    fn is_non_throwing_between(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
            | StructuredStatement::Goto { .. } => true,
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Return { value },
                        ..
                    },
                ..
            } => match value.as_ref() {
                None => true,
                Some(value) => matches!(
                    value.kind,
                    SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                ),
            },
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } => {
                matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(
                        value.kind,
                        SemanticExpressionKind::Constant { .. }
                            | SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    )
            }
            _ => false,
        }
    }

    fn has_external_goto(
        &self,
        enclosing_block: &StructuredStatement,
        enclosing_is_method: bool,
        statements: &[StructuredStatement],
        start: usize,
        last: usize,
        absorbed: &HashSet<Arc<str>>,
    ) -> bool {
        if absorbed.is_empty() {
            return false;
        }

        for (index, statement) in statements.iter().enumerate() {
            if index >= start && index <= last {
                continue;
            }

            if Self::count_gotos_to(statement, absorbed) > 0 {
                return true;
            }
        }

        // NOTE(port): C# 的 `ReferenceEquals(method, enclosingBlock)` 与按引用排除子树，
        // 见文件头说明；围合块在方法树里只出现一次，全方法计数减围合块计数即外部计数。
        if let Some(method) = &self.t_method {
            if enclosing_is_method {
                return false;
            }
            let inside = Self::count_gotos_to(method.as_ref(), absorbed);
            let excluded = Self::count_gotos_to(enclosing_block, absorbed);
            return inside - excluded > 0;
        }

        false
    }

    fn count_gotos_to(statement: &StructuredStatement, targets: &HashSet<Arc<str>>) -> i32 {
        fn visit(statement: &StructuredStatement, targets: &HashSet<Arc<str>>, count: &mut i32) {
            match statement {
                StructuredStatement::Goto { target_label, .. } => {
                    if targets.contains(target_label.as_ref()) {
                        *count += 1;
                    }
                }
                StructuredStatement::Block { statements, .. } => {
                    for item in statements.iter() {
                        visit(item, targets, count);
                    }
                }
                StructuredStatement::If {
                    then, otherwise, ..
                } => {
                    visit(then.as_ref(), targets, count);
                    if let Some(otherwise) = otherwise {
                        visit(otherwise.as_ref(), targets, count);
                    }
                }
                StructuredStatement::While { body, .. }
                | StructuredStatement::DoWhile { body, .. }
                | StructuredStatement::For { body, .. }
                | StructuredStatement::ForEach { body, .. }
                | StructuredStatement::Using { body, .. } => {
                    visit(body.as_ref(), targets, count);
                }
                StructuredStatement::Switch { cases, default, .. } => {
                    for item in cases.iter() {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            continue;
                        };
                        visit(body.as_ref(), targets, count);
                    }
                    visit(default.as_ref(), targets, count);
                }
                StructuredStatement::Try {
                    body,
                    handler,
                    catches,
                    finally,
                    ..
                } => {
                    visit(body.as_ref(), targets, count);
                    visit(handler.as_ref(), targets, count);
                    if !catches.is_empty() {
                        for clause in catches.iter() {
                            visit(clause.body.as_ref(), targets, count);
                        }
                    }
                    if let Some(fin) = finally {
                        visit(fin.as_ref(), targets, count);
                    }
                }
                _ => {}
            }
        }

        let mut count = 0;
        visit(statement, targets, &mut count);
        count
    }

    fn absorb_trailing_personality(
        statements: &[StructuredStatement],
        mut last: usize,
        absorbed: &mut HashSet<Arc<str>>,
    ) -> usize {
        let mut cursor = last + 1;
        while cursor < statements.len() {
            if let StructuredStatement::Goto { target_label, .. } = &statements[cursor]
                && absorbed.contains(target_label.as_ref())
            {
                last = cursor;
                cursor += 1;
                continue;
            }

            let StructuredStatement::Label { name, .. } = &statements[cursor] else {
                break;
            };
            let name = name.clone();

            let mut region: Vec<StructuredStatement> = Vec::new();
            let mut end = cursor;
            for index in cursor + 1..statements.len() {
                if matches!(statements[index], StructuredStatement::Label { .. }) {
                    break;
                }

                region.push(statements[index].clone());
                end = index;
            }

            let block = StructuredStatementFactory::block(region.iter().cloned());
            if !region.is_empty()
                && !StructuredCxxPersonality::is_personality_only(&block, true)
                && !Self::trailing_gotos_only(&block, absorbed)
            {
                break;
            }

            absorbed.insert(name);
            last = end;
            cursor = end + 1;
        }

        last
    }

    fn trailing_gotos_only(block: &StructuredStatement, absorbed: &HashSet<Arc<str>>) -> bool {
        for statement in block_statements(block) {
            if StructuredContinuation::is_invisible(&statement)
                || matches!(statement, StructuredStatement::Label { .. })
            {
                continue;
            }

            if let StructuredStatement::Goto { target_label, .. } = &statement
                && absorbed.contains(target_label.as_ref())
            {
                continue;
            }

            if matches!(statement, StructuredStatement::Try { .. })
                && StructuredCxxPersonality::is_personality_try(&statement)
            {
                continue;
            }

            return false;
        }

        true
    }

    fn drop_gotos_to(statements: &mut Vec<StructuredStatement>, absorbed: &HashSet<Arc<str>>) {
        for index in (0..statements.len()).rev() {
            if let StructuredStatement::Goto { target_label, .. } = &statements[index]
                && absorbed.contains(target_label.as_ref())
            {
                statements.remove(index);
            }
        }
    }

    fn try_shared_catch_goto(
        selection: &StructuredStatement,
    ) -> Option<(Arc<str>, StructuredStatement)> {
        let StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } = selection
        else {
            return None;
        };
        let mut shared: Option<Arc<str>> = None;
        let mut saw_try = false;
        let mut lifted_cases: Vec<StructuredStatement> = Vec::with_capacity(cases.len());
        for item in cases.iter() {
            let StructuredStatement::SwitchCase {
                matches,
                body,
                evidence: case_evidence,
                includes_default,
            } = item
            else {
                return None;
            };
            let body = Self::try_unwrap_arm(body.as_ref(), &mut shared, &mut saw_try)?;
            lifted_cases.push(StructuredStatement::SwitchCase {
                matches: matches.clone(),
                body: Box::new(body),
                evidence: case_evidence.clone(),
                includes_default: *includes_default,
            });
        }

        let otherwise = Self::try_unwrap_arm(default.as_ref(), &mut shared, &mut saw_try)?;
        if !saw_try {
            return None;
        }
        let label = shared?;
        let lifted = StructuredStatement::Switch {
            selector: selector.clone(),
            cases: Arc::from(lifted_cases),
            default: Box::new(otherwise),
            evidence: evidence.clone(),
        };
        Some((label, lifted))
    }

    fn try_unwrap_arm(
        arm: &StructuredStatement,
        shared: &mut Option<Arc<str>>,
        saw_try: &mut bool,
    ) -> Option<StructuredStatement> {
        let mut statements: Vec<StructuredStatement> = Vec::new();
        for statement in block_statements(arm) {
            if let StructuredStatement::Try { body, handler, .. } = &statement
                && let Some(label) = StructuredCxxPersonality::is_catch_goto(handler.as_ref())
            {
                if shared
                    .as_ref()
                    .is_some_and(|current| current.as_ref() != label.as_ref())
                {
                    return None;
                }

                *shared = Some(label);
                *saw_try = true;
                statements.extend(block_statements(body.as_ref()));
                continue;
            }

            if matches!(statement, StructuredStatement::Try { .. }) {
                return None;
            }

            statements.push(statement);
        }

        Some(StructuredStatementFactory::block(statements))
    }

    fn is_between_noise(statement: &StructuredStatement) -> bool {
        StructuredContinuation::is_invisible(statement)
    }

    /// `handler`：这一句在 catch 处理器里面。处理器里的「再抛臂」可以凭残渣的样子认（目标没认出来的调用、裸读）；处理器之外是普通代码，
    /// 一条 if 的某一臂只有在里面有认得准的展开（`__cxa_*`、认出来的 `_Unwind_Resume`）时才当 personality 拆掉——
    /// 否则只是一段没解析完的用户代码，拆掉就是把它连同条件一起悄悄删了。
    fn fold_personality(
        &mut self,
        statement: &StructuredStatement,
        handler: bool,
    ) -> StructuredStatement {
        if let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = statement
        {
            if let Some(folded) = self.try_fold_personality_if(
                condition,
                then.as_ref(),
                otherwise.as_ref().map(|block| block.as_ref()),
                evidence,
                handler,
            ) {
                return folded;
            }
            if let Some(kept) = self.try_drop_rethrow_arm(
                condition,
                then.as_ref(),
                otherwise.as_ref().map(|block| block.as_ref()),
                evidence,
                handler,
            ) {
                return kept;
            }
            return statement.clone();
        }

        if let StructuredStatement::Try {
            body,
            handler: try_handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            ..
        } = statement
        {
            if *is_finally || !catches.is_empty() || finally.is_some() {
                return statement.clone();
            }
            let folded_handler = self.fold_personality_block(try_handler.as_ref());
            let stripped = self.strip_personality(&folded_handler);
            return self.bind_try(
                (**body).clone(),
                stripped,
                evidence.clone(),
                exception.clone(),
                catch_type.clone(),
            );
        }

        statement.clone()
    }

    fn fold_personality_block(&mut self, block: &StructuredStatement) -> StructuredStatement {
        let statements: Vec<StructuredStatement> = block_statements(block)
            .iter()
            .map(|statement| self.fold_personality(statement, true))
            .collect();
        if !statements.is_empty() {
            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } = &statements[0]
                && let Some(folded) = self.try_fold_personality_if(
                    condition,
                    then.as_ref(),
                    otherwise.as_ref().map(|block| block.as_ref()),
                    evidence,
                    true,
                )
            {
                let rest: Vec<StructuredStatement> = statements[1..]
                    .iter()
                    .filter(|item| !StructuredContinuation::is_invisible(item))
                    .cloned()
                    .collect();
                if matches!(folded, StructuredStatement::Block { .. }) {
                    let mut combined = block_statements(&folded);
                    combined.extend(rest);
                    return StructuredStatementFactory::block(combined);
                }

                let mut combined = vec![folded];
                combined.extend(rest);
                return StructuredStatementFactory::block(combined);
            }
        }

        StructuredStatementFactory::block(statements)
    }

    fn try_fold_personality_if(
        &mut self,
        condition: &Arc<SemanticExpression>,
        then_block: &StructuredStatement,
        otherwise: Option<&StructuredStatement>,
        _evidence: &EvidenceSet,
        handler: bool,
    ) -> Option<StructuredStatement> {
        let match_then = Self::try_selector_match(condition.as_ref())?;

        let (matched, miss): (&StructuredStatement, Option<&StructuredStatement>) = if match_then {
            (then_block, otherwise)
        } else {
            (otherwise?, Some(then_block))
        };

        if let Some(miss) = miss
            && !StructuredCompilerCheck::is_empty(Some(miss))
            && !StructuredCxxPersonality::is_rethrow_arm(miss)
        {
            return None;
        }

        // 真 catch：match 里还有 begin_catch / 已折的 wrapper。
        // begin_catch 已被剥掉时，必须另一臂仍是 personality 再抛，
        // 不能单靠「then 非空」——用户的 if (arr[i] == 1) { 写回 } 也非空。
        if Self::contains_begin_catch(matched)
            || Self::contains_caught_binding(matched)
            || miss.is_some_and(|miss| {
                StructuredCxxPersonality::is_rethrow_arm(miss)
                    && (handler || StructuredCxxPersonality::contains_unwind(miss, true))
                    && Self::looks_like_caught_body(matched)
            })
        {
            return Some(self.strip_personality(matched));
        }

        None
    }

    /// Itanium 落地点选择子是 leftover 整数，跟常量 1 比。
    /// `arr[i] == 1`、`field == 1`、`param == 1` 是用户条件。
    fn try_selector_match(condition: &SemanticExpression) -> Option<bool> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }

        let left_one = Self::is_selector_one(left.as_ref());
        let right_one = Self::is_selector_one(right.as_ref());
        if left_one == right_one {
            return None;
        }

        let selector = if left_one {
            right.as_ref()
        } else {
            left.as_ref()
        };
        if !Self::is_personality_selector(selector) {
            return None;
        }

        Some(operator.as_ref() == "==")
    }

    fn is_selector_one(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(Self::peel_selector(expression))
            .is_some_and(|value| value == 1)
    }

    fn is_personality_selector(expression: &SemanticExpression) -> bool {
        let current = Self::peel_selector(expression);
        matches!(
            current.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Unknown { .. }
        )
    }

    fn peel_selector(expression: &SemanticExpression) -> &SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "truncate"
                        | "zero_extend"
                        | "sign_extend"
                        | "int_convert"
                        | "uint_convert"
                        | "cast"
                ) =>
            {
                Self::peel_selector(operand.as_ref())
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(
                display_name.as_ref(),
                "op_Implicit" | "op_Explicit" | "int_convert" | "uint_convert" | "abi.return_cast"
            ) && arguments.len() == 1 =>
            {
                Self::peel_selector(&arguments[0])
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "op_Implicit" | "op_Explicit" | "int_convert" | "uint_convert" | "abi.return_cast"
            ) && arguments.len() == 1 =>
            {
                Self::peel_selector(&arguments[0])
            }
            _ => expression,
        }
    }

    fn contains_begin_catch(block: &StructuredStatement) -> bool {
        for statement in block_statements(block) {
            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = &statement
                && StructuredCxxPersonality::contains_begin_catch(semantic)
            {
                return true;
            }

            if matches!(statement, StructuredStatement::Block { .. })
                && Self::contains_begin_catch(&statement)
            {
                return true;
            }

            if let StructuredStatement::Try { body, handler, .. } = &statement
                && (Self::contains_begin_catch(body.as_ref())
                    || Self::contains_begin_catch(handler.as_ref()))
            {
                return true;
            }
        }

        false
    }

    fn looks_like_caught_body(block: &StructuredStatement) -> bool {
        !StructuredCompilerCheck::is_empty(Some(block))
            && !StructuredCxxPersonality::is_rethrow_arm(block)
    }

    fn contains_caught_binding(block: &StructuredStatement) -> bool {
        for statement in block_statements(block) {
            match &statement {
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                } if Self::has_caught_binding(semantic) => {
                    return true;
                }
                StructuredStatement::Block { .. } if Self::contains_caught_binding(&statement) => {
                    return true;
                }
                StructuredStatement::If {
                    then, otherwise, ..
                } if Self::contains_caught_binding(then.as_ref())
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        Self::contains_caught_binding(otherwise.as_ref())
                    }) =>
                {
                    return true;
                }
                StructuredStatement::Try { body, handler, .. }
                    if Self::contains_caught_binding(body.as_ref())
                        || Self::contains_caught_binding(handler.as_ref()) =>
                {
                    return true;
                }
                _ => {}
            }
        }

        false
    }

    fn has_caught_binding(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::evaluated_statement(statement)
            .iter()
            .any(|expression| {
                StructuredCxxPersonality::is_begin_catch(expression.as_ref())
                    || StructuredCxxPersonality::is_caught_wrapper(expression.as_ref())
                    || StructuredCxxPersonality::is_caught_exception(expression.as_ref())
            })
    }

    fn strip_personality(&mut self, block: &StructuredStatement) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> = Vec::new();
        for statement in block_statements(block) {
            // Semantic 残渣先删。
            if let StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } = &statement
            {
                if Self::is_strippable_residue(semantic) {
                    continue;
                }
                if let Some(rewritten) =
                    StructuredCxxPersonality::try_rewrite_catch_binding(semantic)
                {
                    if let Some(rewritten) = rewritten {
                        output.push(StructuredStatement::Semantic {
                            statement: rewritten,
                            evidence: evidence.clone(),
                        });
                    }
                    continue;
                }
                output.push(statement.clone());
                continue;
            }

            if matches!(statement, StructuredStatement::Try { .. })
                && StructuredCxxPersonality::is_personality_try(&statement)
            {
                continue;
            }

            if let StructuredStatement::Try { body, handler, .. } = &statement
                && (StructuredCxxPersonality::is_catch_goto(handler.as_ref()).is_some()
                    || StructuredCxxPersonality::is_rethrow_arm(handler.as_ref()))
            {
                let stripped = self.strip_personality(body.as_ref());
                output.extend(block_statements(&stripped));
                continue;
            }

            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } = &statement
            {
                if let Some(folded) = self.try_fold_personality_if(
                    condition,
                    then.as_ref(),
                    otherwise.as_ref().map(|block| block.as_ref()),
                    evidence,
                    true,
                ) {
                    if matches!(folded, StructuredStatement::Block { .. }) {
                        let stripped = self.strip_personality(&folded);
                        output.extend(block_statements(&stripped));
                    } else {
                        output.push(folded);
                    }
                    continue;
                }
                if let Some(kept) = self.try_drop_rethrow_arm(
                    condition,
                    then.as_ref(),
                    otherwise.as_ref().map(|block| block.as_ref()),
                    evidence,
                    true,
                ) {
                    output.extend(block_statements(&kept));
                    continue;
                }
                output.push(statement.clone());
                continue;
            }

            if matches!(statement, StructuredStatement::Block { .. }) {
                let stripped = self.strip_personality(&statement);
                output.extend(block_statements(&stripped));
                continue;
            }

            output.push(statement);
        }

        StructuredStatementFactory::block(output)
    }

    /// 落地点里的 `end_catch` / resume / 合成 noreturn 可以删。
    /// `load.unknown` / `load.compound` 不能当残渣：wrapper 的
    /// `ex`、异常对象的 `klass`、vtable 槽都是这种 load。
    /// `StructuredCxxPersonality.IsPersonalityResidue` 仍把
    /// load 算进 personality-only，用来认蹦床，不在这里整句删。
    fn is_strippable_residue(statement: &SemanticStatement) -> bool {
        StructuredCxxPersonality::is_personality_residue(statement)
            && !Self::contains_memory_load(statement)
    }

    fn contains_memory_load(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|expression| {
                matches!(
                    &expression.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part")
                )
            })
    }

    /// 落地点 catch 里常见 `if (bit) { allocate/throw } 用户代码`：
    /// 再抛臂是 personality，另一侧是源码 catch。不要按类型名特判。
    /// 严格校验类型过滤极性与复合条件：绝不丢弃 `catch (T e) when (cond)` 的 when 谓词，
    /// 绝不把 `if (e is T) throw;` 极性反转成 `catch (T e)`，也绝不删掉用户赋值的 `if (rethrow) throw;`。
    fn try_drop_rethrow_arm(
        &mut self,
        condition: &Arc<SemanticExpression>,
        then_block: &StructuredStatement,
        otherwise: Option<&StructuredStatement>,
        evidence: &EvidenceSet,
        handler: bool,
    ) -> Option<StructuredStatement> {
        // 确定哪一臂是可剥离的展开/重抛臂。
        let dropped: &StructuredStatement;
        let rethrow_on_true: bool;
        let mut kept: StructuredStatement;
        if Self::is_droppable_unwind_arm(then_block, handler) {
            dropped = then_block;
            rethrow_on_true = true;
            kept = match otherwise {
                Some(miss) => self.strip_personality(miss),
                None => StructuredStatementFactory::block([] as [StructuredStatement; 0]),
            };
        } else if let Some(otherwise_block) = otherwise
            && Self::is_droppable_unwind_arm(otherwise_block, handler)
        {
            dropped = otherwise_block;
            rethrow_on_true = false;
            kept = self.strip_personality(then_block);
        } else {
            return None;
        }

        // 若条件含 CatchTypeFilter（`e as T` / `isinst`），必须校验它是纯单子句且极性为「类型不匹配时重抛」：
        // 1. 复合 `&&`/`||`（如 `(e as IOException) == null || e.HResult != 42`）携带 catch-when 谓词，绝不能丢掉 when 条件；
        // 2. 极性相反（如 `if ((e as OperationCanceledException) != null) throw;`）是用户过滤重抛，绝不能反转为 catch (OperationCanceledException)！
        let contains_any_filter = SemanticExpressionWalk::all(Some(condition))
            .iter()
            .any(|node| Self::catch_type_filter(node.as_ref(), evidence).is_some());
        let mut filter: Option<SemanticExpression> = None;
        if contains_any_filter {
            filter =
                Self::try_exact_miss_catch_filter(condition.as_ref(), evidence, rethrow_on_true);
        }

        // 若被剥离的是 __cxa_throw 重抛臂（而非纯 _Unwind_Resume/__cxa_end_catch 展开脚手架），
        // 要求条件本身是 personality selector、经极性校验的纯 catch 类型过滤，或未由用户代码赋值的 personality 标志，
        // 绝不剥离用户的 `if (this.rethrow) throw;` / `if (userFlag) throw;` / `if (Check(ex)) throw;`！
        if Self::contains_cxa_throw(dropped)
            && Self::try_selector_match(condition.as_ref()).is_none()
            && filter.is_none()
            && !self.is_personality_flag_condition(condition.as_ref())
        {
            return None;
        }

        // 再抛的判断就是 catch 的类型过滤。过滤的值只有这一处读、已经并进条件里时（`if ((begin_catch as T) == null) 再抛`），
        // 条件随这一臂删掉，类型就丢了：`catch (NullReferenceException e)` 成了什么都接的 `catch (Exception e)`（错码）。
        // 把那次过滤留成一句，取 catch 类型的那一步（ExtractCatchTypeFilter）照认。
        if let Some(filter) = filter {
            let mut combined = vec![StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(filter),
                    },
                    evidence: evidence.clone(),
                },
                evidence: evidence.clone(),
            }];
            combined.extend(block_statements(&kept));
            kept = StructuredStatementFactory::block(combined);
        }

        Some(kept)
    }

    /// 检验条件是否为纯粹的「类型过滤未命中时走重抛臂」：
    /// `rethrowOnTrue` 为 true 时要求条件等价于 `(e as T) == null` / `!(e is T)`；
    /// 为 false 时要求条件等价于 `(e as T) != null` / `(e is T)`。
    /// 复合 `&&` / `||`（含 `when` 过滤器）以及极性相反的 `if (e is T) throw;` 一律返回 false。
    fn try_exact_miss_catch_filter(
        condition: &SemanticExpression,
        evidence: &EvidenceSet,
        rethrow_on_true: bool,
    ) -> Option<SemanticExpression> {
        let mut current = condition;
        let mut inverted = false;
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if !matches!(
                operator.as_ref(),
                "!" | "truncate" | "zero_extend" | "sign_extend" | "cast"
            ) {
                break;
            }
            if operator.as_ref() == "!" {
                inverted = !inverted;
            }
            current = operand.as_ref();
        }

        // `filter == null/0` → matchedWhenFalse = true；`filter != null/0` → matchedWhenFalse = false；裸 `filter` → matchedWhenFalse = false。
        let (mut candidate, throws_when_filter_null) = match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "!=") => {
                if Self::is_null_or_zero(right.as_ref()) {
                    (left.as_ref(), operator.as_ref() == "==")
                } else if Self::is_null_or_zero(left.as_ref()) {
                    (right.as_ref(), operator.as_ref() == "==")
                } else {
                    return None;
                }
            }
            SemanticExpressionKind::Binary { .. } => {
                // 复合 && / || / 其它二元表达式不是纯单子句类型过滤（可能含 catch-when 谓词）。
                return None;
            }
            _ => (current, false),
        };

        while let SemanticExpressionKind::Unary { operator, operand } = &candidate.kind {
            if !matches!(
                operator.as_ref(),
                "truncate" | "zero_extend" | "sign_extend" | "cast"
            ) {
                break;
            }
            candidate = operand.as_ref();
        }

        if Self::catch_type_filter(candidate, evidence).is_none() {
            return None;
        }

        let true_branch_means_filter_null = if inverted {
            !throws_when_filter_null
        } else {
            throws_when_filter_null
        };
        // 重抛臂在 then（rethrowOnTrue=true）时必须由 filter==null 触发；在 else（rethrowOnTrue=false）时必须由 filter!=null 进入 then、filter==null 走 else 重抛。
        if rethrow_on_true != true_branch_means_filter_null {
            return None;
        }

        Some(candidate.clone())
    }

    fn is_null_or_zero(expr: &SemanticExpression) -> bool {
        (matches!(
            &expr.kind,
            SemanticExpressionKind::Constant { value, .. }
                if matches!(value, ConstValue::Null | ConstValue::Bool(false))
                    || matches!(
                        value,
                        ConstValue::I8(0)
                            | ConstValue::I16(0)
                            | ConstValue::I32(0)
                            | ConstValue::I64(0)
                            | ConstValue::U8(0)
                            | ConstValue::U16(0)
                            | ConstValue::U32(0)
                            | ConstValue::U64(0)
                    )
        )) || matches!(
            &expr.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "Default" && arguments.is_empty()
        )
    }

    fn contains_cxa_throw(arm: &StructuredStatement) -> bool {
        StructuredExpressionWalk::all(arm).iter().any(|expr| {
            matches!(
                &expr.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "call.__cxa_throw" | "__cxa_throw")
            ) || matches!(
                &expr.kind,
                SemanticExpressionKind::Call { display_name, .. }
                    if matches!(display_name.as_ref(), "call.__cxa_throw" | "__cxa_throw")
            )
        })
    }

    fn is_personality_flag_condition(&self, condition: &SemanticExpression) -> bool {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "!" | "truncate" | "zero_extend" | "sign_extend" | "cast"
                ) =>
            {
                self.is_personality_flag_condition(operand.as_ref())
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "!=")
                && matches!(right.kind, SemanticExpressionKind::Constant { .. }) =>
            {
                self.is_personality_flag_condition(left.as_ref())
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "!=")
                && matches!(left.kind, SemanticExpressionKind::Constant { .. }) =>
            {
                self.is_personality_flag_condition(right.as_ref())
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&"
                && matches!(right.kind, SemanticExpressionKind::Constant { .. }) =>
            {
                self.is_personality_flag_condition(left.as_ref())
            }
            SemanticExpressionKind::Local { .. } => {
                self.is_unassigned_or_personality_local(condition)
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.starts_with("cxx.") || name.starts_with("arm64.condition.")
            }
            _ => false,
        }
    }

    /// 局部是真正的 personality 标志而非用户变量：要么在方法内没有被用户赋值（展开器传入的寄存器/标志），
    /// 要么其赋值右端来自 personality / 类型过滤（而非用户字段、调用、形参或常量布尔开关）。
    fn is_unassigned_or_personality_local(&self, local: &SemanticExpression) -> bool {
        let Some(local_id) = local_id(local) else {
            return false;
        };
        let Some(method) = &self.t_method else {
            let preferred = match &local.kind {
                SemanticExpressionKind::Local { preferred_name, .. } => preferred_name.as_deref(),
                _ => None,
            };
            return matches!(preferred, Some("x1" | "w1" | "selector" | "exc_sel"));
        };

        let saw_assign = Cell::new(false);
        let all_personality = Cell::new(true);
        fn scan(
            statement: &StructuredStatement,
            local_id: i32,
            saw_assign: &Cell<bool>,
            all_personality: &Cell<bool>,
        ) {
            if !all_personality.get() {
                return;
            }

            match statement {
                StructuredStatement::Semantic {
                    statement:
                        semantic @ SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } if local_id_of(target.as_ref()) == Some(local_id) => {
                    saw_assign.set(true);
                    if !StructuredLandingPadCatchPass::is_personality_flag_value(
                        value.as_ref(),
                        &semantic.evidence,
                    ) {
                        all_personality.set(false);
                    }
                }
                StructuredStatement::Block { statements, .. } => {
                    for item in statements.iter() {
                        scan(item, local_id, saw_assign, all_personality);
                    }
                }
                StructuredStatement::If {
                    then, otherwise, ..
                } => {
                    scan(then.as_ref(), local_id, saw_assign, all_personality);
                    if let Some(otherwise) = otherwise {
                        scan(otherwise.as_ref(), local_id, saw_assign, all_personality);
                    }
                }
                StructuredStatement::While { body, .. }
                | StructuredStatement::DoWhile { body, .. }
                | StructuredStatement::For { body, .. }
                | StructuredStatement::ForEach { body, .. }
                | StructuredStatement::Using { body, .. } => {
                    scan(body.as_ref(), local_id, saw_assign, all_personality);
                }
                StructuredStatement::Switch { cases, default, .. } => {
                    for item in cases.iter() {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            continue;
                        };
                        scan(body.as_ref(), local_id, saw_assign, all_personality);
                    }
                    scan(default.as_ref(), local_id, saw_assign, all_personality);
                }
                StructuredStatement::Try {
                    body,
                    handler,
                    catches,
                    finally,
                    ..
                } => {
                    scan(body.as_ref(), local_id, saw_assign, all_personality);
                    scan(handler.as_ref(), local_id, saw_assign, all_personality);
                    if !catches.is_empty() {
                        for clause in catches.iter() {
                            scan(clause.body.as_ref(), local_id, saw_assign, all_personality);
                        }
                    }
                    if let Some(fin) = finally {
                        scan(fin.as_ref(), local_id, saw_assign, all_personality);
                    }
                }
                _ => {}
            }
        }

        scan(method.as_ref(), local_id, &saw_assign, &all_personality);
        !saw_assign.get() || all_personality.get()
    }

    fn is_personality_flag_value(value: &SemanticExpression, evidence: &EvidenceSet) -> bool {
        Self::catch_type_filter(value, evidence).is_some()
            || matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("cxx.") || name.starts_with("arm64.condition.")
            )
    }

    /// 只有真正的 resume / `__cxa_throw` 臂才能剥。
    /// 用户 `switch` 的 default 常是 `x = x`，不能当 personality。
    fn is_droppable_unwind_arm(arm: &StructuredStatement, handler: bool) -> bool {
        (StructuredCxxPersonality::is_personality_only(arm, true)
            || StructuredCxxPersonality::is_rethrow_arm(arm))
            && StructuredCxxPersonality::contains_unwind(arm, !handler)
    }

    fn bind_try(
        &mut self,
        body: StructuredStatement,
        handler: StructuredStatement,
        evidence: EvidenceSet,
        exception: Option<Arc<SemanticExpression>>,
        catch_type: Option<TypeConstraint>,
    ) -> StructuredStatement {
        let folded = self.fold_wrapper_loads(&handler);
        let existing = exception.as_ref().map(|existing| (**existing).clone());
        let (bound_handler, bound_exception, bound_catch_type) =
            self.promote_caught_exception(&folded, existing);
        let effective_exception =
            bound_exception.or_else(|| exception.as_ref().map(|existing| (**existing).clone()));
        let effective_catch_type = bound_catch_type.or(catch_type);
        if let Some(multi_catch) = self.try_split_multi_catch(
            &body,
            &bound_handler,
            effective_exception.as_ref(),
            effective_catch_type.as_ref(),
            &evidence,
        ) {
            return multi_catch;
        }

        make_try(
            body,
            bound_handler,
            evidence,
            effective_exception.map(Arc::new),
            effective_catch_type,
        )
    }

    /// 将单 catch-all 处理器内部的类型分派链（`if ((ex as T1) != null) ... else if ((ex as T2) != null) ... else throw;`、
    /// `e1 = ex as T1; if (e1 != null && filter) ... else ...` 或 `if (ex is T1) ...`）
    /// 还原为一等 C# 多 catch / `catch (T e) when (filter)` 子句（`StructuredStatement.Try.Catches`）。
    fn try_split_multi_catch(
        &self,
        try_body: &StructuredStatement,
        handler: &StructuredStatement,
        caught: Option<&SemanticExpression>,
        catch_type: Option<&TypeConstraint>,
        evidence: &EvidenceSet,
    ) -> Option<StructuredStatement> {
        let caught = caught?;
        if !Self::is_catch_all_catch_type(catch_type) {
            return None;
        }
        let caught_id = local_id(caught)?;

        let mut clauses: Vec<CatchClause> = Vec::new();
        let mut terminated_by_rethrow = false;
        let mut current = handler.clone();
        let mut steps = 0;
        while steps < 16 {
            steps += 1;
            let Some(step) = Self::try_extract_dispatch_step(&current, caught) else {
                break;
            };

            if let Some(bound_local) = &step.bound_local
                && let Some(bound_id) = local_id(bound_local)
                && bound_id != caught_id
                && (self.read_outside(&current, bound_id)
                    || step
                        .else_tail
                        .as_ref()
                        .is_some_and(|tail| Self::count_reads(tail.as_ref(), bound_id) > 0))
            {
                return None;
            }

            let clause_local = match &step.bound_local {
                Some(specific) => with_local_type(specific, step.catch_type.clone()),
                None => with_local_type(caught, step.catch_type.clone()),
            };
            let clause_id = local_id(&clause_local).unwrap_or(caught_id);

            let rewritten_body = Self::rewrite_clause_expressions(
                &step.matched_body,
                caught_id,
                &clause_local,
                &step.catch_type,
            );
            let rewritten_filter = step.filter.as_ref().map(|filter| {
                SemanticExpressionMap::map(filter.clone(), &|expr: Arc<SemanticExpression>| {
                    Arc::new(Self::rewrite_clause_leaf(
                        expr.as_ref(),
                        caught_id,
                        &clause_local,
                        &step.catch_type,
                    ))
                })
            });
            let uses_local = Self::is_local_read(&rewritten_body, clause_id, false)
                || rewritten_filter
                    .as_ref()
                    .is_some_and(|filter| uses_local_expr(filter.as_ref(), clause_id));

            clauses.push(CatchClause {
                body: Box::new(rewritten_body),
                evidence: step.evidence.clone(),
                exception: if uses_local {
                    Some(Arc::new(clause_local.clone()))
                } else {
                    None
                },
                catch_type: Some(step.catch_type.clone()),
                filter: rewritten_filter,
            });

            let Some(else_tail) = step.else_tail else {
                // 正常 fallthrough 到 catch 之外（非 rethrow）：不能丢弃未匹配路径，放弃拆分。
                return None;
            };

            if Self::is_bare_rethrow_block(else_tail.as_ref(), caught_id) {
                terminated_by_rethrow = true;
                break;
            }

            if Self::try_extract_dispatch_step(else_tail.as_ref(), caught).is_none() {
                // 尾部 else 是兜底 catch (Exception e) 分支。
                let uses_tail_ex = Self::is_local_read(else_tail.as_ref(), caught_id, false);
                clauses.push(CatchClause {
                    body: else_tail,
                    evidence: evidence.clone(),
                    exception: if uses_tail_ex {
                        Some(Arc::new(caught.clone()))
                    } else {
                        None
                    },
                    catch_type: Some(catch_type.cloned().unwrap_or_else(|| {
                        StructuredCxxPersonality::exception_reference(evidence)
                    })),
                    filter: None,
                });
                break;
            }

            current = *else_tail;
        }

        if clauses.is_empty() {
            return None;
        }

        if clauses.len() == 1
            && !(terminated_by_rethrow
                && (clauses[0].filter.is_some()
                    || !Self::is_catch_all_catch_type(clauses[0].catch_type.as_ref())))
        {
            return None;
        }

        if clauses.len() == 1 && clauses[0].filter.is_none() {
            // 单 typed catch 且无 when 过滤器时保留标准单处理器 Try 形态，与现有所有下游 pass 兼容。
            let single = clauses.into_iter().next().expect("len checked above");
            return Some(make_try(
                try_body.clone(),
                *single.body,
                evidence.clone(),
                single.exception,
                single.catch_type,
            ));
        }

        Some(StructuredStatement::Try {
            body: Box::new(try_body.clone()),
            handler: Box::new(StructuredStatementFactory::block(
                [] as [StructuredStatement; 0]
            )),
            evidence: evidence.clone(),
            exception: None,
            catch_type: None,
            is_finally: false,
            catches: Arc::from(clauses),
            finally: None,
            is_fault: false,
        })
    }

    fn try_extract_dispatch_step(
        block: &StructuredStatement,
        caught: &SemanticExpression,
    ) -> Option<CatchDispatchStep> {
        let caught_id = local_id(caught)?;
        let visible: Vec<StructuredStatement> = block_statements(&Self::unwrap_single_block(block))
            .into_iter()
            .filter(|statement| !StructuredContinuation::is_invisible(statement))
            .collect();
        if visible.is_empty() {
            return None;
        }

        let mut bound_local: Option<SemanticExpression> = None;
        let mut bound_type: Option<TypeConstraint> = None;
        let mut if_index = 0usize;

        // 形态 1：`e1 = ex as T1; if (e1 != null [&& filter]) { H1 } else { ... }`
        if visible.len() >= 2 {
            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } = &visible[0]
                && let SemanticExpressionKind::Unary { operator, operand } = &value.kind
                && operator.as_ref() == "as"
                && matches!(target.kind, SemanticExpressionKind::Local { .. })
                && let Some(as_type) = managed_reference_key(&value.ty)
                && Self::is_caught_ref(operand.as_ref(), caught_id)
            {
                let _ = as_type;
                bound_local = Some((**target).clone());
                bound_type = Some(value.ty.clone());
                if_index = 1;
            }
        }

        if if_index >= visible.len() {
            return None;
        }
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = &visible[if_index]
        else {
            return None;
        };

        let trailing: Vec<StructuredStatement> = visible[if_index + 1..].iter().cloned().collect();
        let else_block: StructuredStatement;
        if let Some(explicit_else) = otherwise {
            if !trailing.is_empty() {
                // if/else 之后还有共享语句：除非两臂都不落出，否则不能直接拆成多个独立 catch。
                return None;
            }
            else_block = (**explicit_else).clone();
        } else if !trailing.is_empty()
            && !StructuredContinuation::can_complete_normally(then.as_ref())
        {
            // 提前退出守卫：`if (e1 == null) throw; H1;` 或 `if (e1 != null) { H1; return; } ...`
            else_block = StructuredStatementFactory::block(trailing);
        } else {
            return None;
        }

        if let Some((pos_type, pos_local, pos_filter)) = Self::try_match_positive_type_condition(
            condition.as_ref(),
            caught_id,
            bound_local.as_ref(),
            bound_type.as_ref(),
        ) {
            return Some(CatchDispatchStep {
                catch_type: pos_type,
                bound_local: pos_local,
                filter: pos_filter,
                matched_body: (**then).clone(),
                else_tail: Some(Box::new(else_block)),
                evidence: evidence.clone(),
            });
        }

        if let Some((neg_type, neg_local, neg_filter)) = Self::try_match_negated_type_condition(
            condition.as_ref(),
            caught_id,
            bound_local.as_ref(),
            bound_type.as_ref(),
        ) {
            return Some(CatchDispatchStep {
                catch_type: neg_type,
                bound_local: neg_local,
                filter: neg_filter,
                matched_body: else_block,
                else_tail: Some(then.clone()),
                evidence: evidence.clone(),
            });
        }

        None
    }

    fn try_match_positive_type_condition(
        condition: &SemanticExpression,
        caught_id: i32,
        bound_local: Option<&SemanticExpression>,
        bound_type: Option<&TypeConstraint>,
    ) -> Option<(
        TypeConstraint,
        Option<SemanticExpression>,
        Option<Arc<SemanticExpression>>,
    )> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
            && operator.as_ref() == "&&"
        {
            let (catch_type, matched_local) = Self::try_match_positive_type_atom(
                left.as_ref(),
                caught_id,
                bound_local,
                bound_type,
            )?;
            return Some((catch_type, matched_local, Some(right.clone())));
        }

        let (catch_type, matched_local) =
            Self::try_match_positive_type_atom(condition, caught_id, bound_local, bound_type)?;
        Some((catch_type, matched_local, None))
    }

    fn try_match_negated_type_condition(
        condition: &SemanticExpression,
        caught_id: i32,
        bound_local: Option<&SemanticExpression>,
        bound_type: Option<&TypeConstraint>,
    ) -> Option<(
        TypeConstraint,
        Option<SemanticExpression>,
        Option<Arc<SemanticExpression>>,
    )> {
        if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind
            && operator.as_ref() == "!"
        {
            return Self::try_match_positive_type_condition(
                operand.as_ref(),
                caught_id,
                bound_local,
                bound_type,
            );
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
            && operator.as_ref() == "||"
        {
            let (catch_type, matched_local) = Self::try_match_negated_type_atom(
                left.as_ref(),
                caught_id,
                bound_local,
                bound_type,
            )?;
            return Some((
                catch_type,
                matched_local,
                Some(StructuredStatementFactory::negate(right)),
            ));
        }

        let (catch_type, matched_local) =
            Self::try_match_negated_type_atom(condition, caught_id, bound_local, bound_type)?;
        Some((catch_type, matched_local, None))
    }

    fn try_match_positive_type_atom(
        expr: &SemanticExpression,
        caught_id: i32,
        bound_local: Option<&SemanticExpression>,
        bound_type: Option<&TypeConstraint>,
    ) -> Option<(TypeConstraint, Option<SemanticExpression>)> {
        if let SemanticExpressionKind::Unary { operator, operand } = &expr.kind
            && operator.as_ref() == "is"
            && managed_reference_key(&expr.ty).is_some()
            && Self::is_caught_ref(operand.as_ref(), caught_id)
        {
            return Some((expr.ty.clone(), None));
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expr.kind
            && operator.as_ref() == "!="
        {
            let tested = if Self::is_null_literal(right.as_ref()) {
                Some(left.as_ref())
            } else if Self::is_null_literal(left.as_ref()) {
                Some(right.as_ref())
            } else {
                None
            };
            if let Some(tested) = tested {
                return Self::try_extract_as_target(tested, caught_id, bound_local, bound_type);
            }
        }

        None
    }

    fn try_match_negated_type_atom(
        expr: &SemanticExpression,
        caught_id: i32,
        bound_local: Option<&SemanticExpression>,
        bound_type: Option<&TypeConstraint>,
    ) -> Option<(TypeConstraint, Option<SemanticExpression>)> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expr.kind
            && operator.as_ref() == "=="
        {
            let tested = if Self::is_null_literal(right.as_ref()) {
                Some(left.as_ref())
            } else if Self::is_null_literal(left.as_ref()) {
                Some(right.as_ref())
            } else {
                None
            };
            if let Some(tested) = tested {
                return Self::try_extract_as_target(tested, caught_id, bound_local, bound_type);
            }
        }

        None
    }

    fn try_extract_as_target(
        tested: &SemanticExpression,
        caught_id: i32,
        bound_local: Option<&SemanticExpression>,
        bound_type: Option<&TypeConstraint>,
    ) -> Option<(TypeConstraint, Option<SemanticExpression>)> {
        if let (Some(bound_local), Some(bound_type)) = (bound_local, bound_type)
            && local_id(tested) == local_id(bound_local)
            && matches!(tested.kind, SemanticExpressionKind::Local { .. })
        {
            return Some((bound_type.clone(), Some(bound_local.clone())));
        }

        if let SemanticExpressionKind::Unary { operator, operand } = &tested.kind
            && operator.as_ref() == "as"
            && managed_reference_key(&tested.ty).is_some()
            && Self::is_caught_ref(operand.as_ref(), caught_id)
        {
            return Some((tested.ty.clone(), None));
        }

        None
    }

    fn is_caught_ref(expr: &SemanticExpression, caught_id: i32) -> bool {
        local_id(expr) == Some(caught_id) || StructuredCxxPersonality::is_caught_exception(expr)
    }

    fn is_null_literal(expr: &SemanticExpression) -> bool {
        matches!(
            &expr.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expr).is_some_and(|zero| zero == 0)
    }

    fn is_catch_all_catch_type(catch_type: Option<&TypeConstraint>) -> bool {
        match catch_type {
            None => true,
            Some(TypeConstraint::Unknown { .. }) => true,
            Some(TypeConstraint::ManagedReference { ty, .. }) => match ty {
                None => true,
                Some(key) => {
                    key.namespace.as_ref() == "System"
                        && matches!(key.name.as_ref(), "Exception" | "Object")
                }
            },
            Some(_) => false,
        }
    }

    fn unwrap_single_block(block: &StructuredStatement) -> StructuredStatement {
        let mut current = block.clone();
        loop {
            let statements = block_statements(&current);
            if statements.len() == 1 && matches!(statements[0], StructuredStatement::Block { .. }) {
                current = statements.into_iter().next().expect("len checked above");
                continue;
            }
            return current;
        }
    }

    fn is_bare_rethrow_block(block: &StructuredStatement, caught_id: i32) -> bool {
        let visible: Vec<StructuredStatement> = block_statements(&Self::unwrap_single_block(block))
            .into_iter()
            .filter(|statement| !StructuredContinuation::is_invisible(statement))
            .collect();
        if visible.len() != 1 {
            return false;
        }

        match &visible[0] {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Throw {
                                value, is_rethrow, ..
                            },
                        ..
                    },
                ..
            } => {
                // NOTE(port): C# 的 `Value: null`（裸 `throw;`）在 Rust 侧是
                // `is_rethrow` 标记 + `ConstValue::Null` 值（见 `SemanticStatement::bare_rethrow`）。
                *is_rethrow
                    || matches!(
                        &value.kind,
                        SemanticExpressionKind::Constant {
                            value: ConstValue::Null,
                            ..
                        }
                    )
                    || matches!(
                        &value.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.as_ref() == "rethrow"
                    )
                    || Self::is_caught_ref(value.as_ref(), caught_id)
            }
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value },
                        ..
                    },
                ..
            } => {
                StructuredCxxPersonality::is_cxa_throw(value.as_ref())
                    || StructuredCxxPersonality::is_personality_only(block, true)
                        && StructuredCxxPersonality::contains_unwind(block, false)
            }
            _ => false,
        }
    }

    fn rewrite_clause_expressions(
        body: &StructuredStatement,
        caught_id: i32,
        clause_local: &SemanticExpression,
        catch_type: &TypeConstraint,
    ) -> StructuredStatement {
        StructuredExpressionMap::map_block(
            body,
            &|expr: Arc<SemanticExpression>| {
                Arc::new(Self::rewrite_clause_leaf(
                    expr.as_ref(),
                    caught_id,
                    clause_local,
                    catch_type,
                ))
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        )
    }

    fn rewrite_clause_leaf(
        expr: &SemanticExpression,
        caught_id: i32,
        clause_local: &SemanticExpression,
        catch_type: &TypeConstraint,
    ) -> SemanticExpression {
        if let SemanticExpressionKind::Unary { operator, operand } = &expr.kind
            && matches!(operator.as_ref(), "as" | "cast")
            && Self::is_caught_ref(operand.as_ref(), caught_id)
            && TypeConstraintShape::same(Some(&expr.ty), Some(catch_type))
        {
            return clause_local.clone();
        }

        if let Some(id) = local_id(expr)
            && (Some(id) == local_id(clause_local) || id == caught_id)
        {
            return clause_local.clone();
        }

        expr.clone()
    }

    fn fold_wrapper_loads(&mut self, handler: &StructuredStatement) -> StructuredStatement {
        let mut wrappers: HashSet<i32> = HashSet::new();
        self.fold_wrapper_block(handler, &mut wrappers)
    }

    fn fold_wrapper_block(
        &mut self,
        block: &StructuredStatement,
        wrappers: &mut HashSet<i32>,
    ) -> StructuredStatement {
        let folded: Vec<StructuredStatement> = block_statements(block)
            .iter()
            .map(|item| self.fold_wrapper_statement(item, wrappers))
            .collect();
        StructuredStatementFactory::block(folded)
    }

    fn fold_wrapper_statement(
        &mut self,
        statement: &StructuredStatement,
        wrappers: &mut HashSet<i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::fold_wrapper_semantic(semantic, wrappers),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => self.fold_wrapper_block(statement, wrappers),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: Arc::new(Self::fold_wrapper_expr(condition.as_ref(), wrappers)),
                then: Box::new(self.fold_wrapper_block(then.as_ref(), &mut wrappers.clone())),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(self.fold_wrapper_block(otherwise.as_ref(), &mut wrappers.clone()))
                }),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: Arc::new(Self::fold_wrapper_expr(condition.as_ref(), wrappers)),
                body: Box::new(self.fold_wrapper_block(body.as_ref(), &mut wrappers.clone())),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.fold_wrapper_block(body.as_ref(), &mut wrappers.clone())),
                condition: Arc::new(Self::fold_wrapper_expr(condition.as_ref(), wrappers)),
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
                initializer: fold_assign_or(
                    Self::fold_wrapper_semantic(initializer, wrappers),
                    initializer.clone(),
                ),
                extra_initializers: if extra_initializers.is_empty() {
                    extra_initializers.clone()
                } else {
                    Arc::from(
                        extra_initializers
                            .iter()
                            .map(|extra| {
                                fold_assign_or(
                                    Self::fold_wrapper_semantic(extra, wrappers),
                                    extra.clone(),
                                )
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                condition: Arc::new(Self::fold_wrapper_expr(condition.as_ref(), wrappers)),
                iterator: fold_assign_or(
                    Self::fold_wrapper_semantic(iterator, wrappers),
                    iterator.clone(),
                ),
                extra_iterators: if extra_iterators.is_empty() {
                    extra_iterators.clone()
                } else {
                    Arc::from(
                        extra_iterators
                            .iter()
                            .map(|extra| {
                                fold_assign_or(
                                    Self::fold_wrapper_semantic(extra, wrappers),
                                    extra.clone(),
                                )
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                body: Box::new(self.fold_wrapper_block(body.as_ref(), &mut wrappers.clone())),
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
                collection: Arc::new(Self::fold_wrapper_expr(collection.as_ref(), wrappers)),
                body: Box::new(self.fold_wrapper_block(body.as_ref(), &mut wrappers.clone())),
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
                initializer: Arc::new(Self::fold_wrapper_expr(initializer.as_ref(), wrappers)),
                body: Box::new(self.fold_wrapper_block(body.as_ref(), &mut wrappers.clone())),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: Arc::new(Self::fold_wrapper_expr(selector.as_ref(), wrappers)),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|case| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = case
                            else {
                                return case.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(
                                    self.fold_wrapper_block(body.as_ref(), &mut wrappers.clone()),
                                ),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.fold_wrapper_block(default.as_ref(), &mut wrappers.clone())),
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
                body: Box::new(self.fold_wrapper_block(body.as_ref(), &mut wrappers.clone())),
                handler: Box::new(self.fold_wrapper_block(handler.as_ref(), &mut wrappers.clone())),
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
                            .map(|clause| CatchClause {
                                body: Box::new(self.fold_wrapper_block(
                                    clause.body.as_ref(),
                                    &mut wrappers.clone(),
                                )),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.as_ref().map(|filter| {
                                    Arc::new(Self::fold_wrapper_expr(filter.as_ref(), wrappers))
                                }),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally.as_ref().map(|fin| {
                    Box::new(self.fold_wrapper_block(fin.as_ref(), &mut wrappers.clone()))
                }),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn fold_wrapper_semantic(
        statement: &SemanticStatement,
        wrappers: &mut HashSet<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let folded_value = Self::fold_wrapper_expr(value.as_ref(), wrappers);
                if let Some(id) = local_id(target.as_ref()) {
                    if StructuredCxxPersonality::is_caught_wrapper(&folded_value)
                        || StructuredCxxPersonality::is_begin_catch(&folded_value)
                    {
                        wrappers.insert(id);
                    } else {
                        wrappers.remove(&id);
                    }
                }

                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(folded_value),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Arc::new(Self::fold_wrapper_expr(value.as_ref(), wrappers)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value
                        .as_ref()
                        .map(|value| Arc::new(Self::fold_wrapper_expr(value.as_ref(), wrappers))),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Arc::new(Self::fold_wrapper_expr(value.as_ref(), wrappers)),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn fold_wrapper_expr(
        expression: &SemanticExpression,
        wrappers: &HashSet<i32>,
    ) -> SemanticExpression {
        if let Some(source) = StructuredCxxPersonality::try_offset_zero_load(expression)
            && Self::is_wrapper_source(source, wrappers)
        {
            return StructuredCxxPersonality::caught_exception(&expression.evidence);
        }

        rebuild_selected_children(expression, &|child| {
            Self::fold_wrapper_expr(child, wrappers)
        })
    }

    fn is_wrapper_source(expression: &SemanticExpression, wrappers: &HashSet<i32>) -> bool {
        StructuredCxxPersonality::is_wrapper_binding(expression)
            || local_id(expression).is_some_and(|id| wrappers.contains(&id))
    }

    /// `existing`：这个 try 已经定下的 catch 变量（本趟再跑一遍时）：它的绑定当时已经删掉。
    fn promote_caught_exception(
        &mut self,
        handler: &StructuredStatement,
        existing: Option<SemanticExpression>,
    ) -> (
        StructuredStatement,
        Option<SemanticExpression>,
        Option<TypeConstraint>,
    ) {
        // `catch (T e)` 的类型过滤：il2cpp 在落地点先算 class_is_assignable_from(T 的 klass, ex->klass)，
        // 不匹配就再抛。再抛臂已经剥掉，这里把那次调用取走：它给出 catch 的类型，本身不是用户语句。
        let (mut handler, mut filtered_type) = Self::extract_catch_type_filter(handler);

        let mut exception: Option<SemanticExpression> = None;
        Self::collect_caught_assigns(&handler, &mut exception);

        // 接异常的局部在处理器外面还有读：async 方法里 C# 编译器把 finally 摊开，catch 把异常存进局部，finally 体之后 `if (ex != null) throw ex`。
        // 它不是 catch 变量（catch 变量出不了处理器），绑定也不是残渣：另开一个 catch 变量，这句写成 `ex = e`。按「处理器里没读」删掉就是吞异常。
        if let Some(stored) = exception.clone()
            && let Some(stored_id) = local_id(&stored)
            && self.read_outside(&handler, stored_id)
            && let Some(own) = self
                .t_numbering
                .as_mut()
                .and_then(|numbering| numbering.allocate(stored_id))
        {
            let caught_type = filtered_type
                .clone()
                .unwrap_or_else(|| StructuredCxxPersonality::exception_reference(&stored.evidence));
            let variable = SemanticExpression::local(
                own,
                Some(Arc::from("e")),
                caught_type.clone(),
                stored.evidence.clone(),
            );
            let rewritten = Self::rewrite_handler_block(&handler, &|expr| {
                if StructuredCxxPersonality::is_caught_exception(expr.as_ref()) {
                    Arc::new(variable.clone())
                } else {
                    expr
                }
            });
            return (rewritten, Some(variable), Some(caught_type));
        }

        if let Some(caught) = exception.clone() {
            handler = Self::unify_caught_aliases(&handler, &caught);
        } else if let Some(kept) = existing.clone()
            && local_id(&kept).is_some_and(|id| Self::is_local_read(&handler, id, true))
        {
            // 上一趟已经把 catch 变量定下、删了它的绑定，处理器还在读它：就是它。不能退到包装对象——类型过滤
            // 收进了臂里受 finally 落地点保护的嵌套 try 时，begin_catch 的包装局部还被过滤读着，会顶替掉 catch 变量，
            // 原 catch 变量的读就没了定义（ConsentWrapperAndroid.InvokeLoadMessage 的 ex.Message）。
            exception = Some(kept.clone());
            if filtered_type.is_none() {
                filtered_type = Some(kept.ty.clone());
            }
        } else {
            Self::collect_wrapper_assigns(&handler, &mut exception);
        }

        let exception_id = exception.as_ref().and_then(|caught| local_id(caught));
        if exception.is_none()
            || !exception_id.is_some_and(|id| Self::is_local_read(&handler, id, true))
        {
            return (
                Self::drop_unread_bindings(&handler, None),
                None,
                filtered_type,
            );
        }

        let exception = exception.expect("checked above");
        let exception_type = filtered_type
            .clone()
            .unwrap_or_else(|| StructuredCxxPersonality::exception_reference(&exception.evidence));
        let mut typed = exception.clone();
        typed.ty = exception_type.clone();
        if let SemanticExpressionKind::Local { preferred_name, .. } = &mut typed.kind
            && preferred_name.as_ref().is_none_or(|name| name.is_empty())
        {
            *preferred_name = Some(Arc::from("e"));
        }
        let dropped = Self::drop_unread_bindings(&handler, Some(&typed));
        let bound = Self::bind_outer_caught_expressions(&dropped, &typed);
        let rewritten = Self::rewrite_handler_block(&bound, &|expr| {
            Arc::new(Self::retype_caught_local(expr.as_ref(), &typed))
        });
        (rewritten, Some(typed), Some(exception_type))
    }

    /// 落地点开头的 `flag = class_is_assignable_from(klass(T), ex->klass)`（helper 地址对不上时是
    /// `call.unknown(call.unknown(typeof(T)) | typeof(T), load(load(ex)))`）。flag 只被那条已经剥掉的
    /// 再抛判断读过，取走整句、把 T 当 catch 类型。形状 2020–6000 一致：过滤永远在 begin_catch 之后、
    /// 用户语句之前。
    fn extract_catch_type_filter(
        handler: &StructuredStatement,
    ) -> (StructuredStatement, Option<TypeConstraint>) {
        let statements = block_statements(handler);
        for (index, statement) in statements.iter().enumerate() {
            let value: Option<SemanticExpression> = match statement {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target,
                                    value: assigned,
                                },
                            ..
                        },
                    ..
                } if local_id(target.as_ref())
                    .is_some_and(|flag_id| !Self::is_local_read(handler, flag_id, false)) =>
                {
                    Some((**assigned).clone())
                }
                // 过滤就写在再抛的条件里、没有先落进标志局部：剥再抛臂时留下的那一句（见 TryDropRethrowArm）。
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Expression { value: bare },
                            ..
                        },
                    ..
                } => Some((**bare).clone()),
                _ => None,
            };
            if let Some(value) = value
                && let Some(filtered) = Self::catch_type_filter(&value, statement.evidence())
            {
                let mut rest = statements.clone();
                rest.remove(index);
                return (StructuredStatementFactory::block(rest), Some(filtered));
            }
        }

        (handler.clone(), None)
    }

    /// 这个值是对捕获对象的一次类型过滤时，给出过滤的类型：
    /// 已经收成 `begin_catch as T` / `(T)begin_catch` 的（FoldWrapperLoads 可能先把 begin_catch 收成 caught.exception，类型仍在 SSA 上），
    /// 或者还是 `class_is_assignable_from(klass(T), ex->klass)` 那次调用。
    fn catch_type_filter(
        value: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        if let Some(as_type) = Self::try_begin_catch_as_type(value) {
            return Some(as_type);
        }
        if let Some(as_type) = Self::try_typed_caught_binding(value) {
            return Some(as_type);
        }

        let arguments = Self::unknown_call_arguments(value)?;
        if arguments.len() == 2
            && let Some(ty) = Self::type_of_klass_argument(&arguments[0])
            && Self::is_exception_klass_load(&arguments[1])
        {
            return Some(Self::catchable_type(ty, evidence));
        }
        None
    }

    fn try_begin_catch_as_type(value: &SemanticExpression) -> Option<TypeConstraint> {
        let mut current = value;
        for _depth in 0..3 {
            let SemanticExpressionKind::Unary { operator, operand } = &current.kind else {
                return None;
            };
            if !matches!(operator.as_ref(), "as" | "cast") {
                return None;
            }

            if StructuredCxxPersonality::is_begin_catch(operand.as_ref())
                || StructuredCxxPersonality::is_caught_wrapper(operand.as_ref())
                || StructuredCxxPersonality::is_caught_exception(operand.as_ref())
            {
                return if managed_reference_key(&current.ty).is_some() {
                    Some(current.ty.clone())
                } else {
                    None
                };
            }

            current = operand.as_ref();
        }

        None
    }

    fn try_typed_caught_binding(value: &SemanticExpression) -> Option<TypeConstraint> {
        if !StructuredCxxPersonality::is_caught_exception(value)
            && !StructuredCxxPersonality::is_caught_wrapper(value)
        {
            return None;
        }

        if let Some(key) = managed_reference_key(&value.ty)
            && key.name.as_ref() != "Exception"
        {
            return Some(value.ty.clone());
        }

        None
    }

    /// `call.unknown` 的实参表，intrinsic 与 Call 两种载体、外面可能套着宽度转换。
    fn unknown_call_arguments(expression: &SemanticExpression) -> Option<Vec<SemanticExpression>> {
        let mut current = expression;
        for _depth in 0..3 {
            let SemanticExpressionKind::Unary { operand, .. } = &current.kind else {
                break;
            };
            current = operand.as_ref();
        }

        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "call.unknown" => Some(arguments.iter().cloned().collect()),
            SemanticExpressionKind::Call {
                display_name,
                receiver,
                arguments,
                ..
            } if display_name.as_ref() == "call.unknown" => {
                let mut all: Vec<SemanticExpression> = Vec::new();
                if let Some(receiver) = receiver {
                    all.push((**receiver).clone());
                }
                all.extend(arguments.iter().cloned());
                Some(all)
            }
            _ => None,
        }
    }

    /// C# 的 catch 类型必须派生自 `Exception`。`il2cpp_defaults.object_class`
    /// 的过滤对每个托管异常都成立，源码就是 `catch (Exception)`。
    fn catchable_type(ty: TypeKey, evidence: &EvidenceSet) -> TypeConstraint {
        let ty = if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Object" {
            TypeKey::new(
                if ty.assembly.is_empty() {
                    "mscorlib.dll"
                } else {
                    ty.assembly.as_ref()
                },
                "System",
                "Exception",
            )
        } else {
            ty
        };

        TypeConstraint::ManagedReference {
            ty: Some(ty),
            evidence: evidence.clone(),
        }
    }

    fn type_of_klass_argument(expression: &SemanticExpression) -> Option<TypeKey> {
        let mut current = expression;
        for _depth in 0..3 {
            match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.starts_with("metadata.type") || name.starts_with("typeof:") => {
                    // 名字里是被引用的类型；intrinsic 自己的 Type 在别的趟里可能已被定成 System.Type。
                    if let Some((assembly, full_name)) = try_parse_type_usage_name(name)
                        && let Some(parsed) = type_key_from_full_name(&assembly, &full_name)
                    {
                        return Some(parsed);
                    }

                    return match &current.ty {
                        TypeConstraint::ManagedReference {
                            ty: Some(typed), ..
                        } if typed.name.as_ref() != "Type" => Some(typed.clone()),
                        _ => None,
                    };
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "call.unknown" && arguments.len() == 1 => {
                    current = &arguments[0];
                    continue;
                }
                SemanticExpressionKind::Unary { operand, .. } => {
                    current = operand.as_ref();
                    continue;
                }
                _ => return None,
            }
        }

        None
    }

    /// `ex->klass`：对已绑定的异常对象（或经 wrapper 再读一层）读偏移 0。
    fn is_exception_klass_load(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        if name.as_ref() != "load.unknown" || arguments.is_empty() {
            return false;
        }
        if arguments.len() == 2
            && !SemanticConstants::try_int64(&arguments[1]).is_some_and(|offset| offset == 0)
        {
            return false;
        }
        if arguments.len() > 2 {
            return false;
        }

        let target = &arguments[0];
        matches!(target.kind, SemanticExpressionKind::Local { .. })
            || StructuredCxxPersonality::is_caught_exception(target)
            || (matches!(
                &target.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if name.as_ref() == "load.unknown" && arguments.len() == 1
            ) && {
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &target.kind
                else {
                    unreachable!("checked above")
                };
                let wrapper = &arguments[0];
                matches!(wrapper.kind, SemanticExpressionKind::Local { .. })
                    || StructuredCxxPersonality::is_caught_exception(wrapper)
                    || matches!(
                        &wrapper.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.as_ref() == CAUGHT_WRAPPER_NAME
                    )
            })
    }

    fn retype_caught_local(
        expression: &SemanticExpression,
        typed: &SemanticExpression,
    ) -> SemanticExpression {
        if local_id(expression).is_some_and(|id| Some(id) == local_id(typed)) {
            return typed.clone();
        }

        rebuild_selected_children(expression, &|child| Self::retype_caught_local(child, typed))
    }

    fn collect_caught_assigns(
        statement: &StructuredStatement,
        exception: &mut Option<SemanticExpression>,
    ) {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if StructuredCxxPersonality::is_caught_exception(value.as_ref()) => {
                *exception = Some((**target).clone());
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_caught_assigns(child, exception);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_caught_assigns(then.as_ref(), exception);
                if let Some(otherwise) = otherwise {
                    Self::collect_caught_assigns(otherwise.as_ref(), exception);
                }
            }
            StructuredStatement::Try { body, finally, .. } => {
                // 仅深入外层 catch 作用域内的 try 体与 finally；嵌套 catch 处理器属于它自己的异常作用域，
                // 绝不能把内层 catch 的异常局部错认成外层 catch 变量。
                Self::collect_caught_assigns(body.as_ref(), exception);
                if let Some(finally_block) = finally {
                    Self::collect_caught_assigns(finally_block.as_ref(), exception);
                }
            }
            _ => {}
        }
    }

    /// 同一个异常对象常同时落在两个寄存器里：catch 类型过滤后的 ex（`as(begin_catch)`）和 il2cpp 的 `__exception_local`。
    /// 只被赋过 `caught.exception()` 的局部都是这个 catch 变量：读一起换成选中的那颗（绑定随之重复，随后一起删），
    /// 否则落选那颗的读就没了定义（HeseriKit 的 `catch (Exception e)` 里 `e.Message` 写成「未定义局部值」）。
    fn unify_caught_aliases(
        handler: &StructuredStatement,
        caught: &SemanticExpression,
    ) -> StructuredStatement {
        let mut aliases: HashSet<i32> = HashSet::new();
        Self::collect_caught_ids(handler, &mut aliases);
        if let Some(caught_id) = local_id(caught) {
            aliases.remove(&caught_id);
        }
        aliases.retain(|id| !Self::written_besides_binding(handler, *id));
        if aliases.is_empty() {
            handler.clone()
        } else {
            StructuredExpressionMap::map_block(
                handler,
                &|expr: Arc<SemanticExpression>| {
                    if local_id(expr.as_ref()).is_some_and(|id| aliases.contains(&id)) {
                        Arc::new(caught.clone())
                    } else {
                        expr
                    }
                },
                None::<&fn(&SemanticStatement) -> SemanticStatement>,
            )
        }
    }

    fn collect_caught_ids(statement: &StructuredStatement, ids: &mut HashSet<i32>) {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if StructuredCxxPersonality::is_caught_exception(value.as_ref())
                || StructuredCxxPersonality::is_caught_wrapper(value.as_ref()) =>
            {
                // 包装局部上的零位移读已经收了（FoldWrapperLoads），还在读它的是落地点上逐类型的过滤（`x = 包装 as T`）：过滤的就是异常对象。
                if let Some(id) = local_id(target.as_ref()) {
                    ids.insert(id);
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_caught_ids(child, ids);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_caught_ids(then.as_ref(), ids);
                if let Some(otherwise) = otherwise {
                    Self::collect_caught_ids(otherwise.as_ref(), ids);
                }
            }
            StructuredStatement::Try { body, finally, .. } => {
                Self::collect_caught_ids(body.as_ref(), ids);
                if let Some(finally_block) = finally {
                    Self::collect_caught_ids(finally_block.as_ref(), ids);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => {
                Self::collect_caught_ids(body.as_ref(), ids);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        continue;
                    };
                    Self::collect_caught_ids(body.as_ref(), ids);
                }
                Self::collect_caught_ids(default.as_ref(), ids);
            }
            _ => {}
        }
    }

    fn written_besides_binding(statement: &StructuredStatement, id: i32) -> bool {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if local_id_of(target.as_ref()) == Some(id)
                && (StructuredCxxPersonality::is_caught_exception(value.as_ref())
                    || StructuredCxxPersonality::is_caught_wrapper(value.as_ref())) =>
            {
                false
            }
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::written_besides_binding(item, id)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::written_besides_binding(then.as_ref(), id)
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        Self::written_besides_binding(otherwise.as_ref(), id)
                    })
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                Self::written_besides_binding(body.as_ref(), id)
                    || finally
                        .as_ref()
                        .is_some_and(|fin| Self::written_besides_binding(fin.as_ref(), id))
                    || StructuredLocalWrites::writes(handler.as_ref(), id)
                    || (!catches.is_empty()
                        && catches
                            .iter()
                            .any(|clause| StructuredLocalWrites::writes(clause.body.as_ref(), id)))
            }
            StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
                Self::written_besides_binding(body.as_ref(), id)
            }
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                evidence,
                ..
            } => {
                StructuredLocalWrites::writes(
                    &StructuredStatement::Semantic {
                        statement: initializer.clone(),
                        evidence: evidence.clone(),
                    },
                    id,
                ) || StructuredLocalWrites::writes(
                    &StructuredStatement::Semantic {
                        statement: iterator.clone(),
                        evidence: evidence.clone(),
                    },
                    id,
                ) || Self::written_besides_binding(body.as_ref(), id)
            }
            StructuredStatement::ForEach { item, body, .. } => {
                item.as_ref().and_then(|item| local_id(item.as_ref())) == Some(id)
                    || Self::written_besides_binding(body.as_ref(), id)
            }
            StructuredStatement::Using { resource, body, .. } => {
                local_id_of(resource.as_ref()) == Some(id)
                    || Self::written_besides_binding(body.as_ref(), id)
            }
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|item| match item {
                    StructuredStatement::SwitchCase { body, .. } => {
                        Self::written_besides_binding(body.as_ref(), id)
                    }
                    _ => false,
                }) || Self::written_besides_binding(default.as_ref(), id)
            }
            _ => StructuredLocalWrites::writes(statement, id),
        }
    }

    /// 仅在当前 catch 处理器自身作用域（含其内的 `try` 体与 `finally`，但不跨越嵌套 `catch`）中，
    /// 将残留的 `caught.exception()` / `caught.wrapper()` 替换为已定下的 catch 变量 `typed`
    /// （例如 `e = caught.exception()` 因 `e` 后续有别处赋值而未并入 `typed` 时，写成 `e = e2` 而非遗留未绑定内建）。
    fn bind_outer_caught_expressions(
        block: &StructuredStatement,
        typed: &SemanticExpression,
    ) -> StructuredStatement {
        fn replace(
            expr: Arc<SemanticExpression>,
            typed: &SemanticExpression,
        ) -> Arc<SemanticExpression> {
            if StructuredCxxPersonality::is_caught_exception(expr.as_ref())
                || StructuredCxxPersonality::is_caught_wrapper(expr.as_ref())
            {
                Arc::new(typed.clone())
            } else {
                expr
            }
        }

        fn visit(
            statement: &StructuredStatement,
            typed: &SemanticExpression,
        ) -> StructuredStatement {
            match statement {
                StructuredStatement::Semantic {
                    statement: semantic,
                    evidence,
                } => StructuredStatement::Semantic {
                    statement: SemanticExpressionMap::map_statement_evaluated(semantic, &|expr| {
                        replace(expr, typed)
                    }),
                    evidence: evidence.clone(),
                },
                StructuredStatement::Block { .. } => {
                    StructuredLandingPadCatchPass::bind_outer_caught_expressions(statement, typed)
                }
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } => StructuredStatement::If {
                    condition: SemanticExpressionMap::map_evaluated(condition.clone(), &|expr| {
                        replace(expr, typed)
                    }),
                    then: Box::new(visit(then.as_ref(), typed)),
                    otherwise: otherwise
                        .as_ref()
                        .map(|otherwise| Box::new(visit(otherwise.as_ref(), typed))),
                    evidence: evidence.clone(),
                },
                StructuredStatement::While {
                    condition,
                    body,
                    evidence,
                } => StructuredStatement::While {
                    condition: SemanticExpressionMap::map_evaluated(condition.clone(), &|expr| {
                        replace(expr, typed)
                    }),
                    body: Box::new(visit(body.as_ref(), typed)),
                    evidence: evidence.clone(),
                },
                StructuredStatement::DoWhile {
                    body,
                    condition,
                    evidence,
                } => StructuredStatement::DoWhile {
                    body: Box::new(visit(body.as_ref(), typed)),
                    condition: SemanticExpressionMap::map_evaluated(condition.clone(), &|expr| {
                        replace(expr, typed)
                    }),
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
                    initializer: SemanticExpressionMap::map_statement_evaluated(
                        initializer,
                        &|expr| replace(expr, typed),
                    ),
                    condition: SemanticExpressionMap::map_evaluated(condition.clone(), &|expr| {
                        replace(expr, typed)
                    }),
                    iterator: SemanticExpressionMap::map_statement_evaluated(iterator, &|expr| {
                        replace(expr, typed)
                    }),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                    body: Box::new(visit(body.as_ref(), typed)),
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
                    collection: SemanticExpressionMap::map_evaluated(collection.clone(), &|expr| {
                        replace(expr, typed)
                    }),
                    body: Box::new(visit(body.as_ref(), typed)),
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
                    initializer: SemanticExpressionMap::map_evaluated(
                        initializer.clone(),
                        &|expr| replace(expr, typed),
                    ),
                    body: Box::new(visit(body.as_ref(), typed)),
                    evidence: evidence.clone(),
                    is_lock: *is_lock,
                },
                StructuredStatement::Switch {
                    selector,
                    cases,
                    default,
                    evidence,
                } => StructuredStatement::Switch {
                    selector: SemanticExpressionMap::map_evaluated(selector.clone(), &|expr| {
                        replace(expr, typed)
                    }),
                    cases: Arc::from(
                        cases
                            .iter()
                            .map(|case| {
                                let StructuredStatement::SwitchCase {
                                    matches,
                                    body,
                                    evidence: case_evidence,
                                    includes_default,
                                } = case
                                else {
                                    return case.clone();
                                };
                                StructuredStatement::SwitchCase {
                                    matches: matches.clone(),
                                    body: Box::new(visit(body.as_ref(), typed)),
                                    evidence: case_evidence.clone(),
                                    includes_default: *includes_default,
                                }
                            })
                            .collect::<Vec<_>>(),
                    ),
                    default: Box::new(visit(default.as_ref(), typed)),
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
                    body: Box::new(visit(body.as_ref(), typed)),
                    handler: handler.clone(),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: finally
                        .as_ref()
                        .map(|fin| Box::new(visit(fin.as_ref(), typed))),
                    is_fault: *is_fault,
                },
                _ => statement.clone(),
            }
        }

        match block {
            StructuredStatement::Block {
                statements,
                evidence,
            } => StructuredStatement::Block {
                statements: Arc::from(
                    statements
                        .iter()
                        .map(|item| visit(item, typed))
                        .collect::<Vec<_>>(),
                ),
                evidence: evidence.clone(),
            },
            _ => visit(block, typed),
        }
    }

    fn collect_wrapper_assigns(
        statement: &StructuredStatement,
        exception: &mut Option<SemanticExpression>,
    ) {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if StructuredCxxPersonality::is_caught_wrapper(value.as_ref()) => {
                *exception = Some((**target).clone());
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_wrapper_assigns(child, exception);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_wrapper_assigns(then.as_ref(), exception);
                if let Some(otherwise) = otherwise {
                    Self::collect_wrapper_assigns(otherwise.as_ref(), exception);
                }
            }
            StructuredStatement::Try { body, .. } => {
                // 内层 try 的 body 仍属于当前外层 catch 作用域；内层 Handler / Catches 是内层自己的捕获变量，绝不可绑到外层 catch。
                Self::collect_wrapper_assigns(body.as_ref(), exception);
            }
            _ => {}
        }
    }

    /// 方法里这个局部被读的次数比这个处理器里多。
    fn read_outside(&self, handler: &StructuredStatement, local_id: i32) -> bool {
        self.t_method.as_ref().is_some_and(|method| {
            Self::count_reads(method.as_ref(), local_id) > Self::count_reads(handler, local_id)
        })
    }

    fn count_reads(statement: &StructuredStatement, local_id: i32) -> i32 {
        let mentions = StructuredExpressionWalk::all(statement)
            .iter()
            .filter(|local| local_id_of(local.as_ref()) == Some(local_id))
            .count() as i32;
        let targets = Cell::new(0i32);
        fn visit(statement: &StructuredStatement, local_id: i32, targets: &Cell<i32>) {
            if let StructuredStatement::Block { statements, .. } = statement {
                for inner in statements.iter() {
                    visit(inner, local_id, targets);
                }
                return;
            }

            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, .. },
                        ..
                    },
                ..
            } = statement
                && local_id_of(target.as_ref()) == Some(local_id)
            {
                targets.set(targets.get() + 1);
            }

            let _ = StructuredRewrite::map_children(
                statement,
                JumpScope::root(None),
                &|child: &StructuredStatement, _scope: JumpScope| {
                    for inner in block_statements(child) {
                        visit(&inner, local_id, targets);
                    }
                    child.clone()
                },
            );
        }

        visit(statement, local_id, &targets);
        mentions - targets.get()
    }

    fn is_local_read(statement: &StructuredStatement, local_id: i32, skip_binding: bool) -> bool {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    semantic @ SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } => {
                let _ = semantic;
                if skip_binding
                    && local_id_of(target.as_ref()) == Some(local_id)
                    && (StructuredCxxPersonality::is_caught_exception(value.as_ref())
                        || StructuredCxxPersonality::is_caught_wrapper(value.as_ref()))
                {
                    return false;
                }

                if local_id_of(target.as_ref()) == Some(local_id) {
                    return uses_local_expr(value.as_ref(), local_id);
                }

                uses_local_expr(value.as_ref(), local_id)
                    || uses_local_expr(target.as_ref(), local_id)
            }
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => uses_local_stmt(semantic, local_id),
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::is_local_read(item, local_id, skip_binding)),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                uses_local_expr(condition.as_ref(), local_id)
                    || Self::is_local_read(then.as_ref(), local_id, skip_binding)
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        Self::is_local_read(otherwise.as_ref(), local_id, skip_binding)
                    })
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                uses_local_expr(condition.as_ref(), local_id)
                    || Self::is_local_read(body.as_ref(), local_id, skip_binding)
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::is_local_read(body.as_ref(), local_id, skip_binding)
                    || uses_local_expr(condition.as_ref(), local_id)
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
                uses_local_stmt(initializer, local_id)
                    || (!extra_initializers.is_empty()
                        && extra_initializers
                            .iter()
                            .any(|extra| uses_local_stmt(extra, local_id)))
                    || uses_local_expr(condition.as_ref(), local_id)
                    || uses_local_stmt(iterator, local_id)
                    || (!extra_iterators.is_empty()
                        && extra_iterators
                            .iter()
                            .any(|extra| uses_local_stmt(extra, local_id)))
                    || Self::is_local_read(body.as_ref(), local_id, skip_binding)
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                uses_local_expr(collection.as_ref(), local_id)
                    || Self::is_local_read(body.as_ref(), local_id, skip_binding)
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                uses_local_expr(initializer.as_ref(), local_id)
                    || Self::is_local_read(body.as_ref(), local_id, skip_binding)
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                uses_local_expr(selector.as_ref(), local_id)
                    || cases.iter().any(|item| match item {
                        StructuredStatement::SwitchCase { body, .. } => {
                            Self::is_local_read(body.as_ref(), local_id, skip_binding)
                        }
                        _ => false,
                    })
                    || Self::is_local_read(default.as_ref(), local_id, skip_binding)
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                Self::is_local_read(body.as_ref(), local_id, skip_binding)
                    || Self::is_local_read(handler.as_ref(), local_id, skip_binding)
                    || (!catches.is_empty()
                        && catches.iter().any(|clause| {
                            clause
                                .filter
                                .as_ref()
                                .is_some_and(|filter| uses_local_expr(filter.as_ref(), local_id))
                                || Self::is_local_read(clause.body.as_ref(), local_id, skip_binding)
                        }))
                    || finally.as_ref().is_some_and(|fin| {
                        Self::is_local_read(fin.as_ref(), local_id, skip_binding)
                    })
            }
            _ => false,
        }
    }

    fn drop_unread_bindings(
        handler: &StructuredStatement,
        exception: Option<&SemanticExpression>,
    ) -> StructuredStatement {
        let mut reads: HashSet<i32> = HashSet::new();
        Self::collect_reads(handler, &mut reads, exception);
        Self::strip_bindings(handler, &reads, exception)
    }

    fn collect_reads(
        statement: &StructuredStatement,
        reads: &mut HashSet<i32>,
        exception: Option<&SemanticExpression>,
    ) {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    semantic @ SemanticStatement {
                        kind: SemanticStatementKind::Assign { .. },
                        ..
                    },
                ..
            } if Self::is_catch_binding(semantic, exception) => {}
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => {
                let exception_id = exception.and_then(local_id);
                let assign_target_id = match &semantic.kind {
                    SemanticStatementKind::Assign { target, .. } => local_id(target.as_ref()),
                    _ => None,
                };
                for node in SemanticExpressionWalk::all_statement(semantic) {
                    if let Some(id) = local_id(node.as_ref())
                        && (exception.is_none()
                            || Some(id) != exception_id
                            || assign_target_id.is_none()
                            || assign_target_id != Some(id))
                    {
                        reads.insert(id);
                    }
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_reads(child, reads, exception);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::add_local_reads(condition.as_ref(), reads);
                Self::collect_reads(then.as_ref(), reads, exception);
                if let Some(otherwise) = otherwise {
                    Self::collect_reads(otherwise.as_ref(), reads, exception);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                Self::add_local_reads(condition.as_ref(), reads);
                Self::collect_reads(body.as_ref(), reads, exception);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::collect_reads(body.as_ref(), reads, exception);
                Self::add_local_reads(condition.as_ref(), reads);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                evidence,
                ..
            } => {
                Self::collect_reads(
                    &StructuredStatement::Semantic {
                        statement: initializer.clone(),
                        evidence: evidence.clone(),
                    },
                    reads,
                    exception,
                );
                if !extra_initializers.is_empty() {
                    for init in extra_initializers.iter() {
                        Self::collect_reads(
                            &StructuredStatement::Semantic {
                                statement: init.clone(),
                                evidence: evidence.clone(),
                            },
                            reads,
                            exception,
                        );
                    }
                }
                Self::add_local_reads(condition.as_ref(), reads);
                Self::collect_reads(
                    &StructuredStatement::Semantic {
                        statement: iterator.clone(),
                        evidence: evidence.clone(),
                    },
                    reads,
                    exception,
                );
                if !extra_iterators.is_empty() {
                    for iter in extra_iterators.iter() {
                        Self::collect_reads(
                            &StructuredStatement::Semantic {
                                statement: iter.clone(),
                                evidence: evidence.clone(),
                            },
                            reads,
                            exception,
                        );
                    }
                }
                Self::collect_reads(body.as_ref(), reads, exception);
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                Self::add_local_reads(collection.as_ref(), reads);
                Self::collect_reads(body.as_ref(), reads, exception);
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                Self::add_local_reads(initializer.as_ref(), reads);
                Self::collect_reads(body.as_ref(), reads, exception);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::add_local_reads(selector.as_ref(), reads);
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = item else {
                        continue;
                    };
                    for matched in matches.iter() {
                        Self::add_local_reads(matched, reads);
                    }
                    Self::collect_reads(body.as_ref(), reads, exception);
                }
                Self::collect_reads(default.as_ref(), reads, exception);
            }
            StructuredStatement::Try { .. } => {
                for clause in statement.try_all_catches().iter() {
                    if let Some(filter) = &clause.filter {
                        Self::add_local_reads(filter.as_ref(), reads);
                    }
                }
                for child in StructuredBlocks::children(statement) {
                    Self::collect_reads(&child, reads, exception);
                }
            }
            _ => {}
        }
    }

    fn add_local_reads(expression: &SemanticExpression, reads: &mut HashSet<i32>) {
        for node in expr_all(expression) {
            if let Some(id) = local_id(node.as_ref()) {
                reads.insert(id);
            }
        }
    }

    fn strip_bindings(
        block: &StructuredStatement,
        reads: &HashSet<i32>,
        exception: Option<&SemanticExpression>,
    ) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> = Vec::new();
        for statement in block_statements(block) {
            match &statement {
                StructuredStatement::Semantic {
                    statement:
                        semantic @ SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, .. },
                            ..
                        },
                    ..
                } if Self::is_catch_binding(semantic, exception)
                    && local_id(target.as_ref()).is_some_and(|target_id| {
                        (exception.is_some_and(|caught| local_id(caught) == Some(target_id)))
                            || !reads.contains(&target_id)
                    }) =>
                {
                    continue;
                }
                StructuredStatement::Block { .. } => {
                    let stripped = Self::strip_bindings(&statement, reads, exception);
                    output.extend(block_statements(&stripped));
                }
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } => {
                    output.push(StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(Self::strip_bindings(then.as_ref(), reads, exception)),
                        otherwise: otherwise.as_ref().map(|otherwise| {
                            Box::new(Self::strip_bindings(otherwise.as_ref(), reads, exception))
                        }),
                        evidence: evidence.clone(),
                    });
                }
                _ => output.push(statement),
            }
        }

        StructuredStatementFactory::block(output)
    }

    fn is_catch_binding(
        statement: &SemanticStatement,
        exception: Option<&SemanticExpression>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        StructuredCxxPersonality::is_caught_exception(value.as_ref())
            || StructuredCxxPersonality::is_caught_wrapper(value.as_ref())
            || (exception.is_some_and(|caught| local_id_of(target.as_ref()) == local_id(caught))
                && StructuredCxxPersonality::is_caught_exception(value.as_ref()))
    }

    fn rewrite_handler_block<F>(block: &StructuredStatement, rewrite: &F) -> StructuredStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        StructuredExpressionMap::map_block(
            block,
            rewrite,
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        )
    }

    #[allow(dead_code)]
    fn rewrite_handler_stmt<F>(statement: &StructuredStatement, rewrite: &F) -> StructuredStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::rewrite_handler_semantic(semantic, rewrite),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::rewrite_handler_block(statement, rewrite),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: rewrite(condition.clone()),
                then: Box::new(Self::rewrite_handler_block(then.as_ref(), rewrite)),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(Self::rewrite_handler_block(otherwise.as_ref(), rewrite))
                }),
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
                body: Box::new(Self::rewrite_handler_block(body.as_ref(), rewrite)),
                handler: Box::new(Self::rewrite_handler_block(handler.as_ref(), rewrite)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_handler_semantic<F>(statement: &SemanticStatement, rewrite: &F) -> SemanticStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: rewrite(target.clone()),
                    value: rewrite(value.clone()),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: rewrite(value.clone()),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value.as_ref().map(|value| rewrite(value.clone())),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: rewrite(value.clone()),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }
}

/// C# `CatchDispatchStep` 记录。
struct CatchDispatchStep {
    catch_type: TypeConstraint,
    bound_local: Option<SemanticExpression>,
    filter: Option<Arc<SemanticExpression>>,
    matched_body: StructuredStatement,
    else_tail: Option<Box<StructuredStatement>>,
    evidence: EvidenceSet,
}

/// 一个 Block 的语句表（克隆）；非 Block 时按单句处理
/// （Rust 侧 Try 的 Body/Handler、If 的两臂恒为 Block 变体，此兜底不改变语义）。
fn block_statements(block: &StructuredStatement) -> Vec<StructuredStatement> {
    match block {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![block.clone()],
    }
}

/// `StructuredBlocks.Flatten(block).Statements`。
fn flatten_statements(block: &StructuredStatement) -> Vec<StructuredStatement> {
    block_statements(&StructuredBlocks::flatten(block))
}

/// C# `SemanticExpression.Local.Id`（非 Local 时 `None`）。
fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// `local_id` 的同名别面（调用点写法对齐 C# 的 `local.Id` 解构）。
fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    local_id(expression)
}

/// `SemanticExpressionWalk.All(expression)`（core 走全部表达式，含 lambda 体）。
fn expr_all(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
}

fn uses_local_stmt(statement: &SemanticStatement, local_id: i32) -> bool {
    SemanticExpressionWalk::all_statement(statement)
        .iter()
        .any(|node| local_id_of(node.as_ref()) == Some(local_id))
}

fn uses_local_expr(expression: &SemanticExpression, local_id: i32) -> bool {
    expr_all(expression)
        .iter()
        .any(|node| local_id_of(node.as_ref()) == Some(local_id))
}

/// C# `TypeConstraint.ManagedReference { Type.Name.Length: > 0 }`：给出 TypeKey。
fn managed_reference_key(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } if !key.name.is_empty() => {
            Some(key.clone())
        }
        _ => None,
    }
}

/// C# `local with { Type = ty }`。
fn with_local_type(local: &SemanticExpression, ty: TypeConstraint) -> SemanticExpression {
    let mut rewritten = local.clone();
    rewritten.ty = ty;
    rewritten
}

/// C# `new StructuredStatement.Try(body, handler, evidence, exception, catchType)`。
fn make_try(
    body: StructuredStatement,
    handler: StructuredStatement,
    evidence: EvidenceSet,
    exception: Option<Arc<SemanticExpression>>,
    catch_type: Option<TypeConstraint>,
) -> StructuredStatement {
    StructuredStatement::Try {
        body: Box::new(body),
        handler: Box::new(handler),
        evidence,
        exception,
        catch_type,
        is_finally: false,
        catches: Arc::from(Vec::<CatchClause>::new()),
        finally: None,
        is_fault: false,
    }
}

/// C# `FoldWrapperSemantic(x) as SemanticStatement.Assign ?? x`。
fn fold_assign_or(folded: SemanticStatement, original: SemanticStatement) -> SemanticStatement {
    if matches!(folded.kind, SemanticStatementKind::Assign { .. }) {
        folded
    } else {
        original
    }
}

/// C# `FoldWrapperExpr` / `RetypeCaughtLocal` 共用的子表达式重建：
/// 只下钻 RuntimeIntrinsic / Call / Unary / Binary / Field / NewObject 的实参，
/// 其余形状原样克隆。
fn rebuild_selected_children<F>(
    expression: &SemanticExpression,
    map_child: &F,
) -> SemanticExpression
where
    F: Fn(&SemanticExpression) -> SemanticExpression,
{
    let mut rebuilt = expression.clone();
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            let mapped: Vec<SemanticExpression> =
                arguments.iter().map(|item| map_child(item)).collect();
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: slot, ..
            } = &mut rebuilt.kind
            {
                *slot = Arc::from(mapped);
            }
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            let mapped_receiver = receiver
                .as_ref()
                .map(|receiver| Arc::new(map_child(receiver.as_ref())));
            let mapped_arguments: Vec<SemanticExpression> =
                arguments.iter().map(|item| map_child(item)).collect();
            if let SemanticExpressionKind::Call {
                receiver: receiver_slot,
                arguments: arguments_slot,
                ..
            } = &mut rebuilt.kind
            {
                *receiver_slot = mapped_receiver;
                *arguments_slot = Arc::from(mapped_arguments);
            }
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            let mapped = Arc::new(map_child(operand.as_ref()));
            if let SemanticExpressionKind::Unary { operand: slot, .. } = &mut rebuilt.kind {
                *slot = mapped;
            }
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            let mapped_left = Arc::new(map_child(left.as_ref()));
            let mapped_right = Arc::new(map_child(right.as_ref()));
            if let SemanticExpressionKind::Binary {
                left: left_slot,
                right: right_slot,
                ..
            } = &mut rebuilt.kind
            {
                *left_slot = mapped_left;
                *right_slot = mapped_right;
            }
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            let mapped = receiver
                .as_ref()
                .map(|receiver| Arc::new(map_child(receiver.as_ref())));
            if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut rebuilt.kind {
                *slot = mapped;
            }
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            let mapped: Vec<SemanticExpression> =
                arguments.iter().map(|item| map_child(item)).collect();
            if let SemanticExpressionKind::NewObject {
                arguments: slot, ..
            } = &mut rebuilt.kind
            {
                *slot = Arc::from(mapped);
            }
        }
        _ => {}
    }
    rebuilt
}
