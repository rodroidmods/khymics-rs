//! Port of `Khymics.Decompiler/Structuring/StructuredReduceNestingPass.cs`
//! (413 lines): 减少嵌套：一条臂走完就离开（return / throw / break / continue / goto）的 if，
//! 另一条臂接在 if 后面写，不再包在 else 或 if 里——源码的守卫子句
//! （`if (x == null) { Log(); return false; } 主体…`）。
//!
//! 块图只给出两条路，哪条写成 then 取决于 clang 的分支极性和布局；归约器照 CFG 摆出来，
//! 常把主体包进 `if (c) { 主体 } else { Log(); }`、把方法 / 循环剩下的整段包进最后一个 if。
//! void 方法 / 循环体末尾两种写法按主体语句数分得很清楚，于是主体 ≥ `HeavyWeight` 句写
//! `if (!c) return;` / `if (!c) continue;` 守卫，只剩 1 句写包体，2 句照 CFG 不动。
//! 按 C# 的可达性重排，不改语义。
//!
//! NOTE(port): C# 以引用身份（`ReferenceEquals`）判「没改过」决定是否复用原节点；
//! Rust 值语义下以结构相等表达（与 `structured_entry_tested_do_while_pass` 等已 port
//! 趟同口径），生成的树结构相同。

use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
};

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_labels::StructuredLabels;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// 值得为它多写一份出口、让它少缩进一层的臂：递归语句数至少这么多。
const HEAVY_WEIGHT: i32 = 3;
/// 挪进守卫的那一段最多这么多句（不算补上的出口）。
const LIGHT_WEIGHT: i32 = 2;
/// then 臂的语句数至少是后面那段的这么多倍时，后面那段不必是「一小段」也做守卫。
const OVERWHELMING_RATIO: i32 = 3;
/// 同一位置连续改写的上限（else 外提之后还可能对调一次）。
const MAXIMUM_ROUNDS_PER_STATEMENT: i32 = 4;

/// 块正常落出之后执行的是什么。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exit {
    /// 块后面还有别的代码，或者不能在这里写跳转（finally、switch 分支）。
    None,
    /// void 方法体末尾：落出就是 `return;`。
    Return,
    /// 循环体末尾：落出就是下一圈（`continue;`）。
    Continue,
}

/// C# `StructuredReduceNestingPass : IControlFlowRewrite`。
pub struct StructuredReduceNestingPass;

impl Default for StructuredReduceNestingPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredReduceNestingPass {
    pub fn new() -> Self {
        Self
    }

    fn block(block: &StructuredStatement, fallthrough: Exit) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut items: Vec<StructuredStatement> = statements.iter().cloned().collect();
        let mut changed = false;
        let mut index = 0usize;
        while index < items.len() {
            for _round in 0..MAXIMUM_ROUNDS_PER_STATEMENT {
                if !matches!(items[index], StructuredStatement::If { .. }) {
                    break;
                }
                let StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } = &items[index]
                else {
                    break;
                };
                let conditional = StructuredStatement::If {
                    condition: condition.clone(),
                    then: then.clone(),
                    otherwise: otherwise.clone(),
                    evidence: evidence.clone(),
                };
                let Some((reduced, consumed)) =
                    Self::reduce_at(&conditional, &items, index, fallthrough)
                else {
                    break;
                };
                items.splice(index..index + consumed, reduced);
                changed = true;
            }

            if index >= items.len() {
                break;
            }
            let last = StructuredContinuation::previous_visible(&items, items.len() as i32);
            let rewritten = Self::statement(
                &items[index],
                if last >= 0 && index == last as usize {
                    fallthrough
                } else {
                    Exit::None
                },
            );
            if rewritten != items[index] {
                items[index] = rewritten;
                changed = true;
            }
            index += 1;
        }

        if changed {
            StructuredStatementFactory::block(items)
        } else {
            block.clone()
        }
    }

    fn statement(statement: &StructuredStatement, fallthrough: Exit) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement, fallthrough),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let rewritten_then = Self::block(then, fallthrough);
                let rewritten_otherwise = otherwise
                    .as_ref()
                    .map(|else_block| Self::block(else_block, fallthrough));
                if rewritten_then == **then && rewritten_otherwise.as_ref() == otherwise.as_deref()
                {
                    statement.clone()
                } else {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(rewritten_then),
                        otherwise: rewritten_otherwise.map(Box::new),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let while_body = Self::block(body, Exit::Continue);
                if while_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(while_body),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let do_body = Self::block(body, Exit::Continue);
                if do_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::DoWhile {
                        body: Box::new(do_body),
                        condition: condition.clone(),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => {
                let for_body = Self::block(body, Exit::Continue);
                if for_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::For {
                        initializer: initializer.clone(),
                        condition: condition.clone(),
                        iterator: iterator.clone(),
                        body: Box::new(for_body),
                        evidence: evidence.clone(),
                        extra_initializers: extra_initializers.clone(),
                        extra_iterators: extra_iterators.clone(),
                    }
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let each_body = Self::block(body, Exit::Continue);
                if each_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::ForEach {
                        item: item.clone(),
                        collection: collection.clone(),
                        body: Box::new(each_body),
                        evidence: evidence.clone(),
                        typed_item: *typed_item,
                    }
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                // using 体里 return / continue 先 Dispose 再走，和落出 using 之后再走是同一回事。
                let using_body = Self::block(body, fallthrough);
                if using_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::Using {
                        resource: resource.clone(),
                        initializer: initializer.clone(),
                        body: Box::new(using_body),
                        evidence: evidence.clone(),
                        is_lock: *is_lock,
                    }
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
                // try 体与 catch 体里的 return / continue 与落出 try 之后再走相同（finally 照样先跑）；finally 体里不许跳出。
                let rewritten_body = Self::block(body, fallthrough);
                let rewritten_handler =
                    Self::block(handler, if *is_finally { Exit::None } else { fallthrough });
                if rewritten_body == **body && rewritten_handler == **handler {
                    statement.clone()
                } else {
                    StructuredStatement::Try {
                        body: Box::new(rewritten_body),
                        handler: Box::new(rewritten_handler),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    }
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                // 分支落出是离开 switch，不是 return / continue。
                let rewritten_cases: Vec<StructuredStatement> = cases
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
                            body: Box::new(Self::block(body, Exit::None)),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect();
                let rewritten_default = Self::block(default, Exit::None);
                let unchanged = rewritten_default == **default
                    && rewritten_cases
                        .iter()
                        .zip(cases.iter())
                        .all(|(now, before)| {
                            let (
                                StructuredStatement::SwitchCase { body: now_body, .. },
                                StructuredStatement::SwitchCase {
                                    body: before_body, ..
                                },
                            ) = (now, before)
                            else {
                                return now == before;
                            };
                            now_body == before_body
                        });
                if unchanged {
                    statement.clone()
                } else {
                    StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: Arc::from(rewritten_cases),
                        default: Box::new(rewritten_default),
                        evidence: evidence.clone(),
                    }
                }
            }
            _ => statement.clone(),
        }
    }

    /// `items[index]` 这个 if 的一次改写：返回替换 if（连同吃掉的后续语句，共
    /// `Consumed` 句）的语句表，不改时为空。
    fn reduce_at(
        conditional: &StructuredStatement,
        items: &[StructuredStatement],
        index: usize,
        fallthrough: Exit,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let rest: Vec<StructuredStatement> = items[index + 1..].to_vec();
        // if 是块里最后一句、块落出就是 return / continue：臂末尾那句同样的出口只是把落出写了出来，先去掉再看形状；
        // 去掉之后没有可做的改写，再按原样看一次（离开的臂照样能让 else 外提）。
        if rest.iter().all(StructuredContinuation::is_invisible)
            && let Some(trimmed) = Self::without_implicit_exit(conditional, fallthrough)
            && let Some(reduced) = Self::reduce(&trimmed, &rest, fallthrough)
        {
            return Some(reduced);
        }

        Self::reduce(conditional, &rest, fallthrough)
    }

    fn reduce(
        conditional: &StructuredStatement,
        rest: &[StructuredStatement],
        fallthrough: Exit,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = conditional
        else {
            return None;
        };
        let then_leaves = StructuredContinuation::ends_with_transfer(then);
        if let Some(otherwise) = otherwise {
            let else_leaves = StructuredContinuation::ends_with_transfer(otherwise);
            if then_leaves || else_leaves {
                // 至少一臂离开：离开的那臂做守卫（都离开时取轻的，一样重保留原极性），另一臂接到 if 后面。
                if !then_leaves || (else_leaves && Self::weight(otherwise) < Self::weight(then)) {
                    let mut statements = vec![Self::guard(
                        StructuredStatementFactory::negate(condition),
                        Self::statements_of(otherwise).into_iter(),
                        conditional,
                    )];
                    statements.extend(Self::statements_of(then));
                    return Some((statements, 1));
                }
                let mut statements = vec![StructuredStatement::If {
                    condition: condition.clone(),
                    then: then.clone(),
                    otherwise: None,
                    evidence: conditional.evidence().clone(),
                }];
                statements.extend(Self::statements_of(otherwise));
                return Some((statements, 1));
            }

            // 两臂都落出、后面是一句出口：重臂接到后面，轻臂带一份出口做守卫。
            let (exit_statement, exit_explicit) =
                Self::keyword_exit(rest, fallthrough, conditional)?;
            let then_weight = Self::weight(then);
            let else_weight = Self::weight(otherwise);
            let heavy_then = then_weight >= HEAVY_WEIGHT && else_weight <= LIGHT_WEIGHT;
            if !heavy_then && !(else_weight >= HEAVY_WEIGHT && then_weight <= LIGHT_WEIGHT) {
                return None;
            }

            let (exit_condition, light, heavy) = if heavy_then {
                (
                    StructuredStatementFactory::negate(condition),
                    otherwise.as_ref(),
                    then.as_ref(),
                )
            } else {
                (condition.clone(), then.as_ref(), otherwise.as_ref())
            };
            let mut guard_statements = Self::statements_of(light);
            guard_statements.push(Self::copy(&exit_statement));
            let mut statements = vec![Self::guard(
                exit_condition,
                guard_statements.into_iter(),
                conditional,
            )];
            statements.extend(Self::statements_of(heavy));
            if exit_explicit {
                statements.extend(rest.iter().cloned());
            }
            return Some((statements, if exit_explicit { 1 + rest.len() } else { 1 }));
        }

        if then_leaves
            && let Some(wrapped) = Self::wraps_the_last_statement(conditional, rest, fallthrough)
        {
            return Some(wrapped);
        }

        if then_leaves {
            // 重的 then 臂离开，后面只剩一小段也离开（或落出就是 return / continue）：小段做守卫，then 臂接到后面。
            // 后面那段不算小、但 then 臂比它重得多时也一样（`if (s != "a") { 其余所有分支…; return; } a 的处理; return;` 一层套一层）。
            let then_weight = Self::weight(then);
            let rest_weight: i32 = rest.iter().map(Self::weight).sum();
            if then_weight < HEAVY_WEIGHT
                || rest.iter().all(StructuredContinuation::is_invisible)
                || (rest_weight > LIGHT_WEIGHT && then_weight < OVERWHELMING_RATIO * rest_weight)
                || rest.iter().any(StructuredLabels::contains_label)
            {
                return None;
            }

            let moved: Vec<StructuredStatement> = if StructuredContinuation::ends_with_transfer(
                &StructuredStatementFactory::block(rest.iter().cloned()),
            ) {
                rest.to_vec()
            } else if let Some(implied) = Self::implicit(fallthrough, conditional) {
                let mut moved = rest.to_vec();
                moved.push(implied);
                moved
            } else {
                return None;
            };

            let mut statements = vec![Self::guard(
                StructuredStatementFactory::negate(condition),
                moved.into_iter(),
                conditional,
            )];
            statements.extend(Self::statements_of(then));
            return Some((statements, 1 + rest.len()));
        }

        // 重的 then 臂落出、后面是一句出口：取反做守卫，then 臂接到后面。
        if Self::weight(then) < HEAVY_WEIGHT {
            return None;
        }
        let (after_statement, after_explicit) = Self::keyword_exit(rest, fallthrough, conditional)?;
        let mut statements = vec![Self::guard(
            StructuredStatementFactory::negate(condition),
            [Self::copy(&after_statement)].into_iter(),
            conditional,
        )];
        statements.extend(Self::statements_of(then));
        if after_explicit {
            statements.extend(rest.iter().cloned());
        }
        Some((statements, if after_explicit { 1 + rest.len() } else { 1 }))
    }

    /// 两臂末尾与块的隐含出口相同的那句（void 方法末尾的 `return;`、循环体末尾的 `continue;`）去掉；都没有时为空。
    fn without_implicit_exit(
        conditional: &StructuredStatement,
        fallthrough: Exit,
    ) -> Option<StructuredStatement> {
        if fallthrough == Exit::None {
            return None;
        }
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = conditional
        else {
            return None;
        };
        let trimmed_then = Self::trim(then, fallthrough);
        let trimmed_otherwise = otherwise
            .as_ref()
            .map(|else_block| Self::trim(else_block, fallthrough));
        if trimmed_then == **then && trimmed_otherwise.as_ref() == otherwise.as_deref() {
            None
        } else {
            Some(StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(trimmed_then),
                otherwise: trimmed_otherwise.map(Box::new),
                evidence: evidence.clone(),
            })
        }
    }

    fn trim(block: &StructuredStatement, fallthrough: Exit) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let last = StructuredContinuation::previous_visible(statements, statements.len() as i32);
        let implicit_exit = last >= 0 && Self::is_implicit(&statements[last as usize], fallthrough);
        if implicit_exit {
            let mut kept: Vec<StructuredStatement> = statements.iter().cloned().collect();
            kept.remove(last as usize);
            StructuredStatementFactory::block(kept)
        } else {
            block.clone()
        }
    }

    /// 块末 `if (c) return; X;`（守卫的 then 只有块的隐含出口那一句，后面只剩一句不离开的 X，可再跟一句同样的隐含出口）：
    /// 写成 `if (!c) { X; }`。
    fn wraps_the_last_statement(
        conditional: &StructuredStatement,
        rest: &[StructuredStatement],
        fallthrough: Exit,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        if fallthrough == Exit::None {
            return None;
        }
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = conditional
        else {
            return None;
        };
        if otherwise.is_some() {
            return None;
        }
        let visible_then: Vec<StructuredStatement> = Self::statements_of(then)
            .into_iter()
            .filter(|item| !StructuredContinuation::is_invisible(item))
            .collect();
        if visible_then.len() != 1 {
            return None;
        }
        let exit = &visible_then[0];
        if !Self::is_implicit(exit, fallthrough) {
            return None;
        }

        let visible: Vec<StructuredStatement> = rest
            .iter()
            .filter(|item| !StructuredContinuation::is_invisible(item))
            .cloned()
            .collect();
        let trailing =
            if !visible.is_empty() && Self::is_implicit(visible.last().unwrap(), fallthrough) {
                Some(visible.last().unwrap().clone())
            } else {
                None
            };
        let work: Vec<StructuredStatement> = match &trailing {
            None => visible.clone(),
            Some(_) => visible[..visible.len() - 1].to_vec(),
        };
        if work.len() != 1 {
            return None;
        }
        let only = &work[0];
        if Self::weight(only) != 1
            || StructuredContinuation::always_transfers(only)
            || StructuredLabels::contains_label(only)
        {
            return None;
        }

        // 发射时不写出来的语句（合成的 noreturn 终结符、占位）留在原处之后。
        let wrap = Self::guard(
            StructuredStatementFactory::negate(condition),
            [only.clone()].into_iter(),
            conditional,
        );
        let mut statements = vec![wrap];
        for item in rest {
            if StructuredContinuation::is_invisible(item)
                || trailing.as_ref().is_some_and(|t| t == item)
            {
                statements.push(item.clone());
            }
        }
        Some((statements, 1 + rest.len()))
    }

    fn is_implicit(statement: &StructuredStatement, kind: Exit) -> bool {
        match (kind, statement) {
            (
                Exit::Return,
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Return { value: None },
                            ..
                        },
                    ..
                },
            ) => true,
            (Exit::Continue, StructuredStatement::Continue { .. }) => true,
            _ => false,
        }
    }

    fn guard(
        condition: Arc<SemanticExpression>,
        statements: impl IntoIterator<Item = StructuredStatement>,
        original: &StructuredStatement,
    ) -> StructuredStatement {
        StructuredStatement::If {
            condition,
            then: Box::new(StructuredStatementFactory::block(statements)),
            otherwise: None,
            evidence: original.evidence().clone(),
        }
    }

    /// if 落出之后执行的那一句出口：后面只剩一句（不算看不见的）`return` 简单值 / `continue`，
    /// 或者后面没有了而块落出就是 return / continue。返回 `(statement, explicit)`；
    /// `explicit` 为真时那句出口在 `rest` 里。
    fn keyword_exit(
        rest: &[StructuredStatement],
        fallthrough: Exit,
        origin: &StructuredStatement,
    ) -> Option<(StructuredStatement, bool)> {
        let visible: Vec<StructuredStatement> = rest
            .iter()
            .filter(|item| !StructuredContinuation::is_invisible(item))
            .cloned()
            .collect();
        if visible.len() == 1 && Self::is_keyword_exit(&visible[0]) {
            return Some((visible[0].clone(), true));
        }
        if visible.is_empty() {
            if let Some(implied) = Self::implicit(fallthrough, origin) {
                return Some((implied, false));
            }
        }
        None
    }

    fn implicit(fallthrough: Exit, origin: &StructuredStatement) -> Option<StructuredStatement> {
        let evidence = origin.evidence().clone();
        match fallthrough {
            Exit::Return => Some(StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Return { value: None },
                    evidence: evidence.clone(),
                },
                evidence,
            }),
            Exit::Continue => Some(StructuredStatement::Continue { evidence }),
            Exit::None => None,
        }
    }

    /// 可以照抄进守卫的出口：`continue`、`return` / `yield break`、返回一个简单值。
    fn is_keyword_exit(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Continue { .. } => true,
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Return { value },
                        ..
                    },
                ..
            } => value.as_ref().is_none_or(|value| Self::is_simple(value)),
            _ => false,
        }
    }

    /// 常量、局部、形参，以及只包着它们的返回值转换（`abi.return_cast(0)` 即 `false`）/ `default` / `yield break`。
    fn is_simple(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "abi.return_cast" | "yield.break" | "Default") => {
                arguments.iter().all(Self::is_simple)
            }
            _ => false,
        }
    }

    /// 抄一份出口：同一个语句对象不出现在树的两处（有的趟按引用认语句）。
    fn copy(exit: &StructuredStatement) -> StructuredStatement {
        exit.clone()
    }

    /// 递归语句数：叶子语句一句，复合语句一句加它的内容；标签与发射时不写出来的语句不算。
    fn weight(statement: &StructuredStatement) -> i32 {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().map(Self::weight).sum()
            }
            StructuredStatement::Label { .. } => 0,
            _ if StructuredContinuation::is_invisible(statement) => 0,
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                1 + Self::weight(then)
                    + otherwise
                        .as_ref()
                        .map_or(0, |otherwise| Self::weight(otherwise))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => 1 + Self::weight(body),
            StructuredStatement::Try { body, handler, .. } => {
                1 + Self::weight(body) + Self::weight(handler)
            }
            StructuredStatement::Switch { cases, default, .. } => {
                1 + cases
                    .iter()
                    .map(|item| {
                        if let StructuredStatement::SwitchCase { body, .. } = item {
                            Self::weight(body)
                        } else {
                            0
                        }
                    })
                    .sum::<i32>()
                    + Self::weight(default)
            }
            _ => 1,
        }
    }

    fn statements_of(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        match statement {
            StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
            other => vec![other.clone()],
        }
    }
}

impl IStructuredResugaringPass for StructuredReduceNestingPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::block(
            &body,
            if StructuredStatementFactory::is_void(&context.semantic.return_type) {
                Exit::Return
            } else {
                Exit::None
            },
        ))
    }
}

impl IControlFlowRewrite for StructuredReduceNestingPass {}
