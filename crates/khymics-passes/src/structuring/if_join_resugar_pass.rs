//! Port of `Khymics.Decompiler/Structuring/IfJoinResugarPass.cs` (1390 lines):
//! 把 if/else 两侧相同的尾巴和开头提出来，并把钻石形收成 `||`。
//!
//! il2cpp 常把 `if (a || !b) x; y;` 编成「两条臂各自做完 x 再跳到 y」。
//! 结构化之后是三层嵌套、每臂一份 `y`。尾巴是同一组赋值时提出来不改求值次数；
//! 剩下 `if (a) { if (b) x; } else x;` 就是源码里的 `if (!a || b) x;`。
//! 内层带 else 时同样：`if (a) x; else { if (b) y; else x; }` 是
//! `if (a || !b) x; else y`。
//!
//! 比较之后两臂又常各抄一份相同的字段/局部：`handle = this.handle; delta = …`。
//! 条件无副作用、开头赋值也不读条件写过的位置时，提到 if 前面仍是算一次。
//!
//! 两侧整段相同且条件无副作用时，整个 if 删掉，只留那一段——
//! `if (p != null) get; else get;` 就是源码里的一句 `get;`。
//!
//! 比臂时跳过发射层本来就不写的 ABI leftover（未绑定 live-in / caller-saved）。
//! il2cpp 常在两臂各留一份不同 SSA 编号的隐藏 MethodInfo*，不跳过就合不上钻石。
//!
//! NOTE(port): 本文件是 C# `partial` 的主半；洞合并与尾巴合并（`Census`、
//! `TryHoleSuffix`、`MergeTails`、`MergeWorkTails`）在兄弟文件
//! `if_join_resugar_pass_holes.rs` 的追加 `impl IfJoinResugarPass` 块里。
//! NOTE(port): C# `ConditionMergePass.IsBooleanValued`（外部文件，未在本次
//! 端口范围内）尚未落地为 Rust 类型——其判定逐字内联在 `is_boolean_pair`，
//! 待 `ConditionMergePass` 落地后改走该类型。
//! NOTE(port): C# 以 `Dictionary<int,int>` 哨兵 `AnyLocal` 的引用身份区分
//! 「只比形状」模式；Rust 以 `SameCtx::Any` 变体等价表达（SameLocal 三态）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use crate::semantics::access_path_facts::AccessPathFacts;
use crate::semantics::known_pure_calls::KnownPureCalls;

use super::condition_merge_pass::ConditionMergePass;
use super::if_join_resugar_pass_holes::Census;
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk as StructuredTreeWalk;
use super::structured_labels::StructuredLabels;
use super::structured_liveness::StructuredLiveness;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `IfJoinResugarPass`（`IControlFlowRewrite`，`partial`）。
pub struct IfJoinResugarPass;

impl IStructuredResugaringPass for IfJoinResugarPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let census = Census::new(
            StructuredTreeWalk::count_locals(&body),
            Some(StructuredLiveness::collect_captured(&body)),
        );
        Box::new(Self::rewrite_block(&body, &census))
    }
}

impl IControlFlowRewrite for IfJoinResugarPass {}

/// C# `SameStatement/SameExpression` 的三参上下文（locals / frozenLeft / frozenRight 全 null、
/// `AnyLocal` 哨兵、映射表三件套）的等价面。
pub(crate) enum SameCtx<'a> {
    /// 只比形状：任何两颗局部都算对得上（不记、不查映射）。C# `AnyLocal`。
    Any,
    /// 三参皆 null：局部只认原编号。
    Identity,
    /// 映射模式：`locals`（左 → 右）连同左右冻结集。
    Mapping(
        &'a mut HashMap<i32, i32>,
        &'a HashSet<i32>,
        &'a HashSet<i32>,
    ),
}

impl IfJoinResugarPass {
    fn rewrite_block(block: &StructuredStatement, census: &Census) -> StructuredStatement {
        if !matches!(block, StructuredStatement::Block { .. }) {
            return Self::rewrite_statement(block, census);
        }
        let mut output: Vec<StructuredStatement> =
            Vec::with_capacity(block_statements(block).len());
        for statement in block_statements(block) {
            let rewritten = Self::rewrite_statement(statement, census);
            if let StructuredStatement::Block { statements, .. } = &rewritten {
                output.extend(statements.iter().cloned());
                continue;
            }

            output.push(rewritten);
        }

        StructuredStatementFactory::block(Self::lift_fallthrough_suffixes(output, census))
    }

    /// 无 else 的 if 后面常跟着假支那一段：`if (c) { unique; TAIL } unique'; TAIL`。
    /// il2cpp 把汇合抄进真支之后就是这个形状。从右往左抽，后面的 if 先丢掉自己的
    /// 尾巴，左边的 if 才能把「中间那段独有语句」收成 else。
    ///
    /// NOTE(port): C# 在 `LiftFallthroughSuffixes` 里就地 `RemoveRange/InsertRange`；
    /// Rust 以等价的 `splice` 落地，循环下标逻辑（`work.Count` 每轮重读）照抄。
    pub(crate) fn lift_fallthrough_suffixes(
        statements: Vec<StructuredStatement>,
        census: &Census,
    ) -> Vec<StructuredStatement> {
        let mut work = statements;
        let mut index = work.len() as i32 - 1;
        while index >= 0 {
            let index_usize = index as usize;
            let is_no_else_if = matches!(
                &work[index_usize],
                StructuredStatement::If {
                    otherwise: None,
                    ..
                }
            );
            if !is_no_else_if {
                index -= 1;
                continue;
            }

            let conditional = work[index_usize].clone();
            match Self::try_lift_fallthrough(&conditional, &work, index_usize + 1, census) {
                Some((lifted, consumed)) => {
                    let _removed: Vec<StructuredStatement> = work
                        .splice(index_usize..index_usize + 1 + consumed, lifted)
                        .collect();
                }
                None => {}
            }
            index -= 1;
        }

        work
    }

    fn try_lift_fallthrough(
        conditional: &StructuredStatement,
        statements: &[StructuredStatement],
        follow_start: usize,
        census: &Census,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise: None,
            evidence,
        } = conditional
        else {
            return None;
        };
        if follow_start >= statements.len() {
            return None;
        }

        let then_items = Self::unwrap_statements(block_statements(then));
        let follow_items: Vec<StructuredStatement> = statements[follow_start..].to_vec();
        let (suffix, follow_unique_length, renames) =
            Self::try_find_fallthrough_suffix(&then_items, &follow_items, census)?;

        let then_unique = &then_items[..then_items.len() - suffix];
        let follow_prefix = &follow_items[..follow_unique_length];
        // 不得把含标签的语句搬进 else 块内部，否则外层指向该标签的 goto 会越域或悬空。
        if follow_prefix.iter().any(StructuredLabels::contains_label) {
            return None;
        }

        let follow_unique_block = Self::rename(
            &StructuredStatementFactory::block(follow_prefix.iter().cloned()),
            &renames,
        );
        let follow_unique: Vec<StructuredStatement> =
            block_statements(&follow_unique_block).to_vec();
        let tail: Vec<StructuredStatement> = then_items[then_items.len() - suffix..].to_vec();
        let remaining = Self::continue_(
            census,
            Self::normalize(&make_if(
                condition.clone(),
                StructuredStatementFactory::block(then_unique.iter().cloned()),
                if follow_unique.is_empty() {
                    None
                } else {
                    Some(StructuredStatementFactory::block(
                        follow_unique.iter().cloned(),
                    ))
                },
                evidence.clone(),
            )),
        );
        let lifted: Vec<StructuredStatement> = if let StructuredStatement::If {
            condition: remaining_condition,
            then: remaining_then,
            otherwise: None,
            ..
        } = &remaining
            && block_statements(remaining_then).is_empty()
            && Self::is_pure(remaining_condition)
        {
            tail
        } else {
            let mut flattened = Self::flatten_one(&remaining);
            flattened.extend(tail);
            flattened
        };
        let consumed_following = follow_unique_length + suffix;
        Some((lifted, consumed_following))
    }

    fn try_find_fallthrough_suffix(
        then_items: &[StructuredStatement],
        follow_items: &[StructuredStatement],
        census: &Census,
    ) -> Option<(usize, usize, HashMap<i32, i32>)> {
        // 真支不终结时会接着往下走、把后面那份尾巴再执行一遍，哪个候选都不收：先判，省掉下面整个 长度 × 起点 的匹配。
        if then_items.is_empty() || !Self::terminates(then_items.last().expect("checked above")) {
            return None;
        }

        let max = then_items.len().min(follow_items.len());
        for length in (1..=max).rev() {
            let then_start = then_items.len() - length;
            for start in 0..=(follow_items.len() - length) {
                let Some(matched) = Self::suffix_matches(
                    then_items,
                    follow_items,
                    then_start,
                    start,
                    length,
                    census,
                ) else {
                    continue;
                };

                let then_unique_length = then_items.len() - length;
                if (then_unique_length == 0 && start > 0 || census.work_tails_only)
                    && Self::is_bare_terminator_suffix(then_items, length)
                {
                    // if (c) return; work; return → 那是提前返回，不是汇合尾巴。
                    continue;
                }

                return Some((length, start, matched));
            }
        }

        None
    }

    fn terminates(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            StructuredStatement::Break { .. } | StructuredStatement::Continue { .. } => true,
            StructuredStatement::Block { statements, .. } => {
                !statements.is_empty() && Self::terminates(statements.last().expect("checked"))
            }
            StructuredStatement::If {
                then,
                otherwise: Some(otherwise),
                ..
            } => {
                let then_statements = block_statements(then);
                let else_statements = block_statements(otherwise);
                !then_statements.is_empty()
                    && !else_statements.is_empty()
                    && Self::terminates(then_statements.last().expect("checked"))
                    && Self::terminates(else_statements.last().expect("checked"))
            }
            _ => false,
        }
    }

    pub(crate) fn is_bare_terminator_suffix(
        then_items: &[StructuredStatement],
        suffix: usize,
    ) -> bool {
        then_items[then_items.len() - suffix..]
            .iter()
            .all(Self::is_bare_terminator)
    }

    fn is_bare_terminator(statement: &StructuredStatement) -> bool {
        matches!(statement, StructuredStatement::Break { .. })
            || matches!(statement, StructuredStatement::Continue { .. })
            || matches!(
                statement,
                StructuredStatement::Semantic { statement, .. }
                    if matches!(
                        statement.kind,
                        SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                    )
            )
    }

    fn rewrite_statement(statement: &StructuredStatement, census: &Census) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, census),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => Self::resugar(
                &make_if(
                    condition.clone(),
                    Self::rewrite_block(then, census),
                    otherwise
                        .as_ref()
                        .map(|otherwise| Self::rewrite_block(otherwise, census)),
                    evidence.clone(),
                ),
                census,
            ),
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body, census)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, census)),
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
                body: Box::new(Self::rewrite_block(body, census)),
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
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(body, census)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default, census)),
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
                collection: collection.clone(),
                body: Box::new(Self::rewrite_block(body, census)),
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
                body: Box::new(Self::rewrite_block(body, census)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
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
                body: Box::new(Self::rewrite_block(body, census)),
                handler: Box::new(Self::rewrite_block(handler, census)),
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
                            .map(|clause| super::structured_ast::CatchClause {
                                body: Box::new(Self::rewrite_block(&clause.body, census)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|finally_block| Box::new(Self::rewrite_block(finally_block, census))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn resugar(conditional: &StructuredStatement, census: &Census) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(otherwise),
            evidence: _,
        } = conditional
        else {
            return conditional.clone();
        };

        if Self::same_statements_plain(block_statements(then), block_statements(otherwise))
            && Self::is_pure(condition)
        {
            return (**then).clone();
        }

        let mut then_items: Vec<StructuredStatement> = block_statements(then).to_vec();
        let mut else_items: Vec<StructuredStatement> = block_statements(otherwise).to_vec();
        let (mut suffix, mut renames) = Self::common_suffix(&then_items, &else_items, census);
        if suffix == 0 && census.renames {
            // 两份尾巴只差一处值（各臂内联进去的结果）：值留在臂里写进新临时量，尾巴只留一份。
            if let Some(holed) = Self::try_hole_suffix(&then_items, &else_items, census) {
                (then_items, else_items, suffix, renames) = holed;
            }
        }

        if suffix > 0 {
            let then_len = then_items.len();
            let else_len = else_items.len();
            let then_prefix =
                StructuredStatementFactory::block(then_items[..then_len - suffix].iter().cloned());
            let else_prefix = Self::rename(
                &StructuredStatementFactory::block(else_items[..else_len - suffix].iter().cloned()),
                &renames,
            );
            let tail: Vec<StructuredStatement> = then_items[then_len - suffix..].to_vec();
            let StructuredStatement::If {
                condition: cond2,
                evidence: ev2,
                ..
            } = conditional
            else {
                unreachable!("matched If above")
            };
            let remaining = Self::continue_(
                census,
                Self::normalize(&make_if(
                    cond2.clone(),
                    then_prefix,
                    if block_statements(&else_prefix).is_empty() {
                        None
                    } else {
                        Some(else_prefix)
                    },
                    ev2.clone(),
                )),
            );
            if let StructuredStatement::If {
                condition: remaining_condition,
                then: remaining_then,
                otherwise: None,
                ..
            } = &remaining
                && block_statements(remaining_then).is_empty()
                && Self::is_pure(remaining_condition)
            {
                return StructuredStatementFactory::block(tail);
            }

            let mut flattened = Self::flatten_one(&remaining);
            flattened.extend(tail);
            return StructuredStatementFactory::block(flattened);
        }

        let prefix = Self::common_prefix(&then_items, &else_items, condition, &census.captured);
        if prefix > 0 {
            let head: Vec<StructuredStatement> = then_items[..prefix].to_vec();
            let StructuredStatement::If {
                condition: cond3,
                evidence: ev3,
                ..
            } = conditional
            else {
                unreachable!("matched If above")
            };
            let remaining = Self::continue_(
                census,
                Self::normalize(&make_if(
                    cond3.clone(),
                    StructuredStatementFactory::block(then_items[prefix..].iter().cloned()),
                    Some(StructuredStatementFactory::block(
                        else_items[prefix..].iter().cloned(),
                    )),
                    ev3.clone(),
                )),
            );
            if let StructuredStatement::If {
                condition: remaining_condition,
                then: remaining_then,
                otherwise: None,
                ..
            } = &remaining
                && block_statements(remaining_then).is_empty()
                && Self::is_pure(remaining_condition)
            {
                return StructuredStatementFactory::block(head);
            }

            let mut joined = head;
            joined.extend(Self::flatten_one(&remaining));
            return StructuredStatementFactory::block(joined);
        }

        Self::finish(conditional)
    }

    fn finish(conditional: &StructuredStatement) -> StructuredStatement {
        let joined = Self::or_pattern(conditional).unwrap_or_else(|| conditional.clone());
        if matches!(joined, StructuredStatement::If { .. }) {
            Self::prefer_positive_condition(&joined)
        } else {
            joined
        }
    }

    /// 两臂都在时，编译器常留下 `if (a || !b) 失败; else 工作`。
    /// 取反后 `!` 更少就换成正条件，短路顺序与原来一致。
    /// 单独的 `!=` / `== null` 不翻——那经常是人手写的早退极性。
    fn prefer_positive_condition(conditional: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = conditional
        else {
            return conditional.clone();
        };
        if otherwise.is_some() && Self::has_unary_not(condition) {
            let inverted = Self::invert_with_de_morgan(condition);
            if Self::negation_weight(&inverted) < Self::negation_weight(condition) {
                let otherwise_block = otherwise.clone().expect("checked above");
                return make_if(
                    inverted,
                    *otherwise_block,
                    Some((**then).clone()),
                    evidence.clone(),
                );
            }
        }

        // 不换极性：合并时整个包了一层 `!` 的那一侧按 De Morgan 摊开（`!` 不增多时）。
        let distributed = StructuredStatementFactory::distribute_negations(condition);
        if Arc::ptr_eq(&distributed, condition) {
            conditional.clone()
        } else {
            make_if(
                distributed,
                (**then).clone(),
                otherwise.as_ref().map(|otherwise| (**otherwise).clone()),
                evidence.clone(),
            )
        }
    }

    /// 无条件按德摩根逐层取反（比较翻运算符、其余交给 `Negate`）。全局 `Negate` 只在 `!` 不增多时才摊开；
    /// 合并处先用不摊开的取反（`distribute: false`），这里才看得出哪一侧是被取反过的。
    fn invert_with_de_morgan(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "||" | "&&")
        {
            let flipped: Arc<str> = Arc::from(if operator.as_ref() == "||" {
                "&&"
            } else {
                "||"
            });
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: flipped,
                    left: Self::invert_with_de_morgan(left),
                    right: Self::invert_with_de_morgan(right),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }
        StructuredStatementFactory::negate(expression)
    }

    fn has_unary_not(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => true,
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::has_unary_not(left) || Self::has_unary_not(right)
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::has_unary_not(operand),
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                receiver
                    .as_ref()
                    .is_some_and(|receiver| Self::has_unary_not(receiver))
                    || arguments.iter().any(Self::has_unary_not)
            }
            _ => false,
        }
    }

    fn negation_weight(expression: &SemanticExpression) -> i32 {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                1 + Self::negation_weight(operand)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::negation_weight(left) + Self::negation_weight(right)
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                receiver
                    .as_ref()
                    .map(|receiver| Self::negation_weight(receiver))
                    .unwrap_or(0)
                    + arguments.iter().map(Self::negation_weight).sum::<i32>()
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::negation_weight(operand),
            _ => 0,
        }
    }

    /// 抽完尾巴或开头之后，剩下的 if 可能还能再收一层（另一头的公共语句、钻石形）。
    fn continue_(census: &Census, remaining: StructuredStatement) -> StructuredStatement {
        // 尾巴合并那一趟只提尾巴，不顺手做 OrPattern / 公共前缀这些受闸门保护的控制流改写。
        if census.renames {
            return remaining;
        }

        let remaining = if matches!(remaining, StructuredStatement::If { .. }) {
            Self::resugar(&remaining, census)
        } else {
            remaining
        };

        if matches!(remaining, StructuredStatement::If { .. }) {
            Self::finish(&remaining)
        } else {
            remaining
        }
    }

    pub(crate) fn flatten_one(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        match statement {
            StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
            _ => vec![statement.clone()],
        }
    }

    /// 钻石形的两极：
    /// `if (a) { if (b) x; } else x;` → `if (!a || b) x;`；
    /// `if (a) x; else { if (b) x; }` → `if (a || b) x;`。
    /// il2cpp 为跳转方向取反之后，结构化出来常是后一种。
    fn or_pattern(statement: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(otherwise),
            ..
        } = statement
        else {
            return None;
        };

        if let Some(nested_then) = Self::sole_if(then)
            && let StructuredStatement::If {
                condition: nested_condition,
                then: nested_then_block,
                otherwise: None,
                ..
            } = &nested_then
            && Self::is_boolean_pair(condition, nested_condition)
            && Self::same_statements_plain(
                block_statements(nested_then_block),
                block_statements(otherwise),
            )
        {
            return Some(Self::or_if(
                StructuredStatementFactory::negate_distribute(condition, false),
                nested_condition.clone(),
                (**nested_then_block).clone(),
                statement,
                &nested_then,
            ));
        }

        if let Some(nested_else) = Self::sole_if(otherwise)
            && let StructuredStatement::If {
                condition: nested_condition,
                then: nested_then_block,
                otherwise: None,
                ..
            } = &nested_else
            && Self::is_boolean_pair(condition, nested_condition)
            && Self::same_statements_plain(
                block_statements(then),
                block_statements(nested_then_block),
            )
        {
            return Some(Self::or_if(
                condition.clone(),
                nested_condition.clone(),
                (**nested_then_block).clone(),
                statement,
                &nested_else,
            ));
        }

        Self::shared_arm_pattern(statement)
    }

    /// 内层带 else 时，两臂仍常共用同一段：clang 为跳转方向拆开
    /// `if (a || !b) x; else y` / `if (a && b) y; else x`。
    /// 短路顺序与原来一致。不绑脚本。
    fn shared_arm_pattern(conditional: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(otherwise),
            ..
        } = conditional
        else {
            return None;
        };

        if let Some(nested_else) = Self::sole_if(otherwise)
            && let StructuredStatement::If {
                condition: nested_condition,
                then: nested_then_block,
                otherwise: Some(nested_miss),
                ..
            } = &nested_else
            && Self::is_boolean_pair(condition, nested_condition)
        {
            // if (a) x; else { if (b) x; else y } → if (a || b) x; else y
            if Self::same_statements_plain(
                block_statements(then),
                block_statements(nested_then_block),
            ) {
                return Some(Self::join_if(
                    "||",
                    condition.clone(),
                    nested_condition.clone(),
                    (**then).clone(),
                    Some((**nested_miss).clone()),
                    conditional,
                    &nested_else,
                ));
            }

            // if (a) x; else { if (b) y; else x } → if (a || !b) x; else y
            if Self::same_statements_plain(block_statements(then), block_statements(nested_miss)) {
                return Some(Self::join_if(
                    "||",
                    condition.clone(),
                    StructuredStatementFactory::negate_distribute(nested_condition, false),
                    (**then).clone(),
                    Some((**nested_then_block).clone()),
                    conditional,
                    &nested_else,
                ));
            }
        }

        if let Some(nested_then) = Self::sole_if(then)
            && let StructuredStatement::If {
                condition: nested_condition,
                then: nested_then_block,
                otherwise: Some(nested_then_miss),
                ..
            } = &nested_then
            && Self::is_boolean_pair(condition, nested_condition)
        {
            // if (a) { if (b) x; else y } else x → if (!a || b) x; else y
            if Self::same_statements_plain(
                block_statements(nested_then_block),
                block_statements(otherwise),
            ) {
                return Some(Self::join_if(
                    "||",
                    StructuredStatementFactory::negate_distribute(condition, false),
                    nested_condition.clone(),
                    (**nested_then_block).clone(),
                    Some((**nested_then_miss).clone()),
                    conditional,
                    &nested_then,
                ));
            }

            // if (a) { if (b) y; else x } else x → if (a && b) y; else x
            if Self::same_statements_plain(
                block_statements(nested_then_miss),
                block_statements(otherwise),
            ) {
                return Some(Self::join_if(
                    "&&",
                    condition.clone(),
                    nested_condition.clone(),
                    (**nested_then_block).clone(),
                    Some((**otherwise).clone()),
                    conditional,
                    &nested_then,
                ));
            }
        }

        None
    }

    fn is_boolean_pair(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        // NOTE(port): `ConditionMergePass.IsBooleanValued` 尚未落地，逐字内联（见文件头 NOTE）。
        Self::is_boolean_valued(left) && Self::is_boolean_valued(right)
    }

    /// NOTE(port): 已回接共享 ConditionMergePass::is_boolean_valued（P3-12）。
    fn is_boolean_valued(condition: &SemanticExpression) -> bool {
        ConditionMergePass::is_boolean_valued(condition)
    }

    fn or_if(
        left: Arc<SemanticExpression>,
        right: Arc<SemanticExpression>,
        body: StructuredStatement,
        first: &StructuredStatement,
        second: &StructuredStatement,
    ) -> StructuredStatement {
        Self::join_if("||", left, right, body, None, first, second)
    }

    fn join_if(
        operator: &str,
        left: Arc<SemanticExpression>,
        right: Arc<SemanticExpression>,
        then: StructuredStatement,
        otherwise: Option<StructuredStatement>,
        first: &StructuredStatement,
        second: &StructuredStatement,
    ) -> StructuredStatement {
        let (first_condition, first_evidence) = if_parts(first);
        let (second_condition, second_evidence) = if_parts(second);
        StructuredStatement::If {
            condition: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(operator),
                    left,
                    right,
                },
                ty: first_condition.ty.clone(),
                evidence: first_condition.evidence.union(&second_condition.evidence),
            }),
            then: Box::new(then),
            otherwise: otherwise.map(Box::new),
            evidence: first_evidence.union(second_evidence),
        }
    }

    pub(crate) fn normalize(conditional: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = conditional
        else {
            return conditional.clone();
        };
        let otherwise_filtered: Option<StructuredStatement> = match otherwise {
            Some(otherwise_block) if !block_statements(otherwise_block).is_empty() => {
                Some((**otherwise_block).clone())
            }
            _ => None,
        };
        if !block_statements(then).is_empty() {
            return make_if(
                condition.clone(),
                (**then).clone(),
                otherwise_filtered,
                evidence.clone(),
            );
        }

        match otherwise_filtered {
            None => make_if(condition.clone(), (**then).clone(), None, evidence.clone()),
            Some(otherwise_block) => make_if(
                StructuredStatementFactory::negate(condition),
                otherwise_block,
                None,
                evidence.clone(),
            ),
        }
    }

    fn sole_if(block: &StructuredStatement) -> Option<StructuredStatement> {
        let visible = Self::visible(block_statements(block));
        if visible.len() != 1 {
            return None;
        }

        match &visible[0] {
            StructuredStatement::Block { .. } => Self::sole_if(&visible[0]),
            StructuredStatement::If { .. } => Some(visible[0].clone()),
            _ => None,
        }
    }

    pub(crate) fn common_suffix(
        left: &[StructuredStatement],
        right: &[StructuredStatement],
        census: &Census,
    ) -> (usize, HashMap<i32, i32>) {
        let limit = left.len().min(right.len());
        for length in (1..=limit).rev() {
            if let Some(renames) = Self::suffix_matches(
                left,
                right,
                left.len() - length,
                right.len() - length,
                length,
                census,
            ) {
                return (length, renames);
            }
        }

        (0, HashMap::new())
    }

    /// 后缀里的局部经常是各臂一份 SSA（尾巴复制之后各份尾巴各自拆了网）。两份只差局部编号时可以换名，但必须是：
    /// - 只活在这段后缀里的临时量：整个体里只在这段后缀出现、而且先写后读；或者
    /// - 臂内局部：整个体里只出现在各自那条臂（前缀 + 后缀）里，彼此不在对方臂出现——右臂前缀里的它整体改成左臂的名字，
    ///   提出去的后缀在两条路上读到的都是本臂写的值。
    ///
    /// 读进来的值（如循环里转手的 `next = cur`）或 if 之后还要读的变量一旦换名，
    /// 提出去之后另一臂就读到旧值、或者漏写了自己那份变量。
    /// 匹配上时返回右侧要改的名字（右 → 左），对不上为空。
    fn suffix_matches(
        left: &[StructuredStatement],
        right: &[StructuredStatement],
        left_start: usize,
        right_start: usize,
        length: usize,
        census: &Census,
    ) -> Option<HashMap<i32, i32>> {
        // 先只比形状（任何局部都算对得上）：形状都对不上就不可能匹配。大块里候选（长度 × 起点）成千上万，
        // 每个都先把整段计数与前缀局部算一遍是三次方（TextCore GenerateTextMesh 在这里卡十几分钟）。
        for offset in 0..length {
            let first = &left[left_start + offset];
            if !Self::is_suffix_hoistable(first)
                || !Self::same_statement(first, &right[right_start + offset], &mut SameCtx::Any)
            {
                return None;
            }
        }

        let left_counts = Self::count_in(left, 0, left.len());
        let right_counts = Self::count_in(right, 0, right.len());
        let mut frozen_left: HashSet<i32> = HashSet::new();
        let mut frozen_right: HashSet<i32> = HashSet::new();
        for index in 0..left_start {
            Self::collect_locals(&left[index], &mut frozen_left);
        }

        for index in 0..right_start {
            Self::collect_locals(&right[index], &mut frozen_right);
        }

        // 臂内局部在前缀里出现也允许换名（整条臂一起改），其余前缀局部仍须原样相同。
        frozen_left.retain(|id| !Self::is_arm_local(*id, &left_counts, &right_counts, census));
        frozen_right.retain(|id| !Self::is_arm_local(*id, &right_counts, &left_counts, census));
        let mut mapping: HashMap<i32, i32> = HashMap::new();
        for offset in 0..length {
            let first = &left[left_start + offset];
            let second = &right[right_start + offset];
            if !Self::is_suffix_hoistable(first)
                || !Self::same_statement(
                    first,
                    second,
                    &mut SameCtx::Mapping(&mut mapping, &frozen_left, &frozen_right),
                )
            {
                return None;
            }
        }

        let mut renames: HashMap<i32, i32> = HashMap::new();
        for (from, to) in mapping.iter() {
            let from = *from;
            let to = *to;
            if from == to {
                continue;
            }

            if !census.renames {
                return None;
            }

            let temporaries = Self::is_suffix_temporary(left, left_start, length, from, census)
                && Self::is_suffix_temporary(right, right_start, length, to, census);
            let arm_locals = census.arm_local_renames
                && Self::is_arm_local(from, &left_counts, &right_counts, census)
                && Self::is_arm_local(to, &right_counts, &left_counts, census);
            if !temporaries && !arm_locals {
                return None;
            }

            renames.insert(to, from);
        }

        Some(renames)
    }

    /// 整个体里只出现在这条臂里（计数全在 `own`），而且对面那条臂完全没有它。
    fn is_arm_local(
        id: i32,
        own: &HashMap<i32, i32>,
        other: &HashMap<i32, i32>,
        census: &Census,
    ) -> bool {
        own.get(&id).copied().unwrap_or(0) > 0
            && census.count(id) == own.get(&id).copied().unwrap_or(0)
            && other.get(&id).copied().unwrap_or(0) == 0
    }

    fn count_in(items: &[StructuredStatement], start: usize, end: usize) -> HashMap<i32, i32> {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        for index in start..end {
            for expression in StructuredTreeWalk::all(&items[index]) {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    *counts.entry(*id).or_insert(0) += 1;
                }
            }
        }

        counts
    }

    /// 把语句里的局部按 `renames` 改名（没有要改的时候原样返回）。
    pub(crate) fn rename(
        block: &StructuredStatement,
        renames: &HashMap<i32, i32>,
    ) -> StructuredStatement {
        if renames.is_empty() {
            return block.clone();
        }
        StructuredExpressionMap::map_block(
            block,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local {
                    id,
                    preferred_name,
                    ssa_identity,
                } = &expression.kind
                    && let Some(to) = renames.get(id)
                {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: *to,
                            preferred_name: preferred_name.clone(),
                            ssa_identity: *ssa_identity,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                } else {
                    expression
                }
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        )
    }

    /// `id` 在整个体里只出现在 `items[start..start+length)` 这段，
    /// 而且这段里第一次出现就是对它的整体赋值（值里不读它自己）。
    fn is_suffix_temporary(
        items: &[StructuredStatement],
        start: usize,
        length: usize,
        id: i32,
        census: &Census,
    ) -> bool {
        let mut seen = 0;
        let mut defined = false;
        for index in start..start + length {
            let mentions = StructuredTreeWalk::all(&items[index])
                .iter()
                .filter(|expression| {
                    matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
                })
                .count() as i32;
            if mentions == 0 {
                continue;
            }

            if !defined {
                let StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } = &items[index]
                else {
                    return false;
                };
                let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                    return false;
                };
                if *target_id != id
                    || SemanticExpressionWalk::all(Some(value))
                        .iter()
                        .any(|expression| {
                            matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
                        })
                {
                    return false;
                }

                defined = true;
            }

            seen += mentions;
        }

        defined && census.count(id) == seen
    }

    pub(crate) fn is_suffix_hoistable(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => Self::is_hoistable(statement),
            StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
            | StructuredStatement::Goto { .. } => true,
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                block_statements(then).iter().all(Self::is_suffix_hoistable)
                    && (match otherwise {
                        None => true,
                        Some(otherwise_block) => block_statements(otherwise_block)
                            .iter()
                            .all(Self::is_suffix_hoistable),
                    })
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().all(Self::is_suffix_hoistable)
            }
            _ => false,
        }
    }

    fn collect_locals(statement: &StructuredStatement, locals: &mut HashSet<i32>) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        locals.insert(*id);
                    }
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                for expression in SemanticExpressionWalk::all(Some(condition)) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        locals.insert(*id);
                    }
                }

                for child in block_statements(then).iter() {
                    Self::collect_locals(child, locals);
                }

                if let Some(otherwise_block) = otherwise {
                    for child in block_statements(otherwise_block).iter() {
                        Self::collect_locals(child, locals);
                    }
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_locals(child, locals);
                }
            }
            _ => {}
        }
    }

    /// 提到 if 前面等于先于条件求值。条件有副作用、或赋值会改条件读的局部/字段时不能动。
    /// 调用也不能提前：条件若抛，源码里这次调用根本不会发生。
    /// 条件只读局部 / 形参 / 字面量、不会抛（`IsQuiet`）时没有这个顾虑：先做这句再算条件，条件的值与原来相同，
    /// 也没有可观察的先后——两臂相同的首句（含调用，ChainOffer 两臂里的 `text2 = textPrice.text;`）只要不写条件读的局部就能提前。
    fn common_prefix(
        left: &[StructuredStatement],
        right: &[StructuredStatement],
        condition: &Arc<SemanticExpression>,
        captured: &HashSet<i32>,
    ) -> usize {
        if !Self::is_pure(condition) {
            return 0;
        }

        let quiet = Self::is_quiet(condition);
        let mut count = 0;
        let limit = left.len().min(right.len());
        while count < limit {
            let (
                StructuredStatement::Semantic {
                    statement: first, ..
                },
                StructuredStatement::Semantic {
                    statement: second, ..
                },
            ) = (&left[count], &right[count])
            else {
                break;
            };
            if !(Self::is_prefix_hoistable(first)
                || quiet && Self::is_quietly_hoistable(first, condition, captured))
                || !Self::same_semantic_plain(first, second)
                || Self::writes_storage_read_by(first, condition)
            {
                break;
            }
            count += 1;
        }

        count
    }

    /// 只读局部 / 形参 / 字面量、不会抛的条件（整数除 / 取余、取址、任何内存读与调用都不算）。
    fn is_quiet(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u" | "sdiv" | "udiv") => {
                matches!(expression.ty, TypeConstraint::Float { .. })
                    && Self::is_quiet(left)
                    && Self::is_quiet(right)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_quiet(left) && Self::is_quiet(right)
            }
            SemanticExpressionKind::Unary { operator, .. }
                if matches!(operator.as_ref(), "&" | "ref" | "out") =>
            {
                false
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "cast" => {
                matches!(
                    expression.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Float { .. }
                        | TypeConstraint::Enum { .. }
                ) && Self::is_quiet(operand)
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::is_quiet(operand),
            _ => false,
        }
    }

    /// 条件安静时可提前的首句：赋值或表达式语句，不写条件读的局部 / 形参（整句写、字段写的接收者、取址、按引用或传法不明的实参、以及闭包捕获局部上的调用）。
    fn is_quietly_hoistable(
        statement: &SemanticStatement,
        condition: &Arc<SemanticExpression>,
        captured: &HashSet<i32>,
    ) -> bool {
        if !matches!(
            statement.kind,
            SemanticStatementKind::Assign { .. } | SemanticStatementKind::Expression { .. }
        ) {
            return false;
        }

        let read: HashSet<String> = SemanticExpressionWalk::all(Some(condition))
            .iter()
            .filter_map(|node| name_of(node))
            .collect();
        let reads_captured = SemanticExpressionWalk::all(Some(condition))
            .iter()
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if captured.contains(id))
            });
        let mut written: HashSet<String> = HashSet::new();
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            let mut root: &SemanticExpression = target;
            while let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &root.kind
            {
                root = receiver;
            }

            if let Some(root_name) = name_of(root) {
                written.insert(root_name);
            }
        }

        for expression in SemanticExpressionWalk::all_statement(statement) {
            match &expression.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "&" | "ref" | "out") =>
                {
                    if let Some(taken) = name_of(operand) {
                        written.insert(taken);
                    }
                }
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    // 条件读到被闭包捕获的局部时，任意非纯调用都可能间接改写该局部，绝不可把调用提到条件前！
                    if reads_captured && !KnownPureCalls::is_pure(&expression) {
                        return false;
                    }

                    if let Some(self_receiver) = receiver
                        && let Some(receiver_name) = name_of(self_receiver)
                    {
                        written.insert(receiver_name);
                    }

                    for (index, argument) in arguments.iter().enumerate() {
                        if let Some(passed) = name_of(argument)
                            && (parameter_types.is_empty()
                                || index >= parameter_types.len()
                                || matches!(
                                    &parameter_types[index],
                                    khymics_core::ir::TypeConstraint::ManagedByRef {
                                        direction,
                                        ..
                                    } if *direction != khymics_core::ir::ByRefDirection::In
                                )
                                || matches!(parameter_types[index], TypeConstraint::Unknown { .. }))
                        {
                            written.insert(passed);
                        }
                    }
                }
                SemanticExpressionKind::NewObject { .. }
                    if reads_captured && !KnownPureCalls::is_pure_new_object(&expression) =>
                {
                    return false;
                }
                SemanticExpressionKind::Lambda { .. } => return false,
                _ => {}
            }
        }

        written.is_disjoint(&read)
    }

    pub(crate) fn is_hoistable(statement: &SemanticStatement) -> bool {
        matches!(
            statement.kind,
            SemanticStatementKind::Assign { .. }
                | SemanticStatementKind::Expression { .. }
                | SemanticStatementKind::StoreIntrinsic { .. }
                | SemanticStatementKind::Return { .. }
                | SemanticStatementKind::Throw { .. }
        )
    }

    fn is_prefix_hoistable(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        Self::is_pure(value) && Self::is_pure_location(target)
    }

    fn is_pure_location(expression: &SemanticExpression) -> bool {
        matches!(expression.kind, SemanticExpressionKind::Local { .. })
            || matches!(
                &expression.kind,
                SemanticExpressionKind::Field { receiver: None, .. }
            )
            || matches!(
                &expression.kind,
                SemanticExpressionKind::Field { receiver: Some(receiver), .. }
                    if Self::is_pure(receiver)
            )
    }

    fn writes_storage_read_by(
        statement: &SemanticStatement,
        condition: &Arc<SemanticExpression>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return false;
        };

        SemanticExpressionWalk::all(Some(condition))
            .iter()
            .any(|read| Self::same_storage(read, target))
    }

    fn same_storage(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: first_id, .. },
                SemanticExpressionKind::Local { id: second_id, .. },
            ) => first_id == second_id,
            (
                SemanticExpressionKind::Parameter {
                    index: first_index, ..
                },
                SemanticExpressionKind::Parameter {
                    index: second_index,
                    ..
                },
            ) => first_index == second_index,
            (
                SemanticExpressionKind::Field {
                    key: first_key,
                    receiver: first_receiver,
                    is_static: first_static,
                },
                SemanticExpressionKind::Field {
                    key: second_key,
                    receiver: second_receiver,
                    is_static: second_static,
                },
            ) => {
                first_key == second_key
                    && first_static == second_static
                    // 引用类型字段写 `q.x = 5` 可能与条件读的 `p.x` 别名（p == q）：同名同声明类型实例字段保守视为可能别名；
                    // 仅当两侧均落在独立值类型局部上才按接收者区分。
                    && (Self::same_receiver_plain(first_receiver, second_receiver)
                        || (!first_static
                            && (!matches!(
                                first_receiver.as_ref().map(|receiver| &receiver.ty),
                                Some(TypeConstraint::ManagedValue { .. })
                            ) || !matches!(
                                second_receiver.as_ref().map(|receiver| &receiver.ty),
                                Some(TypeConstraint::ManagedValue { .. })
                            ))))
            }
            (
                SemanticExpressionKind::ArrayElement { .. },
                SemanticExpressionKind::ArrayElement { .. },
            ) => true,
            _ => false,
        }
    }

    pub(crate) fn is_pure(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            // 仅绝不会抛 NullReferenceException / 触发 .cctor 的字段读（this 实例字段或值类型上的字段）才可被纯化或随空 if 删除！
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } if matches!(
                &receiver.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ) =>
            {
                true
            }
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => {
                Self::is_pure(receiver)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u" | "sdiv" | "udiv") => {
                matches!(expression.ty, TypeConstraint::Float { .. })
                    && Self::is_pure(left)
                    && Self::is_pure(right)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_pure(left) && Self::is_pure(right)
            }
            SemanticExpressionKind::Unary { operator, .. }
                if matches!(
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
                ) =>
            {
                false
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::is_pure(operand),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                Self::is_read_only_intrinsic(name, arguments) && arguments.iter().all(Self::is_pure)
            }
            _ => false,
        }
    }

    /// 读 TypeInfo / 静态槽 / 比较标志。il2cpp 常按 cctor 旗标把同一段
    /// 用户代码抄进两臂；条件只是读，两臂相同就只留一份。
    /// 任意裸指针解引用 `load.*` 只有在读 `metadata.type:`/`typeof:` 静态元数据时才无异常风险。
    fn is_read_only_intrinsic(name: &str, arguments: &[SemanticExpression]) -> bool {
        name.starts_with("metadata.type:")
            || name.starts_with("typeof:")
            || name.starts_with("arm64.condition.")
            || matches!(name, "compare" | "compare.f")
            || (name.starts_with("load.")
                && !arguments.is_empty()
                && matches!(
                    &arguments[0].kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name: arg_name, .. }
                        if arg_name.starts_with("metadata.type:") || arg_name.starts_with("typeof:")
                ))
    }

    pub(crate) fn unwrap_statements(
        statements: &[StructuredStatement],
    ) -> Vec<StructuredStatement> {
        if statements.len() == 1
            && let StructuredStatement::Block {
                statements: nested, ..
            } = &statements[0]
        {
            return Self::unwrap_statements(nested);
        }
        statements.to_vec()
    }

    /// 发射层本来就不会写出来的 ABI leftover / 合成 noreturn。
    /// 两臂各抄一份不同 SSA 编号的 live-in 赋值时，不跳过就合不上钻石。
    fn visible(statements: &[StructuredStatement]) -> Vec<StructuredStatement> {
        Self::unwrap_statements(statements)
            .into_iter()
            .filter(|statement| !StructuredContinuation::is_invisible(statement))
            .collect()
    }

    fn same_statements_plain(left: &[StructuredStatement], right: &[StructuredStatement]) -> bool {
        Self::same_statements(left, right, &mut SameCtx::Identity)
    }

    fn same_statements(
        left: &[StructuredStatement],
        right: &[StructuredStatement],
        ctx: &mut SameCtx,
    ) -> bool {
        let left = Self::visible(left);
        let right = Self::visible(right);
        if left.len() != right.len() {
            return false;
        }

        for index in 0..left.len() {
            if !Self::same_statement(&left[index], &right[index], ctx) {
                return false;
            }
        }

        true
    }

    fn same_statement(
        left: &StructuredStatement,
        right: &StructuredStatement,
        ctx: &mut SameCtx,
    ) -> bool {
        match (left, right) {
            (
                StructuredStatement::Semantic {
                    statement: first, ..
                },
                StructuredStatement::Semantic {
                    statement: second, ..
                },
            ) => Self::same_semantic(first, second, ctx),
            (
                StructuredStatement::If {
                    condition: first_condition,
                    then: first_then,
                    otherwise: first_else,
                    ..
                },
                StructuredStatement::If {
                    condition: second_condition,
                    then: second_then,
                    otherwise: second_else,
                    ..
                },
            ) => {
                Self::same_expression(first_condition, second_condition, ctx)
                    && Self::same_statements(
                        block_statements(first_then),
                        block_statements(second_then),
                        ctx,
                    )
                    && match (first_else, second_else) {
                        (None, None) => true,
                        (Some(left_else), Some(right_else)) => Self::same_statements(
                            block_statements(left_else),
                            block_statements(right_else),
                            ctx,
                        ),
                        _ => false,
                    }
            }
            (StructuredStatement::Break { .. }, StructuredStatement::Break { .. }) => true,
            (StructuredStatement::Continue { .. }, StructuredStatement::Continue { .. }) => true,
            (
                StructuredStatement::Goto {
                    target_label: first_target,
                    ..
                },
                StructuredStatement::Goto {
                    target_label: second_target,
                    ..
                },
            ) => first_target == second_target,
            _ => false,
        }
    }

    fn same_semantic_plain(left: &SemanticStatement, right: &SemanticStatement) -> bool {
        Self::same_semantic(left, right, &mut SameCtx::Identity)
    }

    fn same_semantic(
        left: &SemanticStatement,
        right: &SemanticStatement,
        ctx: &mut SameCtx,
    ) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticStatementKind::Assign {
                    target: first_target,
                    value: first_value,
                },
                SemanticStatementKind::Assign {
                    target: second_target,
                    value: second_value,
                },
            ) => {
                Self::same_expression(first_target, second_target, ctx)
                    && Self::same_expression(first_value, second_value, ctx)
            }
            (
                SemanticStatementKind::Expression { value: first },
                SemanticStatementKind::Expression { value: second },
            ) => Self::same_expression(first, second, ctx),
            (
                SemanticStatementKind::StoreIntrinsic {
                    name: first_name,
                    arguments: first_args,
                    ..
                },
                SemanticStatementKind::StoreIntrinsic {
                    name: second_name,
                    arguments: second_args,
                    ..
                },
            ) => first_name == second_name && Self::same_expressions(first_args, second_args, ctx),
            (
                SemanticStatementKind::Return { value: first },
                SemanticStatementKind::Return { value: second },
            ) => Self::same_expression_opt(
                first.as_ref().map(|value| value.as_ref()),
                second.as_ref().map(|value| value.as_ref()),
                ctx,
            ),
            (
                SemanticStatementKind::Throw { value: first, .. },
                SemanticStatementKind::Throw { value: second, .. },
            ) => Self::same_expression(first, second, ctx),
            _ => false,
        }
    }

    pub(crate) fn same_expressions(
        left: &[SemanticExpression],
        right: &[SemanticExpression],
        ctx: &mut SameCtx,
    ) -> bool {
        if left.len() != right.len() {
            return false;
        }

        left.iter()
            .zip(right.iter())
            .all(|(first, second)| Self::same_expression(first, second, ctx))
    }

    fn same_expression_opt(
        left: Option<&SemanticExpression>,
        right: Option<&SemanticExpression>,
        ctx: &mut SameCtx,
    ) -> bool {
        match (left, right) {
            (None, None) => true,
            (None, Some(_)) | (Some(_), None) => false,
            (Some(first), Some(second)) => Self::same_expression(first, second, ctx),
        }
    }

    pub(crate) fn same_expression(
        left_expr: &SemanticExpression,
        right_expr: &SemanticExpression,
        ctx: &mut SameCtx,
    ) -> bool {
        match (&left_expr.kind, &right_expr.kind) {
            (
                SemanticExpressionKind::Constant { value: first, .. },
                SemanticExpressionKind::Constant { value: second, .. },
            ) => Self::same_constant(first, second),
            (SemanticExpressionKind::Local { .. }, SemanticExpressionKind::Local { .. }) => {
                Self::same_local(left_expr, right_expr, ctx)
            }
            (
                SemanticExpressionKind::Parameter { index: first, .. },
                SemanticExpressionKind::Parameter { index: second, .. },
            ) => first == second,
            (
                SemanticExpressionKind::Field {
                    key: first_key,
                    receiver: first_receiver,
                    is_static: first_static,
                },
                SemanticExpressionKind::Field {
                    key: second_key,
                    receiver: second_receiver,
                    is_static: second_static,
                },
            ) => {
                first_key == second_key
                    && first_static == second_static
                    && Self::same_receiver(
                        first_receiver.as_ref().map(|r| r.as_ref()),
                        second_receiver.as_ref().map(|r| r.as_ref()),
                        ctx,
                    )
            }
            (
                SemanticExpressionKind::Binary {
                    operator: first_op,
                    left: first_left,
                    right: first_right,
                },
                SemanticExpressionKind::Binary {
                    operator: second_op,
                    left: second_left,
                    right: second_right,
                },
            ) => {
                first_op == second_op
                    && Self::same_expression(first_left, second_left, ctx)
                    && Self::same_expression(first_right, second_right, ctx)
            }
            (
                SemanticExpressionKind::Unary {
                    operator: first_op,
                    operand: first_operand,
                },
                SemanticExpressionKind::Unary {
                    operator: second_op,
                    operand: second_operand,
                },
            ) => {
                first_op == second_op
                    && (!matches!(first_op.as_ref(), "as" | "cast")
                        || left_expr.ty == right_expr.ty)
                    && Self::same_expression(first_operand, second_operand, ctx)
            }
            (
                SemanticExpressionKind::Call {
                    display_name: first_name,
                    dispatch: first_dispatch,
                    method: first_method,
                    receiver: first_receiver,
                    arguments: first_args,
                    ..
                },
                SemanticExpressionKind::Call {
                    display_name: second_name,
                    dispatch: second_dispatch,
                    method: second_method,
                    receiver: second_receiver,
                    arguments: second_args,
                    ..
                },
            ) => {
                first_name == second_name
                    && first_dispatch == second_dispatch
                    && first_method == second_method
                    && Self::same_receiver(
                        first_receiver.as_ref().map(|r| r.as_ref()),
                        second_receiver.as_ref().map(|r| r.as_ref()),
                        ctx,
                    )
                    && Self::same_expressions(first_args, second_args, ctx)
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: first_name,
                    arguments: first_args,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: second_name,
                    arguments: second_args,
                    ..
                },
            ) => first_name == second_name && Self::same_expressions(first_args, second_args, ctx),
            (
                SemanticExpressionKind::ArrayElement {
                    array: first_array,
                    index: first_index,
                    second: first_second,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: second_array,
                    index: second_index,
                    second: second_second,
                    ..
                },
            ) => {
                Self::same_expression(first_array, second_array, ctx)
                    && Self::same_expression(first_index, second_index, ctx)
                    && Self::same_expression_opt(
                        first_second.as_ref().map(|s| s.as_ref()),
                        second_second.as_ref().map(|s| s.as_ref()),
                        ctx,
                    )
            }
            (
                SemanticExpressionKind::Unknown {
                    reason: first_reason,
                    address: first_address,
                },
                SemanticExpressionKind::Unknown {
                    reason: second_reason,
                    address: second_address,
                },
            ) => first_reason == second_reason && first_address == second_address,
            (
                SemanticExpressionKind::NewObject {
                    object_type: first_type,
                    arguments: first_args,
                    ..
                },
                SemanticExpressionKind::NewObject {
                    object_type: second_type,
                    arguments: second_args,
                    ..
                },
            ) => {
                first_type == second_type
                    && left_expr.same_initializer_form(right_expr)
                    && Self::same_expressions(first_args, second_args, ctx)
            }
            (
                SemanticExpressionKind::NewArray {
                    element_type: first_type,
                    length: first_length,
                    extra_lengths: first_extra,
                    elements: first_elements,
                    ..
                },
                SemanticExpressionKind::NewArray {
                    element_type: second_type,
                    length: second_length,
                    extra_lengths: second_extra,
                    elements: second_elements,
                    ..
                },
            ) => {
                first_type == second_type
                    && Self::same_expression(first_length, second_length, ctx)
                    && Self::same_expressions(first_extra, second_extra, ctx)
                    && Self::same_expressions(first_elements, second_elements, ctx)
            }
            _ => false,
        }
    }

    fn same_local(
        left: &SemanticExpression,
        right: &SemanticExpression,
        ctx: &mut SameCtx,
    ) -> bool {
        let SemanticExpressionKind::Local { id: left_id, .. } = &left.kind else {
            return false;
        };
        let SemanticExpressionKind::Local { id: right_id, .. } = &right.kind else {
            return false;
        };
        let left_id = *left_id;
        let right_id = *right_id;
        match ctx {
            SameCtx::Any => true,
            SameCtx::Identity => left_id == right_id,
            SameCtx::Mapping(locals, frozen_left, frozen_right) => {
                if frozen_left.contains(&left_id) || frozen_right.contains(&right_id) {
                    return left_id == right_id;
                }

                if let Some(mapped) = locals.get(&left_id) {
                    return *mapped == right_id;
                }

                if locals.values().any(|mapped| *mapped == right_id) {
                    return false;
                }

                // 换名之后两颗值共用一个局部，声明只能取二者的公共类型：两边是不同的具体引用 / 值类型时，臂里按各自类型做的成员访问
                // 在公共类型上找不到（TinyJson 的 ParseAnonymousValue：List 与 Dictionary 并成 ICollection，两处 Add 都错）。
                if left_id != right_id && Self::distinct_concrete_types(&left.ty, &right.ty) {
                    return false;
                }

                locals.insert(left_id, right_id);
                true
            }
        }
    }

    /// 两边都是定了型的引用类型或值类型，而且不是同一个（一边是 object 也算：并成 object 局部，另一臂的成员访问一样找不到）。
    /// 标量（基元值类型按它的标量算）浮点与整数、宽度不同也是两种值：装箱出的是不同类型的对象，算术也不同
    /// （CBJSON.ParseNumber：两臂 `long.TryParse(s, out long a)` / `double.TryParse(s, out double b)` 共用一格、各自装箱返回，
    /// 并成一个 double 局部成了 `out (long)result`）。不换名只是两臂各留一份尾巴。
    fn distinct_concrete_types(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        if let (Some(first), Some(second)) = (Self::scalar_shape(left), Self::scalar_shape(right)) {
            return first != second;
        }

        match (left, right) {
            (
                TypeConstraint::ManagedReference { ty: Some(a), .. },
                TypeConstraint::ManagedReference { ty: Some(b), .. },
            ) => !AccessPathFacts::same_type(Some(a), Some(b)),
            (
                TypeConstraint::ManagedValue { ty: a, .. },
                TypeConstraint::ManagedValue { ty: b, .. },
            ) => !AccessPathFacts::same_type(Some(a), Some(b)),
            _ => false,
        }
    }

    /// 标量的种类与位宽；`System.Int64` 这类基元值类型按它的标量算。说不清（没定宽、非基元）为空。
    fn scalar_shape(ty: &TypeConstraint) -> Option<(bool, i32)> {
        match ty {
            TypeConstraint::Float { width, .. } if *width > 0 => Some((true, *width)),
            TypeConstraint::Integer { width, .. } if *width > 0 => Some((false, *width)),
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.generic_arguments.is_empty() =>
            {
                match key.name.as_ref() {
                    "Single" => Some((true, 32)),
                    "Double" => Some((true, 64)),
                    "Boolean" => Some((false, 1)),
                    "Byte" | "SByte" => Some((false, 8)),
                    "Char" | "Int16" | "UInt16" => Some((false, 16)),
                    "Int32" | "UInt32" => Some((false, 32)),
                    "Int64" | "UInt64" | "IntPtr" | "UIntPtr" => Some((false, 64)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// 复制薄汇合之后，一侧还用参数，另一侧已经是局部：要看定义才知道是不是同一处存储，这里只认写法相同的。
    fn same_receiver(
        left: Option<&SemanticExpression>,
        right: Option<&SemanticExpression>,
        ctx: &mut SameCtx,
    ) -> bool {
        Self::same_expression_opt(left, right, ctx)
    }

    fn same_receiver_plain(
        left: &Option<Arc<SemanticExpression>>,
        right: &Option<Arc<SemanticExpression>>,
    ) -> bool {
        Self::same_expression_opt(
            left.as_ref().map(|r| r.as_ref()),
            right.as_ref().map(|r| r.as_ref()),
            &mut SameCtx::Identity,
        )
    }

    fn same_constant(left: &ConstValue, right: &ConstValue) -> bool {
        if left == right {
            return true;
        }

        if matches!(left, ConstValue::Str(_) | ConstValue::Bool(_))
            || matches!(right, ConstValue::Str(_) | ConstValue::Bool(_))
        {
            return false;
        }

        // C# `Convert.ToDouble` 失败（Format/InvalidCast/Overflow）→ false；
        // Rust 侧无对应异常面，非数值常量（Null/Type/Undef/Other）直接判不等。
        match (constant_to_double(left), constant_to_double(right)) {
            (Some(a), Some(b)) => a == b || (a.is_nan() && b.is_nan()),
            _ => false,
        }
    }
}

fn constant_to_double(value: &ConstValue) -> Option<f64> {
    match value {
        ConstValue::I8(v) => Some(*v as f64),
        ConstValue::I16(v) => Some(*v as f64),
        ConstValue::I32(v) => Some(*v as f64),
        ConstValue::I64(v) => Some(*v as f64),
        ConstValue::U8(v) => Some(*v as f64),
        ConstValue::U16(v) => Some(*v as f64),
        ConstValue::U32(v) => Some(*v as f64),
        ConstValue::U64(v) => Some(*v as f64),
        ConstValue::F32(v) => Some(*v as f64),
        ConstValue::F64(v) => Some(*v),
        ConstValue::Char(v) => Some((*v as u32) as f64),
        _ => None,
    }
}

fn name_of(expression: &SemanticExpression) -> Option<String> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(format!("L{id}")),
        SemanticExpressionKind::Parameter { index, .. } => Some(format!("P{index}")),
        _ => None,
    }
}

fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn make_if(
    condition: Arc<SemanticExpression>,
    then: StructuredStatement,
    otherwise: Option<StructuredStatement>,
    evidence: EvidenceSet,
) -> StructuredStatement {
    StructuredStatement::If {
        condition,
        then: Box::new(then),
        otherwise: otherwise.map(Box::new),
        evidence,
    }
}

fn if_parts(statement: &StructuredStatement) -> (&Arc<SemanticExpression>, &EvidenceSet) {
    let StructuredStatement::If {
        condition,
        evidence,
        ..
    } = statement
    else {
        unreachable!("expected If statement")
    };
    (condition, evidence)
}
