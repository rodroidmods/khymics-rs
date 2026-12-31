//! Port of `Khymics.Decompiler/Structuring/DuplicatedTestRejoining.cs` (331 lines):
//! 撤销机器层的尾复制：块 T 只有一个条件测试，机器码布局时把这个测试抄到前驱 X 的末尾。
//!
//! NOTE(port): C# `Trace` 为进程静态初始化时读一次的环境开关；此处每次调用现读
//! （行为等价，除非运行中改环境变量）。`Hoistable` 的 tested 形参在 C# 为
//! `SemanticStatement.ConditionalBranch` 记录，此处以该语句本身（`&SemanticStatement`）
//! 承接，条件 / 两臂自其中取。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use crate::semantics::semantic_dump::SemanticDump;
use crate::semantics::semantic_reachability::SemanticReachability;

use super::flow_equivalence::{FlowEquivalence, StructuralEquality};
use super::structured_statement_factory::StructuredStatementFactory;
use super::threaded_edge_rejoining::ThreadedEdgeRejoining;

/// C# `DuplicatedTestRejoining`（internal static）。
pub struct DuplicatedTestRejoining;

impl DuplicatedTestRejoining {
    /// C# `MaximumRounds`。
    const MAXIMUM_ROUNDS: i32 = 256;

    /// C# `Trace`（IL2CPP_TRACE_REJOIN=1）。
    fn trace() -> bool {
        crate::cached_env!("IL2CPP_TRACE_REJOIN") == Some("1")
    }

    /// C# `Apply`。
    pub fn apply(method: &SemanticMethod) -> SemanticMethod {
        let mut current = method.clone();
        for _round in 0..Self::MAXIMUM_ROUNDS {
            match Self::rejoin_once(&current) {
                Some(next) => current = next,
                None => break,
            }
        }
        current
    }

    /// C# `RejoinOnce`。
    fn rejoin_once(method: &SemanticMethod) -> Option<SemanticMethod> {
        let mut tests: IndexMap<String, Vec<i32>> = IndexMap::new();
        let mut exception_targets: HashSet<i32> = HashSet::new();
        for block in method.blocks.iter() {
            if block.statements.len() == 1
                && let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &block.statements[0].kind
                && true_block != false_block
            {
                let key = Self::key(condition);
                tests.entry(key).or_default().push(block.id);
            }

            exception_targets.extend(block.exception_successors.iter().copied());
        }

        if tests.is_empty() {
            return None;
        }

        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut components: Option<(HashMap<i32, i32>, HashSet<i32>)> = None;
        let mut captured: Option<HashSet<i32>> = None;
        for source in method.blocks.iter() {
            let Some(SemanticStatementKind::ConditionalBranch {
                condition: source_condition,
                true_block: source_true,
                false_block: source_false,
            }) = source.statements.last().map(|statement| &statement.kind)
            else {
                continue;
            };
            if source_true == source_false {
                continue;
            }
            let Some(candidates) = tests.get(&Self::key(source_condition)).cloned() else {
                continue;
            };

            for test_id in candidates {
                if test_id == source.id || exception_targets.contains(&test_id) {
                    continue;
                }
                let Some(test) = blocks.get(&test_id).cloned() else {
                    continue;
                };
                if !ThreadedEdgeRejoining::same_region(source, &test) {
                    continue;
                }
                let Some(tested_statement) = test.statements.first().cloned() else {
                    continue;
                };
                let SemanticStatementKind::ConditionalBranch {
                    condition: tested_condition,
                    true_block: tested_true,
                    false_block: tested_false,
                } = &tested_statement.kind
                else {
                    continue;
                };
                let Some(positive) = FlowEquivalence::polarity(source_condition, tested_condition)
                else {
                    continue;
                };

                let when_true = if positive {
                    *source_true
                } else {
                    *source_false
                };
                let when_false = if positive {
                    *source_false
                } else {
                    *source_true
                };
                let mut true_writes: Vec<SemanticStatement> = Vec::new();
                let mut false_writes: Vec<SemanticStatement> = Vec::new();
                if !Self::same_edge(when_true, *tested_true, &blocks, &mut true_writes)
                    || !Self::same_edge(when_false, *tested_false, &blocks, &mut false_writes)
                {
                    continue;
                }

                if captured.is_none() {
                    captured = Some(Self::captured_locals(method));
                }
                let writes = Self::hoistable(
                    &true_writes,
                    &false_writes,
                    &tested_statement,
                    &blocks,
                    captured.as_ref().expect("captured filled above"),
                );
                let Some(writes) = writes else {
                    continue;
                };
                // 受保护区间里测试本身可能抛（读字段判空）：处理器不能看见提前的写。
                if !writes.is_empty() && !test.exception_successors.is_empty() {
                    continue;
                }

                if components.is_none() {
                    components = Some(ThreadedEdgeRejoining::components(method, &blocks));
                }
                let (component_of, cyclic) = components.as_ref().expect("components filled above");
                let test_component = component_of.get(&test_id).copied();
                let source_component = component_of.get(&source.id).copied();
                if (test_component.is_some_and(|value| cyclic.contains(&value))
                    && source_component != test_component)
                    || ThreadedEdgeRejoining::reaches(&blocks, &[test_id], &[source.id])
                {
                    continue;
                }

                if Self::trace() {
                    eprintln!(
                        "[rejoin-test] {} B{} → B{test_id}（前面补 {} 句写）",
                        method.method,
                        source.id,
                        writes.len()
                    );
                }

                let mut statements: Vec<SemanticStatement> = source
                    .statements
                    .iter()
                    .take(source.statements.len() - 1)
                    .cloned()
                    .collect();
                statements.extend(writes.iter().cloned());
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: test_id,
                    },
                    evidence: source
                        .statements
                        .last()
                        .expect("source has a terminator")
                        .evidence
                        .clone(),
                });
                let rejoined = SemanticBlock::with_exception_successors(
                    source.id,
                    Arc::from(statements),
                    source.exception_successors.clone(),
                );
                let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
                rewritten.insert(source.id, rejoined);
                return Some(SemanticReachability::keep_reachable(method, &rewritten));
            }
        }

        None
    }

    /// C# `Key`：条件按自己和反面里较小的写法归一。
    fn key(condition: &Arc<SemanticExpression>) -> String {
        let plain = SemanticDump::expression(condition);
        let negated = SemanticDump::expression(&StructuredStatementFactory::negate(condition));
        if plain <= negated { plain } else { negated }
    }

    /// C# `SameEdge`。
    fn same_edge(
        from_source: i32,
        from_test: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        writes: &mut Vec<SemanticStatement>,
    ) -> bool {
        let target = Self::forwarded(from_test, blocks);
        if Self::forwarded(from_source, blocks) == target {
            return true;
        }

        let Some(hop) = blocks.get(&from_source) else {
            return false;
        };
        let Some(destination) = blocks.get(&target) else {
            return false;
        };

        // X 这边是「几句简单的写 + 跳过去」。
        if !hop.statements.is_empty()
            && let Some(SemanticStatementKind::Branch { target_block: next }) =
                hop.statements.last().map(|statement| &statement.kind)
            && Self::forwarded(*next, blocks) == target
            && hop.statements[..hop.statements.len() - 1]
                .iter()
                .all(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && Self::is_simple(value))
                })
        {
            writes.extend(hop.statements[..hop.statements.len() - 1].iter().cloned());
            return true;
        }

        if hop.statements.len() == 1
            && destination.statements.len() == 1
            && let SemanticStatementKind::Return { value: returned } = &hop.statements[0].kind
            && let SemanticStatementKind::Return { value: expected } =
                &destination.statements[0].kind
        {
            let ret_statement = &hop.statements[0];
            match (returned, expected) {
                (None, None) => return true,
                (None, Some(_)) | (Some(_), None) => return false,
                (Some(returned_expr), Some(expected_expr)) => {
                    if StructuralEquality::equal_expression(returned_expr, expected_expr) {
                        return true;
                    }

                    if let SemanticExpressionKind::Local { .. } = expected_expr.kind
                        && Self::is_simple(returned_expr)
                    {
                        writes.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: expected_expr.clone(),
                                value: returned_expr.clone(),
                            },
                            evidence: ret_statement.evidence.clone(),
                        });
                        return true;
                    }
                }
            }
        }

        false
    }

    /// C# `Forwarded`。
    fn forwarded(id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> i32 {
        let mut current = id;
        let mut seen: HashSet<i32> = HashSet::new();
        while seen.insert(current) {
            let Some(block) = blocks.get(&current) else {
                break;
            };
            if block.statements.len() == 1
                && let SemanticStatementKind::Branch { target_block } = &block.statements[0].kind
            {
                current = *target_block;
            } else {
                break;
            }
        }
        current
    }

    /// C# `IsSimple`。
    fn is_simple(value: &SemanticExpression) -> bool {
        matches!(
            value.kind,
            SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Local { .. }
        )
    }

    /// C# `Hoistable`。
    fn hoistable(
        true_writes: &[SemanticStatement],
        false_writes: &[SemanticStatement],
        tested: &SemanticStatement,
        blocks: &IndexMap<i32, SemanticBlock>,
        captured: &HashSet<i32>,
    ) -> Option<Vec<SemanticStatement>> {
        if true_writes.is_empty() && false_writes.is_empty() {
            return Some(Vec::new());
        }

        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &tested.kind
        else {
            return None;
        };

        if !FlowEquivalence::is_pure(condition) {
            return None;
        }

        let mut writes: Vec<SemanticStatement> = Vec::new();
        for write in true_writes.iter().chain(false_writes.iter()) {
            let (write_target, write_value) = match &write.kind {
                SemanticStatementKind::Assign { target, value } => (target, value),
                _ => continue,
            };
            let known = writes.iter().find(|item| {
                let SemanticStatementKind::Assign { target, .. } = &item.kind else {
                    return false;
                };
                Self::same_local(target, write_target)
            });
            match known {
                None => writes.push(write.clone()),
                Some(known_write) => {
                    let SemanticStatementKind::Assign {
                        value: known_value, ..
                    } = &known_write.kind
                    else {
                        continue;
                    };
                    if !StructuralEquality::equal_expression(known_value, write_value) {
                        return None;
                    }
                }
            }
        }

        fn local_id(expression: &SemanticExpression) -> Option<i32> {
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            }
        }

        let written: HashSet<i32> = writes
            .iter()
            .filter_map(|write| match &write.kind {
                SemanticStatementKind::Assign { target, .. } => local_id(target),
                _ => None,
            })
            .collect();
        let read: HashSet<i32> = SemanticExpressionWalk::all(Some(condition))
            .iter()
            .filter_map(|node| local_id(node))
            .collect();
        if written.iter().any(|id| read.contains(id))
            || written.iter().any(|id| captured.contains(id))
            || writes.iter().any(|write| match &write.kind {
                SemanticStatementKind::Assign { value, .. } => match &value.kind {
                    SemanticExpressionKind::Local { id, .. } => written.contains(id),
                    _ => false,
                },
                _ => false,
            })
        {
            return None;
        }

        for write in writes.iter() {
            let SemanticStatementKind::Assign { target, .. } = &write.kind else {
                continue;
            };
            let Some(id) = local_id(target) else {
                continue;
            };
            let in_true = true_writes.iter().any(|item| match &item.kind {
                SemanticStatementKind::Assign { target: other, .. } => {
                    Self::same_local(other, target)
                }
                _ => false,
            });
            let in_false = false_writes.iter().any(|item| match &item.kind {
                SemanticStatementKind::Assign { target: other, .. } => {
                    Self::same_local(other, target)
                }
                _ => false,
            });
            if (!in_true && Self::read_before_write(blocks, *true_block, id))
                || (!in_false && Self::read_before_write(blocks, *false_block, id))
            {
                return None;
            }
        }

        Some(writes)
    }

    /// C# `SameLocal`。
    fn same_local(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    /// C# `CapturedLocals`：闭包体里读到的局部。
    fn captured_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut lambdas: Vec<Arc<SemanticExpression>> = Vec::new();
        for block in method.blocks.iter() {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
                        lambdas.push(node);
                    }
                }
            }
        }

        let mut result: HashSet<i32> = HashSet::new();
        for lambda in lambdas.iter() {
            for node in SemanticExpressionWalk::all(Some(lambda)) {
                if let SemanticExpressionKind::Local { id, .. } = node.kind {
                    result.insert(id);
                }
            }
        }
        result
    }

    /// C# `ReadBeforeWrite`：从 `start` 块开头往下（普通边和异常边），有没有一条路在改写之前读 `local`。
    fn read_before_write(blocks: &IndexMap<i32, SemanticBlock>, start: i32, local: i32) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![start];
        while let Some(current) = pending.pop() {
            if !seen.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current).cloned() else {
                continue;
            };

            // 块里任何一句都可能抛：异常边算在块开头的状态上。
            for handler in block.exception_successors.iter().copied() {
                pending.push(handler);
            }

            let mut written = false;
            for statement in block.statements.iter() {
                let reads: Vec<Arc<SemanticExpression>> = match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        SemanticExpressionWalk::all(Some(value))
                    }
                    _ => SemanticExpressionWalk::all_statement(statement),
                };
                if reads.iter().any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local)) {
                    return true;
                }

                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                {
                    written = true;
                    break;
                }
            }

            if !written {
                for next in SemanticReachability::statement_successors(&block) {
                    pending.push(next);
                }
            }
        }

        false
    }
}
