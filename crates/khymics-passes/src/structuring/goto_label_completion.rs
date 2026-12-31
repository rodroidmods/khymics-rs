//! Port of `Khymics.Decompiler/Structuring/GotoLabelCompletion.cs` (90 lines):
//! 归约结束时给没发标签的目标块统一补标签。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{SemanticExpression, SemanticStatement, SemanticStatementKind};

use super::control_flow_graph::{ControlFlowGraph, ControlFlowNode};
use super::structured_ast::StructuredStatement;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_labels::StructuredLabels;
use super::structured_statement_factory::StructuredStatementFactory;

/// 归约按访问顺序决定哪些块发标签：一个块走过之后才有人 `goto` 到它，标签就没发。这样的体原来整份被当成「作用域外的 goto」拒掉，
/// 目标块的语句其实都在，只缺一个标签。归约结束时统一补：找到目标块第一条载荷（或它收尾的条件）在树里的位置，前面放上标签。
/// 块被抄成了几份（位置不唯一）或者找不到时不补，照旧按缺标签拒绝。
pub struct GotoLabelCompletion;

/// C# `Anchor` 的 `object?`（载荷语句或收尾条件表达式）的 Rust 形态。
#[derive(Clone)]
enum Anchor {
    Statement(SemanticStatement),
    Expression(Arc<SemanticExpression>),
}

impl GotoLabelCompletion {
    pub fn apply(body: &StructuredStatement, graph: &ControlFlowGraph) -> StructuredStatement {
        let mut gotos: IndexMap<Arc<str>, i32> = IndexMap::new();
        StructuredLabels::count_gotos(body, &mut gotos);
        let mut labels: Vec<Arc<str>> = Vec::new();
        StructuredLabels::collect_labels(body, &mut labels);
        let defined: HashSet<Arc<str>> = labels.into_iter().collect();
        let mut result = body.clone();
        let mut targets: Vec<Arc<str>> = gotos
            .keys()
            .filter(|name| !defined.contains(&**name))
            .cloned()
            .collect();
        targets.sort();
        for target in &targets {
            let Some(rest) = target.strip_prefix('B') else {
                continue;
            };
            // C# `int.TryParse(target.AsSpan(1))`：允许首尾空白与正负号。
            let Ok(id) = rest.trim().parse::<i32>() else {
                continue;
            };
            let Some(node) = graph.node(id) else {
                continue;
            };
            let Some(anchor) = Self::anchor(node) else {
                continue;
            };

            let label = StructuredStatement::Label {
                name: target.clone(),
                evidence: StructuredStatementFactory::node_evidence(node),
            };
            let found = Cell::new(0);
            let labeled = Self::insert(&result, &anchor, &label, &found);
            if found.get() == 1 {
                result = labeled;
            }
        }

        result
    }

    /// 目标块在树里能认出来的第一样东西：第一条载荷语句，没有载荷时是它收尾的条件。
    fn anchor(node: &ControlFlowNode) -> Option<Anchor> {
        if let Some(StructuredStatement::Semantic { statement, .. }) =
            StructuredStatementFactory::payload(node).first()
        {
            return Some(Anchor::Statement(statement.clone()));
        }
        match StructuredStatementFactory::terminator(&node.block).map(|terminator| &terminator.kind)
        {
            Some(SemanticStatementKind::ConditionalBranch { condition, .. }) => {
                Some(Anchor::Expression(condition.clone()))
            }
            _ => None,
        }
    }

    fn insert(
        block: &StructuredStatement,
        anchor: &Anchor,
        label: &StructuredStatement,
        found: &Cell<i32>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut changed = false;
        for statement in statements.iter() {
            if Self::starts(statement, anchor) {
                found.set(found.get() + 1);
                output.push(label.clone());
                changed = true;
            }

            // C# 用 `ref int found` 穿闭包；`map_children` 的 map 是 `Fn`，
            // 故 found 用 Cell 装（内部可变性等价于 ref 参数的单调计数）。
            let visited = StructuredRewrite::map_children(
                statement,
                JumpScope::root(None),
                &|child: &StructuredStatement, _scope: JumpScope| {
                    Self::insert(child, anchor, label, found)
                },
            );
            // NOTE(port): C# 以 `!ReferenceEquals(visited, statement)` 判变（MapChildren 对有子块的语句恒新建，靠子块引用级联）；Rust 值语义以结构不等判，终局树结构等价。
            if visited != *statement {
                changed = true;
            }
            output.push(visited);
        }

        if changed {
            StructuredStatement::Block {
                statements: Arc::from(output),
                evidence: evidence.clone(),
            }
        } else {
            block.clone()
        }
    }

    fn starts(statement: &StructuredStatement, anchor: &Anchor) -> bool {
        match (statement, anchor) {
            (
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                },
                Anchor::Statement(expected),
            ) => semantic == expected,
            (StructuredStatement::If { condition, .. }, Anchor::Expression(expected)) => {
                Arc::ptr_eq(condition, expected) || condition == expected
            }
            _ => false,
        }
    }
}
