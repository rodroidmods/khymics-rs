//! Port of `Khymics.Decompiler/Ir/SemanticInvariantVerifier.cs`.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;

use crate::model::DiagnosticSeverity;

use super::semantic_expression_map::SemanticLocalRenumbering;
use super::semantic_expression_walk::SemanticExpressionWalk;
use super::semantic_ir::{
    SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatementKind,
};
use super::type_constraints::{ByRefDirection, TypeConstraint, TypeConstraintShape};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SemanticInvariantIssue {
    pub code: Arc<str>,
    pub severity: DiagnosticSeverity,
    pub message: Arc<str>,
    pub block_id: Option<i32>,
    pub local_id: Option<i32>,
}

impl SemanticInvariantIssue {
    pub fn new(
        code: impl Into<Arc<str>>,
        severity: DiagnosticSeverity,
        message: impl Into<Arc<str>>,
    ) -> Self {
        Self {
            code: code.into(),
            severity,
            message: message.into(),
            block_id: None,
            local_id: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemanticInvariantReport {
    pub issues: Vec<SemanticInvariantIssue>,
}

impl SemanticInvariantReport {
    pub fn is_valid(&self) -> bool {
        self.issues
            .iter()
            .all(|issue| issue.severity != DiagnosticSeverity::Error)
    }

    pub fn has_warnings(&self) -> bool {
        self.issues
            .iter()
            .any(|issue| issue.severity == DiagnosticSeverity::Warning)
    }
}

/// Structural, control-flow, def-use and type-consistency checks for the
/// semantic IR, to catch dangling edges, undefined local reads, conflicting
/// local types, runaway expression depth and malformed StoreIntrinsic.
pub struct SemanticInvariantVerifier;

pub(crate) static C_VERIFY: crate::prof::Counter = crate::prof::Counter::new("verify");

impl SemanticInvariantVerifier {
    pub fn verify(method: &SemanticMethod, max_expression_depth: i32) -> SemanticInvariantReport {
        C_VERIFY.time(|| Self::verify_inner(method, max_expression_depth))
    }

    fn verify_inner(method: &SemanticMethod, max_expression_depth: i32) -> SemanticInvariantReport {
        let mut issues: Vec<SemanticInvariantIssue> = Vec::new();
        let mut block_ids: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            if !block_ids.insert(block.id) {
                let mut issue = SemanticInvariantIssue::new(
                    "SEM005",
                    DiagnosticSeverity::Error,
                    format!("重复的基本块编号 B{}。", block.id),
                );
                issue.block_id = Some(block.id);
                issues.push(issue);
            }
        }

        if !method.blocks.is_empty() && !block_ids.contains(&method.entry_block_id) {
            let mut issue = SemanticInvariantIssue::new(
                "SEM006",
                DiagnosticSeverity::Error,
                format!("入口块 B{} 不存在于方法块表中。", method.entry_block_id),
            );
            issue.block_id = Some(method.entry_block_id);
            issues.push(issue);
        }

        let mut defined_locals: HashSet<i32> = HashSet::new();
        let mut read_locals: IndexMap<i32, i32> = IndexMap::new();
        let mut local_types: IndexMap<i32, TypeConstraint> = IndexMap::new();
        let mut conflicted_locals: HashSet<i32> = HashSet::new();

        if max_expression_depth > 0 {
            let depth = SemanticExpressionWalk::max_depth(method);
            if depth > max_expression_depth {
                issues.push(SemanticInvariantIssue::new(
                    "SEM003",
                    DiagnosticSeverity::Error,
                    format!(
                        "表达式最大嵌套深度 {} 超过上限 {}。",
                        depth, max_expression_depth
                    ),
                ));
                return SemanticInvariantReport { issues };
            }
        }

        for block in &method.blocks {
            for ex_target in block.exception_successors.iter() {
                if !block_ids.contains(ex_target) {
                    let mut issue = SemanticInvariantIssue::new(
                        "SEM007",
                        DiagnosticSeverity::Error,
                        format!("块 B{} 的异常后继 B{} 不存在。", block.id, ex_target),
                    );
                    issue.block_id = Some(block.id);
                    issues.push(issue);
                }
            }

            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Branch { target_block }
                        if !block_ids.contains(target_block) =>
                    {
                        let mut issue = SemanticInvariantIssue::new(
                            "SEM008",
                            DiagnosticSeverity::Error,
                            format!("块 B{} 跳转到不存在的块 B{}。", block.id, target_block),
                        );
                        issue.block_id = Some(block.id);
                        issues.push(issue);
                    }
                    SemanticStatementKind::ConditionalBranch {
                        true_block,
                        false_block,
                        ..
                    } => {
                        if !block_ids.contains(true_block) {
                            let mut issue = SemanticInvariantIssue::new(
                                "SEM008",
                                DiagnosticSeverity::Error,
                                format!(
                                    "块 B{} 条件真分支跳转到不存在的块 B{}。",
                                    block.id, true_block
                                ),
                            );
                            issue.block_id = Some(block.id);
                            issues.push(issue);
                        }

                        if !block_ids.contains(false_block) {
                            let mut issue = SemanticInvariantIssue::new(
                                "SEM008",
                                DiagnosticSeverity::Error,
                                format!(
                                    "块 B{} 条件假分支跳转到不存在的块 B{}。",
                                    block.id, false_block
                                ),
                            );
                            issue.block_id = Some(block.id);
                            issues.push(issue);
                        }
                    }
                    SemanticStatementKind::StoreIntrinsic {
                        name,
                        arguments,
                        value_count,
                        ..
                    } if *value_count > 0 && (*value_count as usize) >= arguments.len() => {
                        let mut issue = SemanticInvariantIssue::new(
                            "SEM004",
                            DiagnosticSeverity::Warning,
                            format!(
                                "块 B{} 的 {} 声明了 ValueCount={}，但总参数只有 {} 个。",
                                block.id,
                                name,
                                value_count,
                                arguments.len()
                            ),
                        );
                        issue.block_id = Some(block.id);
                        issues.push(issue);
                    }
                    _ => {}
                }

                SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                    match &expression.kind {
                        SemanticExpressionKind::AddressOf { target } => {
                            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                                defined_locals.insert(*id);
                            }
                        }
                        SemanticExpressionKind::Call {
                            structure_return,
                            parameter_types,
                            arguments,
                            ..
                        } => {
                            if let Some(structure_return) = structure_return {
                                if let SemanticExpressionKind::Local { id, .. } =
                                    &structure_return.kind
                                {
                                    defined_locals.insert(*id);
                                }
                            }

                            if !parameter_types.is_empty() {
                                let count = arguments.len().min(parameter_types.len());
                                for index in 0..count {
                                    if matches!(
                                        &parameter_types[index],
                                        TypeConstraint::ManagedByRef {
                                            direction,
                                            ..
                                        } if *direction != ByRefDirection::In
                                    ) {
                                        if let SemanticExpressionKind::Local { id, .. } =
                                            &arguments[index].kind
                                        {
                                            defined_locals.insert(*id);
                                        }
                                    }
                                }
                            }
                        }
                        SemanticExpressionKind::NewObject {
                            parameter_types,
                            arguments,
                            ..
                        } if !parameter_types.is_empty() => {
                            let count = arguments.len().min(parameter_types.len());
                            for index in 0..count {
                                if matches!(
                                    &parameter_types[index],
                                    TypeConstraint::ManagedByRef { direction, .. }
                                        if *direction != ByRefDirection::In
                                ) {
                                    if let SemanticExpressionKind::Local { id, .. } =
                                        &arguments[index].kind
                                    {
                                        defined_locals.insert(*id);
                                    }
                                }
                            }
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            structure_return: Some(structure_return),
                            ..
                        } => {
                            if let SemanticExpressionKind::Local { id, .. } = &structure_return.kind
                            {
                                defined_locals.insert(*id);
                            }
                        }
                        _ => {}
                    }
                });

                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        defined_locals.insert(*id);
                        Self::record_local_type(
                            target,
                            &mut local_types,
                            &mut conflicted_locals,
                            &mut issues,
                            block.id,
                        );
                        SemanticExpressionWalk::for_each_evaluated_ref(
                            value,
                            &mut |expression| {
                                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                                {
                                    read_locals.entry(*id).or_insert(block.id);
                                    Self::record_local_type(
                                        expression,
                                        &mut local_types,
                                        &mut conflicted_locals,
                                        &mut issues,
                                        block.id,
                                    );
                                }
                            },
                        );
                        continue;
                    }
                }

                SemanticExpressionWalk::for_each_evaluated_statement(
                    statement,
                    &mut |expression| {
                        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                            read_locals.entry(*id).or_insert(block.id);
                            Self::record_local_type(
                                expression,
                                &mut local_types,
                                &mut conflicted_locals,
                                &mut issues,
                                block.id,
                            );
                        }
                    },
                );
            }
        }

        for (local_id, block_id) in &read_locals {
            if SemanticLocalRenumbering::bucket(*local_id) == 0
                && !defined_locals.contains(local_id)
            {
                let mut issue = SemanticInvariantIssue::new(
                    "SEM001",
                    DiagnosticSeverity::Warning,
                    format!(
                        "局部 v{} 在块 B{} 中被读取，但在整个方法中没有任何赋值定义。",
                        local_id, block_id
                    ),
                );
                issue.block_id = Some(*block_id);
                issue.local_id = Some(*local_id);
                issues.push(issue);
            }
        }

        SemanticInvariantReport { issues }
    }

    fn record_local_type(
        local: &SemanticExpression,
        local_types: &mut IndexMap<i32, TypeConstraint>,
        conflicted_locals: &mut HashSet<i32>,
        issues: &mut Vec<SemanticInvariantIssue>,
        block_id: i32,
    ) {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return;
        };

        if local.ty.is_unknown() {
            return;
        }

        let Some(previous) = local_types.get(id) else {
            local_types.insert(*id, local.ty.clone());
            return;
        };

        if !TypeConstraintShape::same(Some(previous), Some(&local.ty))
            && conflicted_locals.insert(*id)
        {
            let mut issue = SemanticInvariantIssue::new(
                "SEM002",
                DiagnosticSeverity::Warning,
                format!(
                    "局部 v{} 同时携带不同的类型约束：{} 与 {}。",
                    id,
                    previous.variant_name(),
                    local.ty.variant_name()
                ),
            );
            issue.block_id = Some(block_id);
            issue.local_id = Some(*id);
            issues.push(issue);
        }
    }
}
