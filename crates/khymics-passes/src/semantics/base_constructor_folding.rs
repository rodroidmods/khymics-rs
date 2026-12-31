//! Port of `Khymics.Decompiler/Semantics/BaseConstructorFolding.cs`.
//!
//! 删掉无参基类构造调用。C# 的 `: base()` 是隐式的；il2cpp 却会留下
//! `call.unknown(this, metadata.method:Base::.ctor)`。带用户实参的 `base(x)` 不动。
//!
//! NOTE(port): `SemanticReachability.KeepReachable` 本地镜像（见 `keep_reachable`，与
//! vector_pair_load_splitting 同一份）；`FactDbVirtualDispatchResolver.TryParseUsageName`
//! 本地镜像 `try_parse_usage_method_name`（F8/metadata 层落地后改引）。

use std::sync::Arc;

use super::semantic_reachability::SemanticReachability;
use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind,
};

pub struct BaseConstructorFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct BaseConstructorFolding;

impl BaseConstructorFolding {
    pub fn apply(method: SemanticMethod) -> BaseConstructorFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::BASE_CALL) {
            return BaseConstructorFoldingResult {
                method,
                folded: 0,
            };
        }
        let assignments = Self::single_assignments(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if Self::is_parameterless_base_ctor_statement(statement, &assignments) {
                    folded += 1;
                    changed = true;
                    continue;
                }
                statements.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if folded == 0 {
            BaseConstructorFoldingResult { method, folded: 0 }
        } else {
            BaseConstructorFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn is_parameterless_base_ctor_statement(
        statement: &SemanticStatement,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let value = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value),
            SemanticStatementKind::Assign { value, .. } => Some(value),
            _ => None,
        };
        value.is_some_and(|value| Self::is_parameterless_base_ctor(value, assignments))
    }

    fn is_parameterless_base_ctor(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            ..
        } = &expression.kind
            && (display_name.as_ref() == ".ctor"
                || method.as_ref().is_some_and(|m| m.name.as_ref() == ".ctor"))
            && arguments.is_empty()
            && Self::is_this(receiver.as_deref(), assignments)
        {
            return true;
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "call.unknown" | "call.indirect") || arguments.is_empty() {
            return false;
        }

        let mut saw_this = false;
        let mut saw_ctor = false;
        for argument in arguments.iter() {
            let current = Self::unwrap(argument, assignments);
            if Self::is_this(Some(&current), assignments) {
                saw_this = true;
                continue;
            }
            if Self::is_ctor_usage(&current, assignments) {
                saw_ctor = true;
                continue;
            }
            if matches!(current.kind, SemanticExpressionKind::Unknown { .. }) {
                continue;
            }
            return false;
        }
        saw_this && saw_ctor
    }

    fn is_this(
        expression: Option<&SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let Some(expression) = expression else {
            return false;
        };
        let current = Self::unwrap(expression, assignments);
        matches!(
            current.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        )
    }

    fn is_ctor_usage(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = Self::unwrap(expression, assignments);
        if let SemanticExpressionKind::Call { display_name, .. } = &current.kind
            && display_name.as_ref() == ".ctor"
        {
            return true;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
            && let Some(method_name) = try_parse_usage_method_name(name)
        {
            return method_name == ".ctor" || method_name == ".cctor";
        }
        false
    }

    fn unwrap(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> SemanticExpression {
        let mut current = expression.clone();
        for _ in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = assignments.get(id)
            {
                current = (**definition).clone();
                continue;
            }
            return current;
        }
        current
    }

    fn single_assignments(method: &SemanticMethod) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_insert(0) += 1;
                values.insert(*id, value.clone());
            }
        }
        values
            .into_iter()
            .filter(|(id, _)| counts.get(id).copied().unwrap_or(0) == 1)
            .collect()
    }
}

/// NOTE(port): `FactDbVirtualDispatchResolver.TryParseUsageName` 本地镜像（只取 methodName）；
/// usage 名是 `metadata.method:{Assembly}:{FullName}::{Name}`{arity}`。
fn try_parse_usage_method_name(name: &str) -> Option<String> {
    let payload = name.strip_prefix("metadata.method:")?;
    if payload.trim().is_empty() {
        return None;
    }
    let separator = payload.rfind("::")?;
    if separator == 0 {
        return None;
    }
    let mut method_part = &payload[separator + 2..];
    if let Some(tick) = method_part.find('`') {
        method_part = &method_part[..tick];
    }
    if let Some(token) = method_part.find('[') {
        method_part = &method_part[..token];
    }
    if method_part.trim().is_empty() {
        None
    } else {
        Some(method_part.to_string())
    }
}
