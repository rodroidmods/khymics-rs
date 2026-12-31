//! Port of `Khymics.Decompiler/Semantics/ResolvedCallWebSplitting.cs`.
//!
//! NOTE(port): the final `Structuring.LocalWebSplitting.Apply(current,
//! graph(current), …)` step is structuring-bound (no structuring CFG /
//! local-web splitting port exists yet; `analysis::control_flow_graph` is
//! SSA-shaped and incompatible). The factory is therefore typed over
//! `SemanticCfg` and the dead-copy loop + `SplitWebTyping` hook are ported.

use std::sync::Arc;

use indexmap::IndexSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatementKind,
};

use super::access_path_folding::AccessPathFolding;
use super::semantic_cfg::SemanticCfg;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::split_web_typing::SplitWebTyping;

/// 这个方法里 unresolved 直接调用的全部局部实参（web 拆分前要避开的局部）。
pub struct ResolvedCallWebSplitting;

impl ResolvedCallWebSplitting {
    /// 未解析调用的实参里出现的全部局部 id。
    pub fn pending_arguments(method: &SemanticMethod) -> IndexSet<i32> {
        let mut pending = IndexSet::new();
        for node in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                float_registers,
                ..
            } = &node.kind
            else {
                continue;
            };
            if !matches!(
                name.as_ref(),
                "call.indirect" | "call.unknown" | "call.plt" | "call.target"
            ) {
                continue;
            }
            for argument in arguments.iter().chain(float_registers.iter()) {
                if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                    pending.insert(*id);
                }
            }
        }
        pending
    }

    pub fn apply<G>(
        method: SemanticMethod,
        pending: &IndexSet<i32>,
        _graph: G,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod
    where
        G: Fn(&SemanticMethod) -> SemanticCfg,
    {
        if pending.is_empty() {
            return method;
        }
        // 删了 `v = u` 之后 u 也可能没人读了：到不动为止。
        let mut current = method;
        let mut released = false;
        for _round in 0..8 {
            let read = Self::read_locals(&current);
            let dropped: IndexSet<i32> = pending
                .iter()
                .copied()
                .filter(|id| !read.contains(id))
                .collect();
            if dropped.is_empty() {
                break;
            }
            released = true;
            let mut count = 0i32;
            let blocks: Vec<SemanticBlock> = current
                .blocks
                .iter()
                .map(|block| {
                    let kept: Vec<_> = block
                        .statements
                        .iter()
                        .filter(|statement| {
                            let copy = matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if dropped.contains(id))
                                    && matches!(value.kind,
                                        SemanticExpressionKind::Local { .. }
                                        | SemanticExpressionKind::Parameter { .. }
                                        | SemanticExpressionKind::Constant { .. }
                                        | SemanticExpressionKind::Unknown { .. }));
                            if copy {
                                count += 1;
                            }
                            !copy
                        })
                        .cloned()
                        .collect();
                    if kept.len() == block.statements.len() {
                        block.clone()
                    } else {
                        SemanticBlock::with_exception_successors(
                            block.id,
                            kept,
                            block.exception_successors.clone(),
                        )
                    }
                })
                .collect();
            if count == 0 {
                break;
            }
            current = AccessPathFolding::with_blocks(&current, blocks);
        }
        let _ = released;
        // NOTE(port): `Structuring.LocalWebSplitting.Apply(current, graph(current),
        // dropDeadPureDefinitions: released)` is structuring-bound (see header);
        // SplitWebTyping then runs against the un-split method (identity-shaped).
        SplitWebTyping::apply(current.clone(), current, lookup)
    }

    /// 有人读的局部：除了做赋值目标本身之外，出现在哪里都算读。
    fn read_locals(method: &SemanticMethod) -> IndexSet<i32> {
        let mut read: IndexSet<i32> = IndexSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let roots: Vec<Arc<khymics_core::ir::SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    vec![value.clone()]
                }
                _ => SemanticExpressionWalk::roots(statement),
            };
            for node in roots
                .iter()
                .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
            {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    read.insert(*id);
                }
            }
        }
        read
    }
}
