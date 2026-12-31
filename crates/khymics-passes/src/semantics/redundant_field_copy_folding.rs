//! Port of `Khymics.Decompiler/Semantics/RedundantFieldCopyFolding.cs` (334 lines).
//!
//! 结构体整颗抄写之后紧跟着的逐字段抄写：`x = s; x.f = s.f;`。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::register_lanes::RegisterLanes;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

#[derive(Debug)]
pub struct RedundantFieldCopyFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct RedundantFieldCopyFolding;

impl RedundantFieldCopyFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> RedundantFieldCopyFoldingResult {
        let definitions = SemanticDefinitions::collect(&method);
        let context = method.method.declaring_type.clone();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let statements = &block.statements;
            let mut drop: HashSet<usize> = HashSet::new();
            for index in 1..statements.len() {
                if Self::is_redundant_field_copy(statements, index, &definitions, lookup)
                    || Self::is_restored_register_lane(statements, index, lookup, &context)
                {
                    drop.insert(index);
                }
            }
            if drop.is_empty() {
                continue;
            }
            folded += drop.len() as i32;
            let kept: Vec<SemanticStatement> = statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !drop.contains(index))
                .map(|(_, statement)| statement.clone())
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(kept),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        if folded == 0 {
            RedundantFieldCopyFoldingResult { method, folded: 0 }
        } else {
            RedundantFieldCopyFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn is_redundant_field_copy(
        statements: &[SemanticStatement],
        index: usize,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statements[index].kind else {
            return false;
        };
        let SemanticExpressionKind::Field {
            key: target_key,
            receiver: Some(destination),
            is_static: false,
        } = &target.kind
        else {
            return false;
        };
        // 右侧常还是寄存器局部，顺着单赋值定义看。
        let derefed = SemanticDefinitions::deref(value, definitions);
        let SemanticExpressionKind::Field {
            key: value_key,
            receiver: Some(source),
            is_static: false,
        } = &derefed.kind
        else {
            return false;
        };
        if !FieldKey::same_definition(target_key, value_key)
            && !Self::same_bytes(target, &derefed, lookup)
        {
            return false;
        }

        // `a[i].z = a[i].z`：值经寄存器局部中转时，写过目标就不是空写。
        if SemanticDefinitions::structurally_equal(destination, source) {
            return match &value.kind {
                SemanticExpressionKind::Local { id: carrier, .. } => {
                    !Self::written_since_read(statements, index, *carrier, destination, source)
                }
                _ => true,
            };
        }

        for earlier in (0..index).rev() {
            let statement = &statements[earlier];
            if let SemanticStatementKind::Assign {
                target: whole,
                value: whole_value,
            } = &statement.kind
                && SemanticDefinitions::structurally_equal(whole, destination)
            {
                if SemanticDefinitions::structurally_equal(whole_value, source) {
                    return true;
                }
                let derefed_whole = SemanticDefinitions::deref(whole_value, definitions);
                return SemanticDefinitions::structurally_equal(&derefed_whole, source);
            }

            // 同一颗值的另一个分量还没删，不是冲突。
            if Self::is_sibling_field_copy(statement, destination, source, definitions) {
                continue;
            }

            if Self::writes(statement, destination, source) {
                return false;
            }
        }

        false
    }

    /// 两种类型的字段，在各自值类型里是同一段字节。
    fn same_bytes(
        target: &SemanticExpression,
        value: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let Some(lookup) = lookup else {
            return false;
        };
        if target.ty != value.ty {
            return false;
        }
        let (
            SemanticExpressionKind::Field { key: tkey, .. },
            SemanticExpressionKind::Field { key: vkey, .. },
        ) = (&target.kind, &value.kind)
        else {
            return false;
        };
        Self::offset_of(tkey, lookup)
            .is_some_and(|offset| Self::offset_of(vkey, lookup) == Some(offset))
    }

    fn offset_of(field: &FieldKey, lookup: &dyn IInstanceFieldLookup) -> Option<i64> {
        if let Some(fields) = lookup.complete_unboxed_instance_fields(&field.declaring_type, None) {
            for (offset, binding) in &fields {
                if binding.key.name == field.name {
                    return Some(*offset);
                }
            }
        }
        None
    }

    fn is_sibling_field_copy(
        statement: &SemanticStatement,
        destination: &Arc<SemanticExpression>,
        source: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Field {
            receiver: Some(written),
            is_static: false,
            ..
        } = &target.kind
        else {
            return false;
        };
        if !SemanticDefinitions::structurally_equal(written, destination) {
            return false;
        }
        let derefed = SemanticDefinitions::deref(value, definitions);
        matches!(
            &derefed.kind,
            SemanticExpressionKind::Field { receiver: Some(value_owner), is_static: false, .. }
                if SemanticDefinitions::structurally_equal(value_owner, source)
        )
    }

    /// 局部在定义之后、第 `index` 句之前，有语句写过目标或来源。
    fn written_since_read(
        statements: &[SemanticStatement],
        index: usize,
        carrier: i32,
        destination: &Arc<SemanticExpression>,
        source: &Arc<SemanticExpression>,
    ) -> bool {
        for earlier in (0..index).rev() {
            if let SemanticStatementKind::Assign { target, .. } = &statements[earlier].kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && *id == carrier
            {
                return false;
            }
            if Self::writes(&statements[earlier], destination, source) {
                return true;
            }
        }
        false
    }

    /// 中间的语句改了目标或来源（含它们的字段），或有调用可能改来源。
    fn writes(
        statement: &SemanticStatement,
        destination: &Arc<SemanticExpression>,
        source: &Arc<SemanticExpression>,
    ) -> bool {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            if let SemanticExpressionKind::Field {
                receiver: Some(written),
                ..
            } = &target.kind
                && SemanticDefinitions::structurally_equal(written, destination)
            {
                return true;
            }

            let mut root: &SemanticExpression = target;
            while let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &root.kind
            {
                root = receiver;
            }

            if let SemanticExpressionKind::Local { id: dest_id, .. } = &destination.kind
                && let SemanticExpressionKind::Local { id: written_id, .. } = &root.kind
                && written_id == dest_id
            {
                return true;
            }

            let root_arc = Arc::new(root.clone());
            if SemanticDefinitions::structurally_equal(&root_arc, source)
                || SemanticExpressionWalk::all(Some(source))
                    .iter()
                    .any(|item| SemanticDefinitions::structurally_equal(item, &root_arc))
            {
                return true;
            }
        }

        matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            || SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|item| matches!(item.kind, SemanticExpressionKind::Call { .. }))
    }

    /// 9–16 字节非 HFA 值类型在 x0:x1 里写进同类型存储时分两次写，首寄存器已收成整颗写。
    fn is_restored_register_lane(
        statements: &[SemanticStatement],
        index: usize,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> bool {
        let Some(lookup) = lookup else {
            return false;
        };
        let SemanticStatementKind::Assign { target, value } = &statements[index].kind else {
            return false;
        };
        let SemanticExpressionKind::Field {
            key: field_key,
            receiver: Some(storage),
            ..
        } = &target.kind
        else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: owner, .. } = &storage.ty else {
            return false;
        };
        let Some((aggregate, lane)) = RegisterLanes::try_load_lane(value) else {
            return false;
        };
        if lane != 1 {
            return false;
        }
        let Some(at_lane) = lookup.find_instance_field(
            owner,
            super::register_lanes::LANE_BYTES as i64,
            Some(context),
        ) else {
            return false;
        };
        if at_lane.key.name != field_key.name || !FieldKey::same_definition(&at_lane.key, field_key)
        {
            return false;
        }
        let SemanticStatementKind::Assign {
            target: whole,
            value: stored,
        } = &statements[index - 1].kind
        else {
            return false;
        };
        SemanticDefinitions::structurally_equal(whole, storage)
            && SemanticDefinitions::structurally_equal(stored, &aggregate)
    }

    /// 同一块里紧接着把同一个纯值再写进同一个纯存储位置时删掉后一句。
    pub fn drop_repeated_stores(method: SemanticMethod) -> RedundantFieldCopyFoldingResult {
        let mut folded = 0;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut drop: HashSet<usize> = HashSet::new();
            for index in 0..block.statements.len() {
                let SemanticStatementKind::Assign { target, value } = &block.statements[index].kind
                else {
                    continue;
                };
                if drop.contains(&index)
                    || !Self::is_pure_store_expr(target)
                    || !Self::is_pure_store_expr(value)
                {
                    continue;
                }
                let mut mentioned: HashSet<i32> = HashSet::new();
                let target_arc = Arc::new(target.clone());
                let value_arc = Arc::new(value.clone());
                for node in SemanticExpressionWalk::all(Some(&target_arc))
                    .into_iter()
                    .chain(SemanticExpressionWalk::all(Some(&value_arc)))
                {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        mentioned.insert(*id);
                    }
                }
                for next in index + 1..block.statements.len() {
                    let SemanticStatementKind::Assign {
                        target: later_target,
                        value: later_value,
                    } = &block.statements[next].kind
                    else {
                        break;
                    };
                    if SemanticDefinitions::structurally_equal(later_target, target)
                        && SemanticDefinitions::structurally_equal(later_value, value)
                    {
                        drop.insert(next);
                        continue;
                    }
                    let is_unrelated_local = match &later_target.kind {
                        SemanticExpressionKind::Local { id, .. } => !mentioned.contains(id),
                        _ => false,
                    };
                    if !is_unrelated_local || !Self::is_pure_store_expr(later_value) {
                        break;
                    }
                }
            }
            if drop.is_empty() {
                continue;
            }
            folded += drop.len() as i32;
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !drop.contains(index))
                .map(|(_, statement)| statement.clone())
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(kept),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        if folded == 0 {
            RedundantFieldCopyFoldingResult { method, folded: 0 }
        } else {
            let blocks: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            RedundantFieldCopyFoldingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                folded,
            }
        }
    }

    fn is_pure_store_expr(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .all(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                        | SemanticExpressionKind::Unary { .. }
                        | SemanticExpressionKind::Binary { .. }
                )
            })
    }
}
