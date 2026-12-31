//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.Sink.Resolve.cs`.
//!
//! 游标表由 `ArrayAddressing::collect_byte_cursors`（F2 已落地）填充（见
//! `access_path_folding_sink.rs` 头注的两颗同名结构转换）；
//! `RuntimeStructureQueries::try_scalar_cursor_element`（F8）已落地并接线。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::AccessPathFolding;
use super::access_path_folding_sink::{load_access_width, load_ty};
use super::access_path_resolver::AccessPathResolver;
use super::access_path_typing::AccessPathTyping;
use super::linear_address::AddressEvaluator;

/// `ArrayByteCursor` 类型归 F8 `RuntimeStructureQueries`（已落地）；游标表内容
/// 在 `sink_merged_loads` / `sink_merged_stores` 里由 F2 的
/// `ArrayAddressing::collect_byte_cursors` 转换填充。
pub(crate) type ArrayByteCursor = super::runtime_structure_queries::ArrayByteCursor;

impl AccessPathFolding {
    /// clang 尾合并的写：两条路各算一个地址，汇合块里只剩一次 `store(v, L)`。
    pub(crate) fn sink_merged_stores(
        method: SemanticMethod,
        resolver: &mut AccessPathResolver,
        folded: &mut i32,
    ) -> SemanticMethod {
        if method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
        }) {
            return method;
        }
        let facts = Arc::new(AccessPathFacts::new(&method, None));
        let mut evaluator = AddressEvaluator::new(facts.clone());
        let cursors: IndexMap<i32, ArrayByteCursor> =
            super::array_addressing::ArrayAddressing::collect_byte_cursors(&method)
                .into_iter()
                .map(|(id, c)| {
                    (
                        id,
                        super::runtime_structure_queries::ArrayByteCursor {
                            index_id: c.index_id,
                            stride: c.stride,
                            origin: c.origin,
                            array: c.array.map(Arc::new),
                        },
                    )
                })
                .collect();
        let mut blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let (predecessors, exceptional) = Self::predecessors(&method);
        let mut changed = false;
        for join in method.blocks.clone() {
            if join.id == method.entry_block_id
                || exceptional.contains(&join.id)
                || !predecessors.contains_key(&join.id)
            {
                continue;
            }
            let preds = predecessors[&join.id].clone();
            if preds.contains(&join.id) {
                continue;
            }
            let Some(found) = Self::find_merged_store(&blocks[&join.id], &facts) else {
                continue;
            };
            let (index, store_stmt, value, address, offset) = found;
            let value_leaves: Vec<Option<String>> = SemanticExpressionWalk::all(Some(&value))
                .iter()
                .map(|e| Self::local_key(e))
                .collect();
            let mut inserts: IndexMap<i32, SemanticStatement> = IndexMap::new();
            let mut ok = true;
            for pred_id in &preds {
                let access = Self::store_access_of(&value);
                let width = match &store_stmt.kind {
                    SemanticStatementKind::StoreIntrinsic { access_width, .. } => *access_width,
                    _ => 0,
                };
                let Some(lvalue) = Self::resolve_at_predecessor_end(
                    &blocks[pred_id].clone(),
                    &blocks[&join.id].clone(),
                    &address,
                    offset,
                    &access,
                    width,
                    store_stmt.evidence.clone(),
                    &value_leaves,
                    -1,
                    &mut evaluator,
                    resolver,
                    &cursors,
                ) else {
                    inserts.clear();
                    ok = false;
                    break;
                };
                let retargeted = Self::retarget_zero(&value, &lvalue.ty);
                inserts.insert(
                    *pred_id,
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: lvalue,
                            value: retargeted,
                        },
                        evidence: store_stmt.evidence.clone(),
                    },
                );
                let _ = load_ty(&value);
                let _ = load_access_width(&value);
            }
            if !ok || inserts.len() != preds.len() {
                continue;
            }
            for (pred_id, assign) in &inserts {
                let pred = blocks[pred_id].clone();
                let mut stmts: Vec<SemanticStatement> = pred.statements.to_vec();
                let at = stmts.len().saturating_sub(1);
                stmts.insert(at, assign.clone());
                blocks.insert(
                    *pred_id,
                    SemanticBlock {
                        id: pred.id,
                        statements: stmts.into(),
                        exception_successors: pred.exception_successors.clone(),
                    },
                );
            }
            let current = blocks[&join.id].clone();
            let mut stmts: Vec<SemanticStatement> = current.statements.to_vec();
            stmts.remove(index as usize);
            blocks.insert(
                join.id,
                SemanticBlock {
                    id: current.id,
                    statements: stmts.into(),
                    exception_successors: current.exception_successors.clone(),
                },
            );
            *folded += 1;
            changed = true;
        }
        if changed {
            Self::with_blocks(
                &method,
                method
                    .blocks
                    .iter()
                    .map(|b| blocks[&b.id].clone())
                    .collect(),
            )
        } else {
            method
        }
    }

    pub(crate) fn find_merged_store(
        block: &SemanticBlock,
        facts: &AccessPathFacts,
    ) -> Option<(
        i32,
        SemanticStatement,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        i64,
    )> {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                ..
            } = &statement.kind
                && name.as_ref() == "store.unknown"
                && arguments.len() >= 2
                && arguments.len() <= 3
                && let SemanticExpressionKind::Local { id: address_id, .. } =
                    &arguments[1].kind
                && facts.assign_count(*address_id) >= 2
                && Self::is_relocatable(&Arc::new(arguments[0].clone()))
                && !SemanticExpressionWalk::all(Some(&Arc::new(arguments[0].clone())))
                    .iter()
                    .any(|item| {
                        matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == *address_id)
                    })
            {
                let mut offset: i64 = 0;
                if arguments.len() == 3 {
                    match AccessPathFacts::try_integer(&arguments[2]) {
                        Some(v) => offset = v,
                        None => return None,
                    }
                }
                // 写要越过前缀：前缀不能读写内存，也不能改写入值用到的局部。
                let value_leaves: HashSet<String> =
                    SemanticExpressionWalk::all(Some(&Arc::new(arguments[0].clone())))
                        .iter()
                        .filter_map(|e| Self::local_key(e))
                        .collect();
                let prefix_ok = block.statements.iter().take(index).all(|prior| {
                    if !Self::is_quiet_local_assign(prior, *address_id, -1) {
                        return false;
                    }
                    let SemanticStatementKind::Assign { target, value } = &prior.kind else {
                        return false;
                    };
                    if Self::local_key(target).is_some_and(|k| value_leaves.contains(&k)) {
                        return false;
                    }
                    !SemanticExpressionWalk::all(Some(value)).iter().any(|item| {
                        matches!(
                            item.kind,
                            SemanticExpressionKind::Field { .. }
                                | SemanticExpressionKind::ArrayElement { .. }
                        )
                    })
                });
                if prefix_ok {
                    return Some((
                        index as i32,
                        statement.clone(),
                        Arc::new(arguments[0].clone()),
                        Arc::new(arguments[1].clone()),
                        offset,
                    ));
                }
                return None;
            }
            if !Self::is_quiet_local_assign(statement, -1, -1) {
                break;
            }
        }
        None
    }

    pub(crate) fn load_offset(load: &Arc<SemanticExpression>) -> Option<i64> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return None;
        };
        match arguments.len() {
            1 => Some(0),
            2 => AccessPathFacts::try_integer(&arguments[1]),
            _ => None,
        }
    }

    pub(crate) fn store_access_of(value: &SemanticExpression) -> TypeConstraint {
        if AccessPathFacts::try_integer(value) == Some(0) {
            TypeConstraint::unknown(value.evidence.clone())
        } else {
            value.ty.clone()
        }
    }

    pub(crate) fn retarget_zero(
        value: &Arc<SemanticExpression>,
        slot: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        if AccessPathFacts::try_integer(value) == Some(0)
            && matches!(
                slot,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
            )
        {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: khymics_core::ir::ConstValue::Null,
                    written_to_register: false,
                },
                ty: slot.clone(),
                evidence: value.evidence.clone(),
            })
        } else {
            value.clone()
        }
    }

    /// 前驱末尾地址局部指向的托管左值。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_at_predecessor_end(
        pred: &SemanticBlock,
        join: &SemanticBlock,
        address: &Arc<SemanticExpression>,
        offset: i64,
        access: &TypeConstraint,
        access_width: i32,
        evidence: EvidenceSet,
        extra_leaves: &[Option<String>],
        forbidden: i32,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
        cursors: &IndexMap<i32, ArrayByteCursor>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticStatementKind::Branch { target_block } = &pred
            .statements
            .last()
            .map(|s| &s.kind)
            .unwrap_or(&SemanticStatementKind::Return { value: None })
        else {
            return None;
        };
        if *target_block != join.id
            || pred.exception_successors[..] != join.exception_successors[..]
        {
            return None;
        }
        let address_id = match &address.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };
        let mut def_index: i32 = -1;
        for index in (0..pred.statements.len().saturating_sub(1) as i32).rev() {
            if let SemanticStatementKind::Assign { target, .. } =
                &pred.statements[index as usize].kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == address_id)
            {
                def_index = index;
                break;
            }
        }
        if def_index < 0 {
            return None;
        }
        let SemanticStatementKind::Assign {
            value: definition, ..
        } = &pred.statements[def_index as usize].kind
        else {
            return None;
        };
        if !Self::is_relocatable(definition) {
            return None;
        }
        let mut lvalue: Option<Arc<SemanticExpression>> = None;
        if let Some(linear) = evaluator.evaluate(definition).0 {
            let prev_bytes = resolver.access_bytes;
            let prev_exact = resolver.exact_width;
            resolver.access_bytes = access_width;
            resolver.exact_width = access_width > 0;
            let mut shifted = linear.clone();
            shifted.offset = linear.offset.wrapping_add(offset);
            lvalue = resolver.resolve(&shifted, access, &evidence);
            resolver.access_bytes = prev_bytes;
            resolver.exact_width = prev_exact;
        }
        if lvalue.is_none()
            && let Some(element) =
                super::runtime_structure_queries::RuntimeStructureQueries::try_scalar_cursor_element(
                    definition,
                    &evidence,
                    Some(cursors),
                    offset,
                )
            && matches!(element.kind, SemanticExpressionKind::ArrayElement { .. })
            && AccessPathTyping::fits(&element.ty, access)
        {
            lvalue = Some(element);
        }
        let lvalue = lvalue?;
        if AccessPathResolver::is_read_only_runtime_member(&lvalue) && forbidden == -1 {
            return None;
        }
        let mut leaves: HashSet<String> = HashSet::new();
        for source in [definition, &lvalue] {
            for e in SemanticExpressionWalk::all(Some(source)) {
                if let Some(k) = Self::local_key(&e) {
                    leaves.insert(k);
                }
            }
        }
        for k in extra_leaves.iter().flatten() {
            leaves.insert(k.clone());
        }
        for index in def_index + 1..pred.statements.len() as i32 - 1 {
            let stmt = &pred.statements[index as usize];
            if !Self::is_quiet_local_assign(stmt, forbidden, address_id) {
                return None;
            }
            if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                && Self::local_key(target).is_some_and(|k| leaves.contains(&k))
            {
                return None;
            }
        }
        let _ = IndexSet::<i32>::new();
        Some(lvalue)
    }
}
