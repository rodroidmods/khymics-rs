//! Port of `Khymics.Decompiler/Ir/SemanticLocalTable.cs`.

use rustc_hash::FxHashSet as HashSet;
use std::sync::Arc;

use crate::FxIndexMap as IndexMap;

use super::semantic_expression_map::SemanticLocalRenumbering;
use super::semantic_expression_walk::SemanticExpressionWalk;
use super::semantic_ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind,
};
use super::type_constraints::{TypeConstraint, TypeConstraintMerger};

/// Method-level local symbol: authoritative declaration type, naming preference,
/// scope bucket (outer = 0, nested lambda >= 1) and semantic flags.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SemanticLocalSymbol {
    pub id: i32,
    pub preferred_name: Option<Arc<str>>,
    pub declared_type: TypeConstraint,
    pub scope_bucket: i32,
    pub is_ref_local: bool,
    pub is_captured: bool,
}

impl SemanticLocalSymbol {
    pub fn new(
        id: i32,
        preferred_name: Option<Arc<str>>,
        declared_type: TypeConstraint,
        scope_bucket: i32,
        is_ref_local: bool,
        is_captured: bool,
    ) -> Self {
        Self {
            id,
            preferred_name,
            declared_type,
            scope_bucket,
            is_ref_local,
            is_captured,
        }
    }
}

/// Local symbol table attached to `SemanticMethod`. Removes the ambiguity of the
/// same `Local.Id` carrying different types at different occurrences and
/// survives block-graph rebuilds.
#[derive(Clone, Debug, Default)]
pub struct SemanticLocalTable {
    /// Copy-on-write: `SemanticMethod` is cloned and mapped on every pass, and
    /// the table is usually shared unchanged, so cloning must stay O(1).
    symbols: Arc<IndexMap<i32, SemanticLocalSymbol>>,
}

impl SemanticLocalTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn count(&self) -> usize {
        self.symbols.len()
    }

    pub fn symbols(&self) -> &IndexMap<i32, SemanticLocalSymbol> {
        self.symbols.as_ref()
    }

    fn symbols_mut(&mut self) -> &mut IndexMap<i32, SemanticLocalSymbol> {
        Arc::make_mut(&mut self.symbols)
    }

    pub fn declare(&mut self, symbol: SemanticLocalSymbol) {
        self.symbols_mut().insert(symbol.id, symbol);
    }

    pub fn try_get(&self, id: i32) -> Option<&SemanticLocalSymbol> {
        self.symbols.get(&id)
    }

    pub fn remove(&mut self, id: i32) {
        self.symbols_mut().shift_remove(&id);
    }

    pub fn copy_from(&mut self, other: &SemanticLocalTable) {
        if self.symbols.is_empty() {
            self.symbols = other.symbols.clone();
            return;
        }
        for (id, symbol) in other.symbols.iter() {
            self.symbols_mut().insert(*id, symbol.clone());
        }
    }

    /// Synchronize / complete symbol entries from the method block graph's
    /// definitions, uses and closure captures.
    pub fn sync_from_blocks(&mut self, blocks: &[SemanticBlock]) {
        let mut captured: HashSet<i32> = HashSet::default();
        let mut enclosing_buckets: HashSet<i32> = HashSet::default();
        enclosing_buckets.insert(0);

        for block in blocks {
            for statement in block.statements.iter() {
                self.scan_statement(statement, 0, &mut captured, &mut enclosing_buckets);
            }
        }

        if !captured.is_empty() {
            for id in captured {
                if let Some(symbol) = self.symbols.get(&id).cloned() {
                    if !symbol.is_captured {
                        let mut next = symbol;
                        next.is_captured = true;
                        self.symbols_mut().insert(id, next);
                    }
                }
            }
        }
    }

    fn scan_statement(
        &mut self,
        statement: &SemanticStatement,
        current_bucket: i32,
        captured: &mut HashSet<i32>,
        enclosing_buckets: &mut HashSet<i32>,
    ) {
        let added = enclosing_buckets.insert(current_bucket);
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                let is_captured = captured.contains(id);
                self.observe_local(target, is_captured);
            }
        }

        let roots = SemanticExpressionWalk::roots(statement);
        self.scan_expressions(roots, current_bucket, captured, enclosing_buckets);

        if added {
            enclosing_buckets.remove(&current_bucket);
        }
    }

    fn scan_expressions(
        &mut self,
        roots: Vec<Arc<SemanticExpression>>,
        current_bucket: i32,
        captured: &mut HashSet<i32>,
        enclosing_buckets: &mut HashSet<i32>,
    ) {
        let mut stack = roots;
        while let Some(expression) = stack.pop() {
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if SemanticLocalRenumbering::bucket(*id) != current_bucket
                        && enclosing_buckets.contains(&SemanticLocalRenumbering::bucket(*id))
                    {
                        captured.insert(*id);
                    }
                }
                SemanticExpressionKind::AddressOf { target } => {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        let is_captured = captured.contains(id);
                        self.observe_local(target, is_captured);
                        if SemanticLocalRenumbering::bucket(*id) != current_bucket
                            && enclosing_buckets.contains(&SemanticLocalRenumbering::bucket(*id))
                        {
                            captured.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::Lambda { graph, body, .. } => {
                    let lambda_bucket = match graph {
                        Some(graph) => SemanticLocalRenumbering::own_bucket(graph),
                        None => Self::infer_body_bucket(body),
                    };
                    let next_bucket = if lambda_bucket >= 0 {
                        lambda_bucket
                    } else {
                        current_bucket + 1
                    };
                    let statements: Vec<SemanticStatement> =
                        expression.body_statements().into_iter().cloned().collect();
                    for statement in &statements {
                        self.scan_statement(statement, next_bucket, captured, enclosing_buckets);
                    }
                }
                _ => {
                    let children = SemanticExpressionWalk::children(&expression);
                    for child in children.into_iter().rev() {
                        stack.push(child);
                    }
                }
            }
        }
    }

    fn infer_body_bucket(body: &Arc<[SemanticStatement]>) -> i32 {
        let mut own = -1;
        for statement in body.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    if *id >= SemanticLocalRenumbering::NESTED_BASE {
                        let bucket = SemanticLocalRenumbering::bucket(*id);
                        if bucket > own {
                            own = bucket;
                        }
                    }
                }
            }
        }

        own
    }

    fn observe_local(&mut self, local: &SemanticExpression, is_captured: bool) {
        let SemanticExpressionKind::Local {
            id, preferred_name, ..
        } = &local.kind
        else {
            return;
        };
        let id = *id;
        let is_ref = matches!(&local.ty, TypeConstraint::ManagedByRef { .. });

        if let Some(existing) = self.symbols.get(&id).cloned() {
            let mut next_type = existing.declared_type.clone();
            let local_unknown = local.ty.is_unknown();
            let local_conflict = local.ty.is_conflict();
            if existing.declared_type.is_unknown() && !local_unknown && !local_conflict {
                next_type = local.ty.clone();
            } else if !local_unknown && !local_conflict && !existing.declared_type.is_unknown() {
                let merged = TypeConstraintMerger::merge(&existing.declared_type, &local.ty);
                if !merged.is_conflict() {
                    next_type = merged;
                }
            }

            let next_name = existing
                .preferred_name
                .clone()
                .or_else(|| preferred_name.as_ref().cloned());
            self.symbols_mut().insert(
                id,
                SemanticLocalSymbol {
                    id,
                    preferred_name: next_name,
                    declared_type: next_type,
                    scope_bucket: existing.scope_bucket,
                    is_ref_local: existing.is_ref_local || is_ref,
                    is_captured: existing.is_captured || is_captured,
                },
            );
            return;
        }

        let declared_type = if local.ty.is_conflict() {
            TypeConstraint::unknown(local.evidence.clone())
        } else {
            local.ty.clone()
        };
        self.symbols_mut().insert(
            id,
            SemanticLocalSymbol {
                id,
                preferred_name: preferred_name.as_ref().cloned(),
                declared_type,
                scope_bucket: SemanticLocalRenumbering::bucket(id),
                is_ref_local: is_ref,
                is_captured,
            },
        );
    }
}
