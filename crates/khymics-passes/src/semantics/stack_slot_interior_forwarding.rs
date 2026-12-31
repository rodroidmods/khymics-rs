//! Port of `Khymics.Decompiler/Semantics/StackSlotInteriorForwarding.cs` (259 lines).
//!
//! 整颗值类型先写进栈槽、再从槽的中间按字段读回来：读的是那颗值在这个位移上的字段。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::evaluation_effects::EvaluationEffects;
use super::instance_offset_fields::InstanceOffsetFields;
use super::semantic_cfg::SemanticCfg;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::IInstanceFieldLookup;

#[derive(Clone)]
struct Stored {
    value: SemanticExpression,
    ty: TypeKey,
    width: i32,
}

pub struct StackSlotInteriorForwarding;

impl StackSlotInteriorForwarding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let context = method.method.declaring_type.clone();
        let mut changed = false;
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        let cfg = SemanticCfg::build(&method, None);
        let mut exits: IndexMap<i32, IndexMap<i32, Stored>> = IndexMap::new();
        for block in &method.blocks {
            let all_preds = cfg.predecessors_of(block.id, true);
            let normal_preds = cfg.predecessors_of(block.id, false);
            let mut stored: IndexMap<i32, Stored> = if all_preds.len() == 1
                && normal_preds.len() == 1
                && all_preds[0] == normal_preds[0]
                && exits.contains_key(&normal_preds[0])
            {
                exits[&normal_preds[0]].clone()
            } else {
                IndexMap::new()
            };
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            for index in 0..statements.len() {
                let mut statement = statements[index].clone();
                if !stored.is_empty() {
                    let stored_ref = &stored;
                    let next = SemanticExpressionRewrite::statement(
                        &statement,
                        &|expression: Arc<SemanticExpression>| {
                            Self::forwarded(expression.clone(), stored_ref, lookup, &context)
                                .unwrap_or(expression)
                        },
                        false,
                    );
                    if next != statement {
                        statements[index] = next.clone();
                        statement = next;
                        changed = true;
                    }
                }
                Self::update(&mut stored, &statement);
            }
            exits.insert(block.id, stored);
            blocks.push(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }

        if changed {
            AccessPathFolding::with_blocks(&method, blocks)
        } else {
            method
        }
    }

    fn forwarded(
        expression: Arc<SemanticExpression>,
        stored: &IndexMap<i32, Stored>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() != 2 {
            return None;
        }
        let SemanticExpressionKind::Local { id: root, .. } = &arguments[0].kind else {
            return None;
        };
        let width = if *access_width > 0 {
            *access_width
        } else {
            Self::bytes(&expression.ty).unwrap_or(0)
        };
        let offset = SemanticConstants::try_int64(&arguments[1])?;
        let slot = stored.get(root)?;
        if width <= 0 || offset <= 0 || offset + width as i64 > slot.width as i64 {
            return None;
        }

        // 落在嵌套的值类型字段上：沿首字段往里走到和这次读一样宽的标量。
        let mut leaf = InstanceOffsetFields::resolve(
            &slot.ty,
            offset,
            &slot.value,
            lookup,
            Some(context),
            &expression.evidence,
            None,
        )?;
        for _depth in 0..8 {
            let TypeConstraint::ManagedValue { ty: inner, .. } = &leaf.ty else {
                break;
            };
            leaf = if lookup.is_value_type(inner, Some(context)) == Some(true) {
                InstanceOffsetFields::resolve(
                    inner,
                    0,
                    &leaf,
                    lookup,
                    Some(context),
                    &expression.evidence,
                    None,
                )?
            } else {
                return None;
            };
        }

        if Self::bytes(&leaf.ty) == Some(width) {
            Some(Arc::new(leaf))
        } else {
            None
        }
    }

    fn update(stored: &mut IndexMap<i32, Stored>, statement: &SemanticStatement) {
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
            && matches!(name.as_ref(), "store.unknown" | "store.compound")
            && *access_width > 0
            && (arguments.len() == 2 || arguments.len() == 3)
            && matches!(&arguments[1].kind, SemanticExpressionKind::Local { .. })
            && (arguments.len() == 2 || SemanticConstants::try_int64(&arguments[2]) == Some(0))
            && matches!(&arguments[0].ty, TypeConstraint::ManagedValue { .. })
        {
            let SemanticExpressionKind::Local { id: root, .. } = &arguments[1].kind else {
                unreachable!()
            };
            let root = *root;
            let width = *access_width;
            let TypeConstraint::ManagedValue { ty, .. } = &arguments[0].ty else {
                unreachable!()
            };
            stored.shift_remove(&root);
            // 禁止缓存带可观测副作用的表达式，避免多次槽读重复求值。
            if !EvaluationEffects::any_observable(&Arc::new(arguments[0].clone())) {
                stored.insert(
                    root,
                    Stored {
                        value: arguments[0].clone(),
                        ty: ty.clone(),
                        width,
                    },
                );
            }
            return;
        }

        if stored.is_empty() {
            return;
        }

        if matches!(statement.kind, SemanticStatementKind::MemoryFence { .. }) {
            stored.clear();
            return;
        }

        // 调用、说不清的存储或内存屏障都可能改写槽内或槽值引用的内存。
        let may_clobber = SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => !matches!(
                    name.as_ref(),
                    "load.unknown" | "load.compound" | "load.compound_part"
                ),
                _ => false,
            });
        if may_clobber {
            stored.clear();
            return;
        }

        if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
            let mut written_locals: HashSet<i32> = HashSet::new();
            for argument in arguments.iter() {
                for node in SemanticExpressionWalk::all(Some(&Arc::new(argument.clone()))) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        written_locals.insert(*id);
                    }
                }
            }
            if written_locals.iter().any(|id| stored.contains_key(id)) {
                for id in &written_locals {
                    stored.shift_remove(id);
                }
            } else {
                stored.clear();
                return;
            }

            // 其它内存写可能改写槽值本身依赖的内存读。
            let keys: Vec<i32> = stored.keys().copied().collect();
            for key in keys {
                if Self::reads_memory(&stored[&key].value) {
                    stored.shift_remove(&key);
                }
            }
            return;
        }

        // 赋值会改写基址局部、槽值所依赖的局部/形参/结构体字段，或任意内存。
        let writes_memory = SemanticExpressionWalk::roots(statement)
            .iter()
            .any(|root| EvaluationEffects::writes_memory(root))
            || matches!(
                &statement.kind,
                SemanticStatementKind::Assign { target, .. }
                    if !matches!(
                        target.kind,
                        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                    )
            )
            || matches!(
                &statement.kind,
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                        && matches!(
                            target.kind,
                            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                        )
            );
        let written_local = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            },
            _ => None,
        };
        let written_param = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Parameter { index, .. } => Some(*index),
                _ => None,
            },
            _ => None,
        };
        let mut mutated_locals: Option<HashSet<i32>> = None;
        let mut mutated_params: Option<HashSet<i32>> = None;
        if let Some(wl) = written_local {
            stored.shift_remove(&wl);
            mutated_locals.get_or_insert_default().insert(wl);
        }
        if let Some(wp) = written_param {
            mutated_params.get_or_insert_default().insert(wp);
        }

        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Field { receiver, .. } = &target.kind
        {
            let mut root_expr: Option<Arc<SemanticExpression>> = receiver.clone();
            while let Some(current) = &root_expr {
                match &current.kind {
                    SemanticExpressionKind::Field {
                        receiver: Some(inner),
                        ..
                    } => {
                        root_expr = Some(inner.clone());
                    }
                    _ => break,
                }
            }
            match root_expr.as_ref().map(|e| &e.kind) {
                Some(SemanticExpressionKind::Local { id, .. }) => {
                    mutated_locals.get_or_insert_default().insert(*id);
                }
                Some(SemanticExpressionKind::Parameter { index, .. }) => {
                    mutated_params.get_or_insert_default().insert(*index);
                }
                _ => {}
            }
        }

        for node in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::AddressOf { target } = &node.kind {
                match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        stored.shift_remove(id);
                        mutated_locals.get_or_insert_default().insert(*id);
                    }
                    SemanticExpressionKind::Parameter { index, .. } => {
                        mutated_params.get_or_insert_default().insert(*index);
                    }
                    _ => {}
                }
            }
        }

        if !writes_memory && mutated_locals.is_none() && mutated_params.is_none() {
            return;
        }

        let keys: Vec<i32> = stored.keys().copied().collect();
        for key in keys {
            let value = stored[&key].value.clone();
            if writes_memory && Self::reads_memory(&value) {
                stored.shift_remove(&key);
                continue;
            }
            let value_arc = Arc::new(value);
            for node in SemanticExpressionWalk::all(Some(&value_arc)) {
                let hit = match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        mutated_locals.as_ref().is_some_and(|set| set.contains(id))
                    }
                    SemanticExpressionKind::Parameter { index, .. } => mutated_params
                        .as_ref()
                        .is_some_and(|set| set.contains(index)),
                    _ => false,
                };
                if hit {
                    stored.shift_remove(&key);
                    break;
                }
            }
        }
    }

    fn reads_memory(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Dereference { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("load."),
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                    matches!(node.ty, TypeConstraint::ManagedByRef { .. })
                }
                _ => false,
            })
    }

    fn bytes(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Float { width, .. } if *width > 0 => Some(width / 8),
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } if *width > 0 && width % 8 == 0 => {
                Some(width / 8)
            }
            TypeConstraint::Enum { underlying, .. } => Self::bytes(underlying),
            TypeConstraint::ManagedReference { .. } => Some(8),
            _ => None,
        }
    }
}
