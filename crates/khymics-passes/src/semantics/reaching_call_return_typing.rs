//! Port of `Khymics.Decompiler/Semantics/ReachingCallReturnTyping.cs`.
//!
//! NOTE(port): the `StoreIntrinsic` arm of `RetypeSharedForms` needs
//! `AsyncAwaitPlan.StoreDestination`, which F4 has not ported yet; that arm
//! is skipped (locals written through store intrinsics are retyped by the
//! field-write arm only).

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::access_path_facts;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::shared_generic_use_folding::SharedGenericUseFolding;

type ExprRef = Arc<SemanticExpression>;

/// 按可达定义给调用返回值与 sret 形参重新定型。
pub struct ReachingCallReturnTyping;

impl ReachingCallReturnTyping {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        // C#: `lookup as IMethodReturnTypeLookup` — in Rust the field lookup
        // trait carries `method_return_type` (default None), which is the
        // same dual-interface adapter surface.
        let Some(lookup) = lookup else {
            return method;
        };
        let method = Self::retype_shared_forms(method, lookup);
        let origins = Self::call_origins(&method, lookup);
        if origins.is_empty() {
            return method;
        }

        let context = method.method.declaring_type.clone();
        // `Fn` map closures below capture these by cell (see `fresh_local`).
        let offsets: RefCell<IndexMap<(String, String), Option<i64>>> =
            RefCell::new(IndexMap::new());
        let next_id = Cell::new(
            method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .flat_map(SemanticExpressionWalk::all_statement)
                .filter_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .max()
                .unwrap_or(-1)
                + 1,
        );
        let fresh: RefCell<IndexMap<SemanticExpression, SemanticExpression>> =
            RefCell::new(IndexMap::new());
        let changed = Cell::new(false);
        let mut blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();

        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut index = 0usize;
            while index < statements.len() {
                let statement = statements[index].clone();
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    let origin = Self::origin(value, &method, block, index);
                    let value_arc = value.clone();
                    let mapped =
                        SemanticExpressionMap::map(value_arc.clone(), &|expression: ExprRef| {
                            if matches!(expression.kind, SemanticExpressionKind::Local { .. }) {
                                match Self::fresh_local(
                                    &Self::origin(&expression, &method, block, index),
                                    &origins,
                                    &fresh,
                                    &next_id,
                                    &changed,
                                ) {
                                    Some(local) => local,
                                    None => Self::rewrite_field(
                                        &expression,
                                        lookup,
                                        &context,
                                        &offsets,
                                        &changed,
                                    ),
                                }
                            } else {
                                Self::rewrite_field(
                                    &expression,
                                    lookup,
                                    &context,
                                    &offsets,
                                    &changed,
                                )
                            }
                        });
                    // 左值是这次赋值的定义，不能按到达定义改掉；返回值落进新局部、原局部保留拷贝。
                    if matches!(value.kind, SemanticExpressionKind::Call { .. })
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && Self::fresh_local(&origin, &origins, &fresh, &next_id, &changed)
                            .is_some()
                    {
                        let replaced =
                            Self::fresh_local(&origin, &origins, &fresh, &next_id, &changed)
                                .unwrap();
                        statements[index] = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: replaced.clone(),
                                value: mapped,
                            },
                            evidence: statement.evidence.clone(),
                        };
                        statements.insert(
                            index + 1,
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: replaced,
                                },
                                evidence: statement.evidence.clone(),
                            },
                        );
                        index += 2;
                        continue;
                    }
                    statements[index] = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: mapped,
                        },
                        evidence: statement.evidence.clone(),
                    };
                    index += 1;
                    continue;
                }
                let mapped =
                    SemanticExpressionMap::map_statement(&statement, &|expression: ExprRef| {
                        if matches!(expression.kind, SemanticExpressionKind::Local { .. }) {
                            match Self::fresh_local(
                                &Self::origin(&expression, &method, block, index),
                                &origins,
                                &fresh,
                                &next_id,
                                &changed,
                            ) {
                                Some(local) => local,
                                None => Self::rewrite_field(
                                    &expression,
                                    lookup,
                                    &context,
                                    &offsets,
                                    &changed,
                                ),
                            }
                        } else {
                            Self::rewrite_field(&expression, lookup, &context, &offsets, &changed)
                        }
                    });
                statements[index] = mapped;
                index += 1;
            }
            blocks.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }

        if !changed.get() {
            return method;
        }
        SemanticReachability::keep_reachable(&method, &blocks)
    }

    fn rewrite_field(
        expression: &ExprRef,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        offsets: &RefCell<IndexMap<(String, String), Option<i64>>>,
        changed: &Cell<bool>,
    ) -> ExprRef {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        let SemanticExpressionKind::Local { .. } = &receiver.kind else {
            return expression.clone();
        };
        let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
            return expression.clone();
        };
        if access_path_facts::same_type(Some(&key.declaring_type), Some(owner)) {
            return expression.clone();
        }
        let Some(bytes) = Self::field_offset(lookup, key, context, offsets) else {
            return expression.clone();
        };
        let Some(binding) = lookup.find_instance_field(owner, bytes, Some(context)) else {
            return expression.clone();
        };
        if binding.key.name == key.name
            && access_path_facts::same_type(
                Some(&binding.key.declaring_type),
                Some(&key.declaring_type),
            )
        {
            return expression.clone();
        }
        changed.set(true);
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: binding.key,
                receiver: Some(receiver.clone()),
                is_static: false,
            },
            ty: binding.ty,
            evidence: expression.evidence.clone(),
        })
    }

    fn fresh_local(
        origin: &ExprRef,
        origins: &IndexMap<SemanticExpression, TypeConstraint>,
        fresh: &RefCell<IndexMap<SemanticExpression, SemanticExpression>>,
        next_id: &Cell<i32>,
        changed: &Cell<bool>,
    ) -> Option<ExprRef> {
        if !matches!(origin.kind, SemanticExpressionKind::Call { .. }) {
            return None;
        }
        let ty = origins.get(&**origin)?;
        let mut fresh = fresh.borrow_mut();
        let local = fresh.entry((**origin).clone()).or_insert_with(|| {
            let expr =
                SemanticExpression::local(next_id.get(), None, ty.clone(), origin.evidence.clone());
            next_id.set(next_id.get() + 1);
            expr
        });
        changed.set(true);
        Some(Arc::new(local.clone()))
    }

    /// 只由一次调用定义的局部还是共享形时，局部跟着换成实例型。
    fn retype_shared_forms(
        method: SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
    ) -> SemanticMethod {
        let mut definitions: IndexMap<i32, i32> = IndexMap::new();
        let mut candidates: IndexMap<i32, TypeConstraint> = IndexMap::new();
        let mut partially_written: IndexSet<i32> = IndexSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            // 还有别的写（字段写）：这一格被栈着色借给了别的值，不能整颗换型。
            // NOTE(port): the StoreIntrinsic arm needs AsyncAwaitPlan.StoreDestination (F4).
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } = &target.kind
                && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            {
                partially_written.insert(*id);
            }
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                continue;
            };
            *definitions.entry(*target_id).or_insert(0) += 1;
            let TypeConstraint::ManagedValue { ty: local_type, .. } = &target.ty else {
                continue;
            };
            let SemanticExpressionKind::Call {
                method: Some(key), ..
            } = &value.kind
            else {
                continue;
            };
            let Some(TypeConstraint::ManagedValue { ty: returned, .. }) =
                lookup.method_return_type(key)
            else {
                continue;
            };
            if TypeKey::same_definition(&returned, local_type)
                && !access_path_facts::same_type(Some(&returned), Some(local_type))
                && !SharedGenericUseFolding::is_erased_result(&TypeConstraint::ManagedValue {
                    ty: returned.clone(),
                    evidence: value.evidence.clone(),
                })
            {
                candidates.insert(
                    *target_id,
                    TypeConstraint::ManagedValue {
                        ty: returned,
                        evidence: value.evidence.clone(),
                    },
                );
            }
        }
        let chosen: IndexMap<i32, TypeConstraint> = candidates
            .into_iter()
            .filter(|(id, _)| {
                definitions.get(id).copied() == Some(1) && !partially_written.contains(id)
            })
            .collect();
        if chosen.is_empty() {
            return method;
        }
        SemanticExpressionMap::map_method(&method, &|expression: ExprRef| {
            if let SemanticExpressionKind::Local {
                id,
                preferred_name,
                ssa_identity: _,
            } = &expression.kind
                && let Some(ty) = chosen.get(id)
            {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: *id,
                        preferred_name: preferred_name.clone(),
                        ssa_identity: 0,
                    },
                    ty: ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            } else {
                expression
            }
        })
    }

    fn call_origins(
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
    ) -> IndexMap<SemanticExpression, TypeConstraint> {
        let mut origins: IndexMap<SemanticExpression, TypeConstraint> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { .. } = &target.kind else {
                continue;
            };
            let TypeConstraint::ManagedValue { ty: local_type, .. } = &target.ty else {
                continue;
            };
            let SemanticExpressionKind::Call {
                method: Some(key), ..
            } = &value.kind
            else {
                continue;
            };
            let Some(TypeConstraint::ManagedValue { ty: returned, .. }) =
                lookup.method_return_type(key)
            else {
                continue;
            };
            if access_path_facts::same_type(Some(&returned), Some(local_type)) {
                continue;
            }
            origins.insert(
                (**value).clone(),
                TypeConstraint::ManagedValue {
                    ty: returned,
                    evidence: value.evidence.clone(),
                },
            );
        }
        origins
    }

    fn origin(
        expression: &ExprRef,
        method: &SemanticMethod,
        block: &SemanticBlock,
        statement_index: usize,
    ) -> ExprRef {
        if matches!(expression.kind, SemanticExpressionKind::Local { .. }) {
            SemanticDefinitions::reaching(expression, method, block, statement_index, None)
        } else {
            expression.clone()
        }
    }

    fn field_offset(
        lookup: &dyn IInstanceFieldLookup,
        key: &FieldKey,
        context: &TypeKey,
        cache: &RefCell<IndexMap<(String, String), Option<i64>>>,
    ) -> Option<i64> {
        let id = (key.declaring_type.full_name(), key.name.to_string());
        if let Some(cached) = cache.borrow().get(&id) {
            return *cached;
        }
        let mut found: Option<i64> = None;
        for offset in 0..=512i64 {
            let Some(binding) =
                lookup.find_instance_field(&key.declaring_type, offset, Some(context))
            else {
                continue;
            };
            if binding.key.name != key.name {
                continue;
            }
            if found.is_some() {
                found = None;
                break;
            }
            found = Some(offset);
        }
        cache.borrow_mut().insert(id, found);
        found
    }
}
