//! Port of `Khymics.Decompiler/Semantics/LaneReversalFolding.cs`.
//!
//! `rev64 vd.2s, vn.2s`（`.4s` 同）在每个 64 位半边里对调 32 位 lane：读结果的第 k 条就是读源的第 k^1 条。
//! clang 把 `a.p = b.q; a.q = b.p` 并成 `ldr d0; rev64; str d0`，把 `new Vector2(v.y, v.x)` 放进逐 lane 运算都是这个形状。
//! 读 lane 的那一刻源可能已经被改写，所以只看单赋值的结果和单赋值的源；源是一次比字段宽的读时，第 k 条就是那次读的第 k 个相邻字段，在读的位置拍下来。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::wide_access_evidence::WideAccessEvidence;

const LANE_BYTES: i32 = 4;

pub struct LaneReversalFolding;

impl LaneReversalFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let mut reversals: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (id, value) in definitions.iter() {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
                && name.as_ref() == "arm64.rev64"
                && !arguments.is_empty()
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. })
                && {
                    let SemanticExpressionKind::Local { id: source_id, .. } = &arguments[0].kind
                    else {
                        unreachable!()
                    };
                    definitions.contains_key(source_id)
                }
            {
                reversals.insert(*id, Arc::new(arguments[0].clone()));
            }
        }
        if reversals.is_empty() {
            return method;
        }

        let next_id = Cell::new(
            method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .flat_map(SemanticExpressionWalk::all_statement)
                .filter_map(|expr| match &expr.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .max()
                .unwrap_or(0)
                + 1,
        );
        let snapshots: RefCell<HashMap<(i32, i32), Arc<SemanticExpression>>> =
            RefCell::new(HashMap::new());
        let inserted: RefCell<HashMap<i32, Vec<SemanticStatement>>> = RefCell::new(HashMap::new());

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut changed = false;
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| {
                    let next = SemanticExpressionMap::map_statement(statement, &|node| {
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &node.kind
                            && name.as_ref() == "load.compound_part"
                            && arguments.len() == 2
                            && let SemanticExpressionKind::Local {
                                id: reversed_id, ..
                            } = &arguments[0].kind
                            && matches!(&arguments[1].kind, SemanticExpressionKind::Constant { .. })
                            && reversals.get(reversed_id).cloned().is_some()
                            && let Some(at) = SemanticConstants::try_int64(&arguments[1])
                        {
                            let source = reversals.get(reversed_id).cloned().unwrap();
                            return Self::lane(
                                &source,
                                at as i32 ^ 1,
                                &node,
                                &definitions,
                                lookup,
                                &snapshots,
                                &inserted,
                                &next_id,
                            );
                        }
                        node
                    });
                    if !Arc::ptr_eq(&Arc::new(next.clone()), &Arc::new(statement.clone())) {
                        // 结构比较近似 C# 的 ReferenceEquals（map_statement 总是新建语句）。
                        if next != *statement {
                            changed = true;
                        }
                    }
                    next
                })
                .collect();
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
        if rewritten.is_empty() {
            return method;
        }

        let mut reads: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            let current = rewritten.get(&block.id).unwrap_or(block);
            for statement in current.statements.iter() {
                let value = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
                            Some(value.clone())
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let nodes = match &value {
                    Some(value) => SemanticExpressionWalk::all(Some(value)),
                    None => SemanticExpressionWalk::all_statement(statement),
                };
                for node in nodes {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        reads.insert(*id);
                    }
                }
            }
        }

        for block in &method.blocks {
            let current = rewritten.get(&block.id).unwrap_or(block);
            let mut builder: Vec<SemanticStatement> = Vec::new();
            for statement in current.statements.iter() {
                // 对调的结果都按 lane 读走了：这句没用了。
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && reversals.contains_key(id)
                    && !reads.contains(id)
                {
                    continue;
                }
                builder.push(statement.clone());
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(after) = inserted.borrow().get(id)
                {
                    builder.extend(after.iter().cloned());
                }
            }
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(builder),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        SemanticReachability::keep_reachable(&method, &rewritten)
    }

    fn lane(
        source: &Arc<SemanticExpression>,
        lane_index: i32,
        original: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        snapshots: &RefCell<HashMap<(i32, i32), Arc<SemanticExpression>>>,
        inserted: &RefCell<HashMap<i32, Vec<SemanticStatement>>>,
        next_id: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let source_id = match &source.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return original.clone(),
        };
        let plain = {
            let mut kind = original.kind.clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut kind {
                let mut args = arguments.to_vec();
                args[0] = (**source).clone();
                args[1] = SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(lane_index as i64),
                        written_to_register: false,
                    },
                    ty: arguments[1].ty.clone(),
                    evidence: original.evidence.clone(),
                };
                *arguments = Arc::from(args);
            }
            Arc::new(SemanticExpression {
                kind,
                ty: original.ty.clone(),
                evidence: original.evidence.clone(),
            })
        };
        let Some(field_expr) = definitions.get(&source_id).cloned() else {
            return plain;
        };
        let SemanticExpressionKind::Field {
            key: field_key,
            receiver: Some(receiver),
            is_static: false,
        } = &field_expr.kind
        else {
            return plain;
        };
        let Some((read_width, read_offset)) = WideAccessEvidence::read(&field_expr.evidence) else {
            return plain;
        };
        if LANE_BYTES * lane_index >= read_width
            || !matches!(
                &field_expr.ty,
                TypeConstraint::Integer { width: 32, .. } | TypeConstraint::Float { width: 32, .. }
            )
        {
            return plain;
        }
        if lane_index == 0 {
            return source.clone();
        }
        if let Some(known) = snapshots.borrow().get(&(source_id, lane_index)).cloned() {
            return known;
        }
        let owner = match &receiver.ty {
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => reference.clone(),
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            _ => field_key.declaring_type.clone(),
        };
        let Some(member) = lookup.and_then(|l| {
            l.find_instance_field(
                &owner,
                read_offset + LANE_BYTES as i64 * lane_index as i64,
                Some(&field_key.declaring_type),
            )
        }) else {
            return plain;
        };
        if !matches!(
            &member.ty,
            TypeConstraint::Integer { width: 32, .. } | TypeConstraint::Float { width: 32, .. }
        ) {
            return plain;
        }
        let snapshot = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: next_id.get(),
                preferred_name: None,
                ssa_identity: 0,
            },
            ty: member.ty.clone(),
            evidence: original.evidence.clone(),
        });
        next_id.set(next_id.get() + 1);
        snapshots
            .borrow_mut()
            .insert((source_id, lane_index), snapshot.clone());
        inserted
            .borrow_mut()
            .entry(source_id)
            .or_default()
            .push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: snapshot.clone(),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: member.key.clone(),
                            receiver: Some(receiver.clone()),
                            is_static: false,
                        },
                        ty: member.ty.clone(),
                        evidence: original.evidence.clone(),
                    }),
                },
                evidence: original.evidence.clone(),
            });
        snapshot
    }
}
