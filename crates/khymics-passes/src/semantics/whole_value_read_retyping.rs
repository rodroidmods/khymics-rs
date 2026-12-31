//! Port of `Khymics.Decompiler/Semantics/WholeValueReadRetyping.cs`.
//!
//! q / d 寄存器整颗读一个值类型元素 / 字段（`ldr q2, [x10, x8, lsl #4]`，x10 = arr + 32）：降层时地址还认不出是元素，
//! 承接它的局部按寄存器定成 f128；迟到的 `LateReceiverTyping` 才把这次读收成元素读，局部仍是 f128。
//! 局部的每次赋值都是同一个值类型 T 的元素 / 字段读（或已定成 T 的局部的拷贝）、寄存器宽正好是 T 的体积时，它装的就是那颗值：
//! f64 / f128 的出现改成 T。只读了一部分、体积量不出、或有一次赋值是别的值时不动。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk,
    SemanticMethod, SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::IInstanceFieldLookup;

/// C# `record WholeValueReadRetypingResult(SemanticMethod Method, int Retyped)`.
#[derive(Debug)]
pub struct WholeValueReadRetypingResult {
    pub method: SemanticMethod,
    pub retyped: i32,
}

pub struct WholeValueReadRetyping;

impl WholeValueReadRetyping {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> WholeValueReadRetypingResult {
        let Some(lookup) = lookup else {
            return WholeValueReadRetypingResult { method, retyped: 0 };
        };
        let context = method.method.declaring_type.clone();

        let mut has_high_lane_read: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expr.kind
                        && name.as_ref() == "load.compound_part"
                        && arguments.len() == 2
                        && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                        && SemanticConstants::try_int64(&arguments[1]).is_some_and(|idx| idx >= 1)
                    {
                        has_high_lane_read.insert(*id);
                    }
                }
            }
        }

        struct Assignment {
            target_id: i32,
            width_bits: i32,
            value: Arc<SemanticExpression>,
        }
        let mut assignments: Vec<Assignment> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                let width_bits = match &target.ty {
                    TypeConstraint::Float {
                        width: 64 | 128, ..
                    } => match &target.ty {
                        TypeConstraint::Float { width, .. } => *width,
                        _ => unreachable!(),
                    },
                    TypeConstraint::Float { width: 32, .. } if has_high_lane_read.contains(id) => {
                        32
                    }
                    _ => continue,
                };
                assignments.push(Assignment {
                    target_id: *id,
                    width_bits,
                    value: value.clone(),
                });
            }
        }
        if assignments.is_empty() {
            return WholeValueReadRetypingResult { method, retyped: 0 };
        }

        // 拷贝链上的局部要等源头定下来：按轮推到不动点。一个局部只要有一次赋值认不出（或和别的赋值不是同一个类型）就不定。
        let mut types: HashMap<i32, TypeConstraint> = HashMap::new();
        for _round in 0..4 {
            let mut found: HashMap<i32, Option<TypeConstraint>> = HashMap::new();
            for assign in &assignments {
                let value_type = Self::whole_read(
                    &assign.value,
                    assign.width_bits,
                    has_high_lane_read.contains(&assign.target_id),
                    &types,
                    lookup,
                    &context,
                );
                match found.entry(assign.target_id) {
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        // 与既有结论合并：不一致或任一为 None 则不定。
                        let merged = match (entry.get(), &value_type) {
                            (Some(known), Some(new_type))
                                if TypeConstraintShape::same(Some(known), Some(new_type)) =>
                            {
                                Some(known.clone())
                            }
                            _ => None,
                        };
                        *entry.get_mut() = merged;
                    }
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        slot.insert(value_type.clone());
                    }
                }
            }
            let settled: HashMap<i32, TypeConstraint> = found
                .into_iter()
                .filter_map(|(id, ty)| ty.map(|ty| (id, ty)))
                .collect();
            let stable = settled.len() == types.len()
                && settled.iter().all(|(id, ty)| {
                    types
                        .get(id)
                        .is_some_and(|known| TypeConstraintShape::same(Some(known), Some(ty)))
                });
            types = settled;
            if stable {
                break;
            }
        }

        if types.is_empty() {
            return WholeValueReadRetypingResult { method, retyped: 0 };
        }

        // NOTE(port): C# `SemanticExpressionRewrite.Statement` — Rust core has
        // `SemanticExpressionMap::map_statement` with the same whole-statement
        // read-rewrite role (targets included via map_statement).
        let retyped = std::cell::Cell::new(0i32);
        let blocks: Vec<_> = method
            .blocks
            .iter()
            .map(|block| {
                let statements: Vec<_> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        SemanticExpressionMap::map_statement(statement, &|expression| {
                            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                                && matches!(
                                    &expression.ty,
                                    TypeConstraint::Float {
                                        width: 32 | 64 | 128,
                                        ..
                                    }
                                )
                                && let Some(ty) = types.get(id)
                            {
                                retyped.set(retyped.get() + 1);
                                return Arc::new(SemanticExpression {
                                    kind: expression.kind.clone(),
                                    ty: ty.clone(),
                                    evidence: expression.evidence.clone(),
                                });
                            }
                            expression
                        })
                    })
                    .collect();
                khymics_core::ir::SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        if retyped.get() == 0 {
            WholeValueReadRetypingResult { method, retyped: 0 }
        } else {
            WholeValueReadRetypingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                retyped: retyped.get(),
            }
        }
    }

    /// 一次赋值的值是不是一颗体积正好 `bits` 位（或有高 lane 读的 8/16 字节值类型）的值类型（元素 / 字段读，或已定型局部的拷贝）。
    fn whole_read(
        value: &Arc<SemanticExpression>,
        bits: i32,
        has_high_lane_read: bool,
        types: &HashMap<i32, TypeConstraint>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<TypeConstraint> {
        if let SemanticExpressionKind::Local { id, .. } = &value.kind
            && let Some(copied) = types.get(id)
        {
            return Some(copied.clone());
        }
        if !matches!(
            &value.kind,
            SemanticExpressionKind::ArrayElement { .. } | SemanticExpressionKind::Field { .. }
        ) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: key, .. } = &value.ty else {
            return None;
        };
        let size = lookup.unboxed_instance_size(key, Some(context))?;
        if size * 8 == bits || (bits == 32 && has_high_lane_read && matches!(size, 8 | 16)) {
            Some(value.ty.clone())
        } else {
            None
        }
    }
}
