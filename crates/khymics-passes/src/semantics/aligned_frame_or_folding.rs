//! Port of `Khymics.Decompiler/Semantics/AlignedFrameOrFolding.cs` (160 lines).
//!
//! clang 知道帧地址的低 4 位：取「帧地址 + 小常量」时它常用按位或代替加法。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

#[derive(Debug)]
pub struct AlignedFrameOrFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

const STACK_ALIGNMENT: i64 = 16;

pub struct AlignedFrameOrFolding;

impl AlignedFrameOrFolding {
    pub fn apply(method: SemanticMethod) -> AlignedFrameOrFoldingResult {
        let definitions = SemanticDefinitions::collect(&method);
        let (occurrences, address_only) = Self::address_uses(&method);
        let mut folded = 0;
        let mut result = method.clone();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let Some((target_id, or_expr)) = (match &statements[index].kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(value.kind, SemanticExpressionKind::Binary { .. }) =>
                    {
                        match (&target.kind, &value.kind) {
                            (
                                SemanticExpressionKind::Local { id, .. },
                                SemanticExpressionKind::Binary { operator, .. },
                            ) if operator.as_ref() == "|" => Some((*id, value.clone())),
                            _ => None,
                        }
                    }
                    _ => None,
                }) else {
                    continue;
                };
                if !address_only.contains(&target_id) {
                    continue;
                }
                let Some((constant, chosen)) = Self::split(&or_expr) else {
                    continue;
                };
                let SemanticExpressionKind::Local { id: chosen_id, .. } = &chosen.kind else {
                    continue;
                };
                if occurrences.get(chosen_id).copied().unwrap_or(0) != 1 {
                    continue;
                }
                let Some(selected) = definitions.get(chosen_id) else {
                    continue;
                };
                let Some(frame) = Self::frame_arm(selected) else {
                    continue;
                };
                if !Self::aligned(&frame, constant, &definitions) {
                    continue;
                }
                let new_value = match (&or_expr.kind, &frame) {
                    (
                        SemanticExpressionKind::Binary {
                            operator: _,
                            left,
                            right,
                        },
                        _,
                    ) => SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: Arc::from("+"),
                            left: if Arc::ptr_eq(left, &chosen) {
                                Arc::new(frame.clone())
                            } else {
                                left.clone()
                            },
                            right: if Arc::ptr_eq(right, &chosen) {
                                Arc::new(frame.clone())
                            } else {
                                right.clone()
                            },
                        },
                        or_expr.ty.clone(),
                        or_expr.evidence.clone(),
                    ),
                    _ => (*or_expr).clone(),
                };
                if let SemanticStatementKind::Assign { target, .. } = &statements[index].kind {
                    statements[index] = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Arc::new(new_value),
                        },
                        evidence: statements[index].evidence.clone(),
                    };
                    changed = true;
                    folded += 1;
                }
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

        if !rewritten.is_empty() {
            result = SemanticReachability::keep_reachable(&method, &rewritten);
        }

        let definitions_ref = &definitions;
        let folded_cell = std::cell::Cell::new(folded);
        result =
            SemanticExpressionMap::map_method(&result, &|expression: Arc<SemanticExpression>| {
                let SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } = &expression.kind
                else {
                    return expression;
                };
                if operator.as_ref() != "|" {
                    return expression;
                }
                let Some((constant, basis)) = split_binary(left, right) else {
                    return expression;
                };
                if !Self::aligned(&basis, constant, definitions_ref) {
                    return expression;
                }
                folded_cell.set(folded_cell.get() + 1);
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: left.clone(),
                        right: right.clone(),
                    },
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ))
            });

        folded = folded_cell.get();
        if folded == 0 {
            AlignedFrameOrFoldingResult { method, folded: 0 }
        } else {
            AlignedFrameOrFoldingResult {
                method: result,
                folded,
            }
        }
    }

    /// C# `Split(Binary or)`: 常数侧在左或右，给出 (constant, basis)。
    fn split(or_expr: &SemanticExpression) -> Option<(i64, Arc<SemanticExpression>)> {
        let SemanticExpressionKind::Binary { left, right, .. } = &or_expr.kind else {
            return None;
        };
        split_binary(left, right)
    }

    /// 基址相对入口 sp 的位移已知，常量只落在低 4 位、且和位移的低 4 位不相交：或就是加。
    fn aligned(
        basis: &SemanticExpression,
        constant: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        constant > 0
            && constant < STACK_ALIGNMENT
            && FramePointerAddressFolding::try_offset_from_lost_frame(basis, Some(definitions))
                .is_some_and(|offset| (offset & (STACK_ALIGNMENT - 1)) & constant == 0)
    }

    /// `select(c, 0, 帧地址)` / `select(c, 帧地址, 0)` 里帧地址那一臂。
    fn frame_arm(selected: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &selected.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        let (when_true, when_false) = (&arguments[1], &arguments[2]);
        if Self::is_null(when_true) {
            Some(when_false.clone())
        } else if Self::is_null(when_false) {
            Some(when_true.clone())
        } else {
            None
        }
    }

    fn is_null(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(0)
    }

    /// 每个局部出现了几次（赋值目标不算），以及哪些局部每次出现都是读写的基址。
    fn address_uses(method: &SemanticMethod) -> (HashMap<i32, i32>, HashSet<i32>) {
        let mut occurrences: HashMap<i32, i32> = HashMap::new();
        let mut as_address: HashMap<i32, i32> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let assigned_target_ptr = match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => Some(Arc::as_ptr(target)),
                _ => None,
            };
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && assigned_target_ptr != Some(Arc::as_ptr(&expression))
                {
                    *occurrences.entry(*id).or_default() += 1;
                }
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                    && name.starts_with("load.")
                    && name.as_ref() != "load.compound_part"
                    && let Some(SemanticExpressionKind::Local { id, .. }) =
                        arguments.first().map(|a| &a.kind)
                {
                    *as_address.entry(*id).or_default() += 1;
                }
            }
            if let SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } = &statement.kind
                && name.starts_with("store.")
                && let Some(SemanticExpressionKind::Local { id, .. }) =
                    Self::store_base(name, arguments).map(|e| &e.kind)
            {
                *as_address.entry(*id).or_default() += 1;
            }
        }

        let address_only = occurrences
            .iter()
            .filter(|(id, count)| {
                **count > 0 && as_address.get(id).copied().unwrap_or(0) == **count
            })
            .map(|(id, _)| *id)
            .collect();
        (occurrences, address_only)
    }

    /// 写的地址实参：`store.unknown(值, 基址[, 位移])`；`store.compound(值, 值, 基质[, 位移])` 等。
    fn store_base<'a>(
        store: &str,
        arguments: &'a [SemanticExpression],
    ) -> Option<&'a SemanticExpression> {
        if store == "store.compound" {
            match arguments.len() {
                4.. => Some(&arguments[2]),
                3 => {
                    if SemanticConstants::try_int64(&arguments[2]).is_some() {
                        Some(&arguments[1])
                    } else {
                        Some(&arguments[2])
                    }
                }
                2 => Some(&arguments[1]),
                _ => None,
            }
        } else if arguments.len() >= 2 {
            Some(&arguments[1])
        } else {
            None
        }
    }
}

fn split_binary(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
) -> Option<(i64, Arc<SemanticExpression>)> {
    if let Some(left_value) = SemanticConstants::try_int64(left) {
        Some((left_value, right.clone()))
    } else if let Some(right_value) = SemanticConstants::try_int64(right) {
        Some((right_value, left.clone()))
    } else {
        None
    }
}
