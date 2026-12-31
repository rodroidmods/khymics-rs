//! Port of `Khymics.Decompiler/Semantics/SpilledThisForwarding.cs` (129 lines).
//!
//! `SemanticDefinitions::deref` (Wave-0 foundation) takes
//! `&Arc<SemanticExpression>` + `&IndexMap<i32, Arc<SemanticExpression>>` and
//! returns `Arc<SemanticExpression>`; definitions here use that same map type.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticMethod,
    SemanticStatementKind, TypeConstraint,
};

use super::frame_address_slot_folding::FrameAddressSlotFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;

/// il2cpp 2021+ 的 `FinallyHelper` 按引用捕获局部：try 里用到 `this` 时，clang 把 this 放进帧上一格。
pub struct SpilledThisForwarding;

impl SpilledThisForwarding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        if method.is_static {
            return method;
        }

        // 单一定义局部：id -> 值
        let mut counts: HashMap<i32, usize> = HashMap::new();
        let mut single: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_default() += 1;
                single.insert(*id, value.clone());
            }
        }
        let definitions: IndexMap<i32, Arc<SemanticExpression>> = single
            .into_iter()
            .filter(|(id, _)| counts.get(id) == Some(&1))
            .collect();

        // 帧上每一格的写：位移 → 写进去的值（写两次就是 null）。
        let mut self_expr: Option<Arc<SemanticExpression>> = None;
        let mut cells: IndexMap<i64, Option<SemanticExpression>> = IndexMap::new();
        let mut ranges: Vec<(i64, i64, bool)> = Vec::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind else {
                continue;
            };
            for (value, at, width) in Self::cells(statement, &definitions) {
                if cells.contains_key(&at) {
                    cells.insert(at, None);
                } else {
                    cells.insert(at, Some(value.clone()));
                }
                ranges.push((at, at + width, width == 8));
                if let SemanticExpressionKind::Parameter { index: -1, .. } = &value.kind
                    && matches!(value.ty, TypeConstraint::ManagedReference { .. })
                {
                    self_expr = Some(Arc::new(value.clone()));
                }
            }
        }

        let Some(self_expr) = self_expr else {
            return method;
        };

        let mut slots: HashSet<i64> = HashSet::new();
        for (key, value) in cells.iter() {
            let key = *key;
            let is_self = matches!(
                value,
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Parameter { index: -1, .. },
                    ..
                })
            );
            if !is_self {
                continue;
            }
            let blocked = ranges.iter().any(|&(start, end, plain)| {
                if plain {
                    start != key && start < key + 8 && key < end
                } else {
                    start < key + 8 && key < end
                }
            });
            if !blocked {
                slots.insert(key);
            }
        }
        if slots.is_empty() {
            return method;
        }

        SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, access_width, ..
            } = &expression.kind
                && name.as_ref() == "load.unknown"
                && (*access_width == 8 || *access_width == 0)
                && let Some(from) = Self::loaded_from(&expression, &definitions, &cells)
                && slots.contains(&from)
            {
                return self_expr.clone();
            }
            expression
        })
    }

    /// 一次读落在帧上哪一格。
    fn loaded_from(
        load: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        cells: &IndexMap<i64, Option<SemanticExpression>>,
    ) -> Option<i64> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return None;
        };
        if arguments.len() != 1 && arguments.len() != 2 {
            return None;
        }
        let mut displacement: i64 = 0;
        if arguments.len() == 2 {
            displacement = SemanticConstants::try_int64(&arguments[1])?;
        }
        let basis = &arguments[0];
        if let Some(direct) = FrameAddressSlotFolding::frame_offset(basis, definitions, 0) {
            return Some(direct + displacement);
        }

        let inner = SemanticDefinitions::deref(&Arc::new(basis.clone()), definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &inner.kind
            && name.as_ref() == "load.unknown"
            && let Some(cell) = Self::loaded_from(&inner, definitions, cells)
            && let Some(Some(held)) = cells.get(&cell)
            && let Some(pointed) = FrameAddressSlotFolding::frame_offset(held, definitions, 0)
        {
            return Some(pointed + displacement);
        }
        None
    }

    fn cells(
        store: &khymics_core::ir::SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(SemanticExpression, i64, i64)> {
        let mut result = Vec::new();
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &store.kind
        else {
            return result;
        };
        let mut offset: i64 = 0;
        match name.as_ref() {
            "store.unknown" if arguments.len() >= 2 => {
                let rest = &arguments[2..];
                if rest.len() == 2 || rest.get(2).and_then(SemanticConstants::try_int64).is_some() {
                    if rest.len() != 2 {
                        offset = SemanticConstants::try_int64(&rest[2]).unwrap_or(0);
                    }
                    if let Some(at) =
                        FrameAddressSlotFolding::frame_offset(&arguments[1], definitions, 0)
                    {
                        result.push((
                            arguments[0].clone(),
                            at + offset,
                            if *access_width > 0 {
                                *access_width as i64
                            } else {
                                8
                            },
                        ));
                    }
                }
            }
            "store.compound" if arguments.len() >= 3 => {
                // [low, high, address, ..rest] 与 [whole, address, ..rest] 两形
                if arguments.len() >= 4 {
                    let rest = &arguments[3..];
                    if rest.len() == 3
                        || rest.get(3).and_then(SemanticConstants::try_int64).is_some()
                    {
                        if rest.len() != 3 {
                            offset = SemanticConstants::try_int64(&rest[3]).unwrap_or(0);
                        }
                        if let Some(at) =
                            FrameAddressSlotFolding::frame_offset(&arguments[2], definitions, 0)
                        {
                            let lane = if *access_width > 0 {
                                (*access_width / 2) as i64
                            } else {
                                8
                            };
                            result.push((arguments[0].clone(), at + offset, lane));
                            result.push((arguments[1].clone(), at + offset + lane, lane));
                        }
                    }
                }
                if result.is_empty() && arguments.len() >= 2 {
                    let rest = &arguments[2..];
                    if rest.len() == 2
                        || rest.get(2).and_then(SemanticConstants::try_int64).is_some()
                    {
                        if rest.len() != 2 {
                            offset = SemanticConstants::try_int64(&rest[2]).unwrap_or(0);
                        }
                        if let Some(at) =
                            FrameAddressSlotFolding::frame_offset(&arguments[1], definitions, 0)
                        {
                            result.push((
                                arguments[0].clone(),
                                at + offset,
                                if *access_width > 0 {
                                    *access_width as i64
                                } else {
                                    16
                                },
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
        result
    }
}
