//! Port of `Khymics.Decompiler/Semantics/AccessPaths/FrameSlotPromotion.Rewrite.cs`.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::AccessPathFolding;
use super::frame_slot_promotion::FrameSlotPromotion;
use super::frame_slot_promotion_plan::{DeadBytes, Slot};
use super::frame_slot_promotion_scan::{PairToken, WideStore};
use super::linear_address::AddressEvaluator;
use super::semantic_resolvers::IInstanceFieldLookup;

impl FrameSlotPromotion {
    /// 提升后的读换成局部；同宽写换成赋值；能按槽铺满的清零写拆成每槽一次清零。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rewrite(
        statement: &SemanticStatement,
        bases: &HashSet<i32>,
        base_offsets: &IndexMap<i32, i64>,
        evaluator: &mut AddressEvaluator,
        slots: &IndexMap<(i32, i64), Slot>,
        locals: &IndexMap<(i32, i64), Arc<SemanticExpression>>,
        tokens: &IndexMap<i32, PairToken>,
        lanes: &IndexMap<(i32, i64), Arc<SemanticExpression>>,
        dead: &DeadBytes,
        count: &mut i32,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Vec<SemanticStatement> {
        let is_pair_token_assign = matches!(
            &statement.kind,
            SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if tokens.contains_key(id))
        );
        // NOTE(port): map_statement 要 Fn，计数器用 Cell。
        let count_cell = std::cell::Cell::new(*count);
        let evaluator_cell = std::cell::RefCell::new(evaluator);
        let rewritten = SemanticExpressionMap::map_statement(statement, &|expression| {
            if let SemanticExpressionKind::Call {
                method,
                receiver,
                arguments,
                parameter_types,
                ..
            } = &expression.kind
                && (!parameter_types.is_empty() || method.is_some())
            {
                let mut new_receiver = receiver.clone();
                let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                let mut changed = false;
                if let Some(self_slot) = Self::receiver_slot(
                    &expression,
                    bases,
                    base_offsets,
                    &mut **evaluator_cell.borrow_mut(),
                ) && let Some(promoted_self) = locals.get(&(self_slot.0, self_slot.1))
                {
                    new_receiver = Some(promoted_self.clone());
                    changed = true;
                }
                if !parameter_types.is_empty() {
                    for index in 0..arguments.len() {
                        if let Some(by_ref) = Self::by_ref_slot(
                            &expression,
                            index,
                            bases,
                            base_offsets,
                            &mut **evaluator_cell.borrow_mut(),
                            lookup,
                            context,
                        ) && let Some(promoted) = locals.get(&(by_ref.0, by_ref.1))
                        {
                            new_arguments[index] = (**promoted).clone();
                            changed = true;
                        }
                    }
                }
                if changed {
                    count_cell.set(count_cell.get() + 1);
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::Call {
                        receiver: r,
                        arguments: a,
                        ..
                    } = &mut kind
                    {
                        *r = new_receiver;
                        *a = Arc::from(new_arguments);
                    }
                    return Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
            }

            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
                && (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
                && !(name.as_ref() == "load.compound" && is_pair_token_assign)
                && let Some(key) = AccessPathFolding::load_slot(
                    &expression,
                    &mut **evaluator_cell.borrow_mut(),
                    bases,
                    base_offsets,
                )
                && let Some(slot) = slots.get(&key)
                && Self::load_width(&expression) == Some(slot.width)
                && let Some(local) = locals.get(&key)
            {
                count_cell.set(count_cell.get() + 1);
                return local.clone();
            }

            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && let SemanticExpressionKind::Local { id: part, .. } = &arguments[0].kind
                && let Some(k) = AccessPathFacts::try_integer(&arguments[1])
                && let Some(lane_local) = lanes.get(&(*part, k))
            {
                count_cell.set(count_cell.get() + 1);
                return lane_local.clone();
            }

            expression
        });
        *count = count_cell.get();
        let evaluator = evaluator_cell.into_inner();

        // 成对读：已提升的 lane 在读点上从槽局部抄出；还有没提升的 lane 时令牌照读内存。
        if let SemanticStatementKind::Assign { target, .. } = &rewritten.kind
            && let SemanticExpressionKind::Local { id: token, .. } = &target.kind
            && let Some(pair) = tokens.get(token)
        {
            let mut copied = 0;
            let mut out = Vec::new();
            for (lane, _) in &pair.lanes {
                if let Some(lane_local) = lanes.get(&(*token, *lane)) {
                    copied += 1;
                    out.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: lane_local.clone(),
                            value: locals
                                [&(pair.base, pair.offset + lane * pair.lane_width as i64)]
                                .clone(),
                        },
                        evidence: rewritten.evidence.clone(),
                    });
                }
            }
            if copied < pair.lanes.len() as i32 {
                out.push(rewritten);
            }
            return out;
        }

        // 宽写按 lane 拆：提升了的 lane 写成赋值，没提升的 lane 仍按自己的宽度写内存。
        if let SemanticStatementKind::StoreIntrinsic { name, .. } = &rewritten.kind
            && name.as_ref() == "store.compound"
            && let Some(wide) =
                Self::compound_store(&rewritten, bases, base_offsets, &mut *evaluator)
            && wide.lane_width > 0
            && (0..wide.values.len())
                .any(|lane| Self::promoted(&wide, lane, slots, locals).is_some())
        {
            *count += 1;
            let mut out = Vec::new();
            for lane in 0..wide.values.len() {
                let lane_value = wide.values[lane].clone();
                let lane_zero = AccessPathFacts::try_integer(&lane_value) == Some(0);
                if let Some(lane_key) = Self::promoted(&wide, lane, slots, locals) {
                    out.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: locals[&lane_key].clone(),
                            value: if lane_zero {
                                Self::zero(&slots[&lane_key].ty, lane_value.evidence.clone())
                            } else {
                                lane_value.clone()
                            },
                        },
                        evidence: rewritten.evidence.clone(),
                    });
                    continue;
                }
                let SemanticStatementKind::StoreIntrinsic {
                    arguments: cargs, ..
                } = &rewritten.kind
                else {
                    unreachable!()
                };
                let displacement = Self::lane_displacement(&rewritten, &wide, lane as i32);
                let mut new_args = vec![
                    (*lane_value).clone(),
                    cargs[wide.values.len()].clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: khymics_core::ir::ConstValue::I64(displacement),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Signed,
                            evidence: rewritten.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: rewritten.evidence.clone(),
                    },
                ];
                let _ = &mut new_args;
                out.push(SemanticStatement {
                    kind: SemanticStatementKind::StoreIntrinsic {
                        name: Arc::from("store.unknown"),
                        arguments: Arc::from(new_args),
                        access_width: wide.lane_width,
                        value_count: 1,
                        zero_from: 0,
                    },
                    evidence: rewritten.evidence.clone(),
                });
            }
            return out;
        }

        if !matches!(&rewritten.kind, SemanticStatementKind::StoreIntrinsic { name, .. } if name.as_ref() == "store.unknown")
            || Self::store_slot(&rewritten, bases, base_offsets, &mut *evaluator).is_none()
        {
            return vec![rewritten];
        }
        let (value, target) =
            Self::store_slot(&rewritten, bases, base_offsets, &mut *evaluator).unwrap();
        let zero = AccessPathFacts::try_integer(&value) == Some(0);
        if let Some(exact) = slots.get(&target)
            && Self::store_width(&rewritten, &value) == Some(exact.width)
        {
            *count += 1;
            return vec![SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: locals[&target].clone(),
                    value: if zero {
                        Self::zero(&exact.ty, value.evidence.clone())
                    } else {
                        value.clone()
                    },
                },
                evidence: rewritten.evidence.clone(),
            }];
        }
        if zero
            && let Some(width) = Self::store_width(&rewritten, &value)
            && let Some(tiles) = Self::tile(slots, target.0, target.1, width, dead)
            && !tiles.is_empty()
        {
            *count += 1;
            return tiles
                .iter()
                .map(|tile| SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: locals[tile].clone(),
                        value: Self::zero(&slots[tile].ty, value.evidence.clone()),
                    },
                    evidence: rewritten.evidence.clone(),
                })
                .collect();
        }
        vec![rewritten]
    }

    fn promoted(
        wide: &WideStore,
        lane: usize,
        slots: &IndexMap<(i32, i64), Slot>,
        _locals: &IndexMap<(i32, i64), Arc<SemanticExpression>>,
    ) -> Option<(i32, i64)> {
        let key = (
            wide.base,
            wide.offset + lane as i64 * wide.lane_width as i64,
        );
        slots
            .get(&key)
            .filter(|slot| slot.width == wide.lane_width)
            .map(|_| key)
    }

    /// lane 的位移相对 compound 写自己的基址实参（不是帧基址）：原位移 + k·w。
    fn lane_displacement(compound: &SemanticStatement, wide: &WideStore, lane: i32) -> i64 {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &compound.kind else {
            return lane as i64 * wide.lane_width as i64;
        };
        let displacement = if arguments.len() > wide.values.len() + 1 {
            AccessPathFacts::try_integer(&arguments[arguments.len() - 1]).unwrap_or(0)
        } else {
            0
        };
        displacement + lane as i64 * wide.lane_width as i64
    }
}
