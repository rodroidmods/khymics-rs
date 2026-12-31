//! Port of `Khymics.Decompiler/Semantics/SimdExtLaneFolding.cs`.
//!
//! `ext v1.16b, v0.16b, v0.16b, #8` 把 q 寄存器的两半对调再写出去：clang 把相邻字段合成一次 `ldr q0`、目的端的顺序和来源相反时这样写
//! （KNC.AdsMax.Init：`mRvId = max.RewardedAdUnitId; mInterstitialId = max.InterstitialAdUnitId` 是一次 `ldr q0; ext; stp q0, q1`）。
//! 对调之后的值只被写出去时，每次写拆成两路 8 字节，各写原值的一路。写成 `load.compound_part` 之后，宽读切分和相邻字段那几趟都认得。
//! 别的用法（参与运算、当实参）不动。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::access_path_folding::AccessPathFolding;
use super::semantic_constants::SemanticConstants;

pub struct SimdExtLaneFolding;

impl SimdExtLaneFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let mut swaps: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                    continue;
                };
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                else {
                    continue;
                };
                if name.as_ref() != "arm64.ext" || arguments.len() != 3 {
                    continue;
                }
                let (
                    SemanticExpressionKind::Local { id: low_id, .. },
                    SemanticExpressionKind::Local { id: high_id, .. },
                ) = (&arguments[0].kind, &arguments[1].kind)
                else {
                    continue;
                };
                if low_id == high_id && SemanticConstants::try_int64(&arguments[2]) == Some(8) {
                    swaps.insert(*target_id, Arc::new(arguments[0].clone()));
                }
            }
        }
        if swaps.is_empty() {
            return method;
        }

        // 每次使用都得是一路写。
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let lanes: Vec<Arc<SemanticExpression>> =
                    if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                        && let Some((values, _, _, width)) = Self::lanes_of(statement)
                        && width == 16
                    {
                        values
                            .iter()
                            .filter(|v| matches!(&v.kind, SemanticExpressionKind::Local { .. }))
                            .map(|v| Arc::new(v.clone()))
                            .collect()
                    } else {
                        Vec::new()
                    };
                for local in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                        continue;
                    };
                    let is_target = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if Arc::ptr_eq(target, &local));
                    let in_lanes = lanes.iter().any(|lane| Arc::ptr_eq(lane, &local));
                    if swaps.contains_key(id) && !in_lanes && !is_target {
                        swaps.remove(id);
                    }
                }
            }
        }
        if swaps.is_empty() {
            return method;
        }

        let blocks = method
            .blocks
            .iter()
            .map(|block| {
                let mut statements: Vec<SemanticStatement> = Vec::new();
                for statement in block.statements.iter() {
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && swaps.contains_key(id)
                    {
                        continue;
                    }
                    if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                        && let Some((values, address, displacement, width)) = Self::lanes_of(statement)
                        && values.iter().any(|v| {
                            matches!(&v.kind, SemanticExpressionKind::Local { id, .. } if swaps.contains_key(id))
                        })
                    {
                        for (lane, lane_value) in values.iter().enumerate() {
                            let at = displacement + lane as i64 * width as i64;
                            let original = match &lane_value.kind {
                                SemanticExpressionKind::Local { id, .. } => swaps.get(id),
                                _ => None,
                            };
                            if let Some(original) = original {
                                statements.push(Self::store(
                                    Self::part(original, 1, &statement.evidence),
                                    &address,
                                    at,
                                    8,
                                    &statement.evidence,
                                ));
                                statements.push(Self::store(
                                    Self::part(original, 0, &statement.evidence),
                                    &address,
                                    at + 8,
                                    8,
                                    &statement.evidence,
                                ));
                            } else {
                                statements.push(Self::store(
                                    Arc::new(lane_value.clone()),
                                    &address,
                                    at,
                                    width,
                                    &statement.evidence,
                                ));
                            }
                        }
                        continue;
                    }
                    statements.push(statement.clone());
                }
                khymics_core::ir::SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        AccessPathFolding::with_blocks(&method, blocks)
    }

    fn lanes_of(
        statement: &SemanticStatement,
    ) -> Option<(Vec<SemanticExpression>, Arc<SemanticExpression>, i64, i32)> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound")
            || *access_width <= 0
            || arguments.len() < 2
        {
            return None;
        }
        let has_displacement = arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some();
        let displacement = if has_displacement {
            SemanticConstants::try_int64(&arguments[arguments.len() - 1]).unwrap_or(0)
        } else {
            0
        };
        let value_end = if has_displacement {
            arguments.len() - 2
        } else {
            arguments.len() - 1
        };
        let values: Vec<SemanticExpression> = arguments[..value_end].to_vec();
        if values.is_empty() || access_width % values.len() as i32 != 0 {
            return None;
        }
        let lane_width = access_width / values.len() as i32;
        let address = Arc::new(arguments[value_end].clone());
        Some((values, address, displacement, lane_width))
    }

    fn part(
        whole: &Arc<SemanticExpression>,
        lane: i32,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.compound_part"),
                arguments: Arc::from([
                    (**whole).clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(lane as i64),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: evidence.clone(),
                    },
                ]),
                access: None,
                is_slot_address: false,
                access_width: 8,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: TypeConstraint::unknown(evidence.clone()),
            evidence: evidence.clone(),
        })
    }

    fn store(
        value: Arc<SemanticExpression>,
        address: &Arc<SemanticExpression>,
        displacement: i64,
        width: i32,
        evidence: &EvidenceSet,
    ) -> SemanticStatement {
        SemanticStatement {
            kind: SemanticStatementKind::StoreIntrinsic {
                name: Arc::from("store.unknown"),
                arguments: Arc::from([
                    (*value).clone(),
                    (**address).clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(displacement),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: evidence.clone(),
                    },
                ]),
                access_width: width,
                value_count: 1,
                zero_from: 0,
            },
            evidence: evidence.clone(),
        }
    }
}
