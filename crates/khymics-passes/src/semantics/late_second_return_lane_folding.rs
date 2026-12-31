//! Port of `Khymics.Decompiler/Semantics/LateSecondReturnLaneFolding.cs`.
//!
//! 目标在降层时还没解出的调用（接口 / 虚分派的 `blr`）返回类型说不清，提升又只把 x0、v0 记成调用的结果寄存器：
//! 调用之后被读到的 x1 降成了「未绑定的 SSA live-in x1」。分派解出之后，那次调用若返回 9–16 字节的非 HFA 值类型
//! （AAPCS64 用 x0:x1 返回），x1 就是返回值的 [8,16)，换成 `load.register_lane(结果, 1)`，交给寄存器 lane 的整颗构造
//! 把两格收回整颗值。降层在那个未知值的原因后面记下是哪次调用的结果局部（前缀不变，ABI 占位的剪枝照旧认它）。
//! 结果局部得只赋值一次、就是那次调用；返回类型不是两寄存器聚合的不动。最后一趟（`final`）把没用上的记号去掉。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatementKind, TypeConstraint,
};

use super::call_result_register_binding::CallResultRegisterBinding;
use super::register_lanes::RegisterLanes;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{AbiLayoutClassifier, is_two_register_aggregate};

const TAG: &str = " · 可能是调用 #";
const SUFFIX: &str = " 的第二格";

/// 记号的开头：原因里有它，这个未知值就是某次调用之后读到的 x1。
pub const MARKER_START: &str = TAG;

/// C# `record LateSecondReturnLaneFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct LateSecondReturnLaneFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct LateSecondReturnLaneFolding;

impl LateSecondReturnLaneFolding {
    /// 降层附在「未绑定的 SSA live-in x1」原因后面的记号：x1 被哪次调用的结果局部杀掉。
    pub fn marker(result_local: i32) -> String {
        format!("{TAG}{result_local}{SUFFIX}")
    }

    pub fn result_of(reason: &str) -> Option<(i32, usize)> {
        let start = reason.find(TAG)?;
        if !reason.ends_with(SUFFIX) {
            return None;
        }
        let digits = &reason[start + TAG.len()..reason.len() - SUFFIX.len()];
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        digits.parse::<i32>().ok().map(|id| (id, start))
    }

    /// C# default `final = false` (Rust parameter named `final_`).
    pub fn apply(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        final_: bool,
    ) -> LateSecondReturnLaneFoldingResult {
        let mut assigned: HashMap<i32, Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)>> =
            HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { .. })
                {
                    let id = match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!(),
                    };
                    assigned
                        .entry(id)
                        .or_default()
                        .push((target.clone(), value.clone()));
                }
            }
        }

        // 接上第二格的那些结果局部：
        // 1) 单次赋值就是那次调用时，一并按调用的返回类型定型；
        // 2) 多次赋值时，只要同一调用是该未知读处唯一到达的定义，照样换成 load.register_lane，不强改别路上的局部类型。
        let mut single_typed: HashMap<i32, TypeConstraint> = HashMap::new();
        // NOTE(port): C# 按 Unknown 节点引用相等建字典；Rust 用结构相等（值存储的节点无稳定指针）。
        let mut bound_unknowns: Vec<(
            Arc<SemanticExpression>,
            Arc<SemanticExpression>,
            TypeConstraint,
        )> = Vec::new();
        if let Some(abi) = abi {
            let predecessors = Self::build_predecessors(&method);
            let blocks_by_id: HashMap<i32, &SemanticBlock> =
                method.blocks.iter().map(|b| (b.id, b)).collect();
            for block in &method.blocks {
                for (statement_index, statement) in block.statements.iter().enumerate() {
                    for expression in SemanticExpressionWalk::all_statement(statement) {
                        let SemanticExpressionKind::Unknown { reason, .. } = &expression.kind
                        else {
                            continue;
                        };
                        let Some((id, _)) = Self::result_of(reason) else {
                            continue;
                        };
                        let Some(values) = assigned.get(&id) else {
                            continue;
                        };
                        if values.len() == 1 {
                            let (single_target, single_producer) = &values[0];
                            let TypeConstraint::ManagedValue { .. } = &single_producer.ty else {
                                continue;
                            };
                            if CallResultRegisterBinding::same_call(&expression, single_producer)
                                && is_two_register_aggregate(
                                    abi.try_classify_value_type_return(&single_producer.ty)
                                        .as_ref(),
                                )
                            {
                                single_typed.insert(id, single_producer.ty.clone());
                                bound_unknowns.push((
                                    expression.clone(),
                                    single_target.clone(),
                                    single_producer.ty.clone(),
                                ));
                                continue;
                            }
                        }
                        if values.len() > 1
                            && let Some((multi_target, multi_managed)) =
                                Self::find_reaching_two_register_call(
                                    block,
                                    statement_index,
                                    id,
                                    &expression,
                                    &blocks_by_id,
                                    &predecessors,
                                    abi,
                                )
                        {
                            bound_unknowns.push((expression.clone(), multi_target, multi_managed));
                        }
                    }
                }
            }
        }

        let folded = Cell::new(0i32);
        let changed = Cell::new(false);
        let result = SemanticExpressionMap::map_method(&method, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && !matches!(&expression.ty, TypeConstraint::ManagedValue { .. })
                && let Some(local_type) = single_typed.get(id)
            {
                changed.set(true);
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: local_type.clone(),
                    evidence: expression.evidence.clone(),
                });
            }

            let SemanticExpressionKind::Unknown { reason, .. } = &expression.kind else {
                return expression.clone();
            };
            let Some((_, start)) = Self::result_of(reason) else {
                return expression.clone();
            };

            if let Some((_, target, binding_type)) = bound_unknowns
                .iter()
                .find(|(ph, _, _)| SemanticDefinitions::structurally_equal(ph, &expression))
            {
                folded.set(folded.get() + 1);
                changed.set(true);
                let whole = Arc::new(SemanticExpression {
                    kind: target.kind.clone(),
                    ty: binding_type.clone(),
                    evidence: target.evidence.clone(),
                });
                return RegisterLanes::load_lane(&whole, 1, &expression.evidence);
            }

            if !final_ {
                return expression.clone();
            }

            changed.set(true);
            let SemanticExpressionKind::Unknown { reason, address } = &expression.kind else {
                unreachable!()
            };
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unknown {
                    reason: Arc::from(&reason[..start]),
                    address: *address,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            })
        });
        LateSecondReturnLaneFoldingResult {
            method: if changed.get() { result } else { method },
            folded: folded.get(),
        }
    }

    fn build_predecessors(method: &SemanticMethod) -> HashMap<i32, Vec<i32>> {
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            for successor in SemanticReachability::statement_successors(block) {
                let list = predecessors.entry(successor).or_default();
                if !list.contains(&block.id) {
                    list.push(block.id);
                }
            }
        }
        predecessors
    }

    /// 沿当前块及唯一前驱链往回找 `id` 最近的定义：正好是那次两寄存器返回调用即命中。
    fn find_reaching_two_register_call(
        block: &SemanticBlock,
        before_statement_index: usize,
        id: i32,
        unknown: &Arc<SemanticExpression>,
        blocks_by_id: &HashMap<i32, &SemanticBlock>,
        predecessors: &HashMap<i32, Vec<i32>>,
        abi: &dyn AbiLayoutClassifier,
    ) -> Option<(Arc<SemanticExpression>, TypeConstraint)> {
        let mut current = block;
        let mut limit = before_statement_index;
        let mut visited: HashSet<i32> = HashSet::new();
        while visited.insert(current.id) {
            for index in (0..limit).rev() {
                if let SemanticStatementKind::Assign { target, value } =
                    &current.statements[index].kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == id)
                {
                    if matches!(&value.ty, TypeConstraint::ManagedValue { .. })
                        && matches!(&value.kind, SemanticExpressionKind::Call { .. })
                        && CallResultRegisterBinding::same_call(unknown, value)
                        && is_two_register_aggregate(
                            abi.try_classify_value_type_return(&value.ty).as_ref(),
                        )
                    {
                        return Some((target.clone(), value.ty.clone()));
                    }
                    return None;
                }
            }
            let preds = predecessors.get(&current.id)?;
            let [single_pred] = preds.as_slice() else {
                return None;
            };
            current = blocks_by_id.get(single_pred)?;
            limit = current.statements.len();
        }
        None
    }
}
