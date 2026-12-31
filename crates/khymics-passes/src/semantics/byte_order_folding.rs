//! Port of `Khymics.Decompiler/Semantics/ByteOrderFolding.cs`.
//!
//! `rev` / `rev16` / `rev32` 是纯粹的字节换位。源码里基本是按字节拼的大端读：`(b[i] << 8) | b[i + 1]` 被 clang 并成
//! `ldrh w8, [p]; lsl w8, w8, #16; rev w8, w8`。操作数每个字节的来源都看得出时，按换位后的位置把字节重新拼起来；
//! 看不出时写成同义的 `BinaryPrimitives.ReverseEndianness`（rev）或掩码移位（rev16）。
//! 只沿本块里单赋值的局部往回看，中间隔着调用或写就不再往回（数组元素可能变了）。

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::async_state_machine_graph::AsyncStateMachineGraph;
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

pub struct ByteOrderFolding;

impl ByteOrderFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let has_reversal = method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .flat_map(SemanticExpressionWalk::all_statement)
                .any(|expr| Self::is_reversal(&expr))
        });
        if !has_reversal {
            return method;
        }

        let mut writes: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *writes.entry(*id).or_insert(0) += 1;
                }
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut known: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
            let changed = Cell::new(false);
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                let next = SemanticExpressionMap::map_statement(statement, &|node| {
                    if Self::is_reversal(&node) {
                        match Self::fold(&node, &known) {
                            Some(folded) => {
                                changed.set(true);
                                folded
                            }
                            None => node,
                        }
                    } else {
                        node
                    }
                });
                statements.push(next.clone());
                let recordable = if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && writes.get(id).copied().unwrap_or(0) == 1
                    && Self::is_pure_over_bytes(value)
                {
                    known.insert(*id, value.clone());
                    true
                } else {
                    false
                };
                if !recordable {
                    // C# `else if (next is not Assign{Local, pure} || !IsSideEffectFree(pure)) known.Clear()`。
                    let clear = match &next.kind {
                        SemanticStatementKind::Assign { target, value }
                            if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                        {
                            !AsyncStateMachineGraph::is_side_effect_free(value)
                        }
                        _ => true,
                    };
                    if clear {
                        known.clear();
                    }
                }
            }
            if changed.get() {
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
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn is_reversal(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "arm64.rev" | "arm64.rev16" | "arm64.rev32")
                && arguments.len() == 1
                && matches!(&arguments[0].ty, TypeConstraint::Integer { width: 32 | 64, .. }))
    }

    fn is_pure_over_bytes(value: &Arc<SemanticExpression>) -> bool {
        match &value.kind {
            SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "<<" | "|" | "&" | ">>u")
            }
            _ => false,
        }
    }

    fn fold(
        reversal: &Arc<SemanticExpression>,
        known: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &reversal.kind
        else {
            return None;
        };
        let operand = &arguments[0];
        let TypeConstraint::Integer { width, .. } = &operand.ty else {
            return None;
        };
        let width_bytes = width / 8;
        let result = TypeConstraint::Integer {
            width: width_bytes * 8,
            signedness: Signedness::Signed,
            evidence: reversal.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        if let Some(bytes) = Self::bytes(&Arc::new(operand.clone()), width_bytes, known, 0) {
            let group = match name.as_ref() {
                "arm64.rev16" => 2,
                "arm64.rev32" => 4,
                _ => width_bytes,
            };
            let mut reversed: Vec<Option<Arc<SemanticExpression>>> =
                vec![None; width_bytes as usize];
            for at in 0..width_bytes {
                reversed[(at / group * group + group - 1 - at % group) as usize] =
                    bytes[at as usize].clone();
            }
            return Self::assemble(&reversed, &result, &reversal.evidence);
        }

        if name.as_ref() == "arm64.rev" {
            Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: Some(MethodKey::new(
                        TypeKey::new("mscorlib.dll", "System.Buffers.Binary", "BinaryPrimitives"),
                        "ReverseEndianness",
                    )),
                    display_name: Arc::from("ReverseEndianness"),
                    receiver: None,
                    arguments: Arc::from([operand.clone()]),
                    dispatch: CallDispatch::Direct,
                    parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                    structure_return: None,
                    inlined_accessor: InlinedAccessorKind::None,
                    inlined_field: None,
                    hidden_method_info: None,
                    runtime_method_stack_offset: None,
                    generic_arguments_proven: false,
                    instance_value_return: None,
                    usage_instance: None,
                    receiver_read: None,
                    limited_argument: None,
                    is_fully_shared_callee: false,
                    shared_generic_pointer_param_mask: 0,
                },
                ty: result,
                evidence: reversal.evidence.clone(),
            }))
        } else {
            None
        }
    }

    /// 值从低到高每个字节的来源：null 是 0。来源不是字节（元素宽于一字节、常量非零）就认不出。
    fn bytes(
        value: &Arc<SemanticExpression>,
        width: i32,
        known: &HashMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<Vec<Option<Arc<SemanticExpression>>>> {
        if depth > 16 {
            return None;
        }
        match &value.kind {
            SemanticExpressionKind::ArrayElement { .. }
                if matches!(&value.ty, TypeConstraint::Integer { width: 8, .. }) =>
            {
                let mut single = vec![None; width as usize];
                if width > 0 {
                    single[0] = Some(value.clone());
                }
                Some(single)
            }
            SemanticExpressionKind::Local { id, .. } => known
                .get(id)
                .and_then(|defined| Self::bytes(defined, width, known, depth + 1)),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<"
                && SemanticConstants::try_int64(right)
                    .is_some_and(|bits| bits >= 0 && bits % 8 == 0) =>
            {
                let bits = SemanticConstants::try_int64(right).unwrap_or(0);
                let shifted = Self::bytes(left, width, known, depth + 1)?;
                let mut moved = vec![None; width as usize];
                for at in 0..width {
                    if at + (bits / 8) as i32 >= width {
                        break;
                    }
                    moved[(at + (bits / 8) as i32) as usize] = shifted[at as usize].clone();
                }
                Some(moved)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "|" => {
                let low = Self::bytes(left, width, known, depth + 1)?;
                let high = Self::bytes(right, width, known, depth + 1)?;
                let mut merged = vec![None; width as usize];
                for at in 0..width as usize {
                    if low[at].is_some() && high[at].is_some() {
                        return None;
                    }
                    merged[at] = low[at].clone().or_else(|| high[at].clone());
                }
                Some(merged)
            }
            _ => None,
        }
    }

    fn assemble(
        bytes: &[Option<Arc<SemanticExpression>>],
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let mut assembled: Option<Arc<SemanticExpression>> = None;
        for at in (0..bytes.len()).rev() {
            let Some(piece) = &bytes[at] else {
                continue;
            };
            let positioned = if at == 0 {
                piece.clone()
            } else {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("<<"),
                        left: piece.clone(),
                        right: Arc::new(const_int(at as i64 * 8, evidence)),
                    },
                    ty: ty.clone(),
                    evidence: evidence.clone(),
                })
            };
            assembled = Some(match assembled {
                None => positioned,
                Some(prev) => Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("|"),
                        left: prev,
                        right: positioned,
                    },
                    ty: ty.clone(),
                    evidence: evidence.clone(),
                }),
            });
        }
        assembled
    }
}

fn const_int(value: i64, evidence: &EvidenceSet) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: khymics_core::ir::ConstValue::I64(value),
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
    }
}
