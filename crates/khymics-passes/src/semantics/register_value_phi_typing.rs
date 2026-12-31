//! Port of `Khymics.Decompiler/Semantics/RegisterValuePhiTyping.cs`.
//!
//! 寄存器局部的几路定义要么是同一种小值类型的一颗值，要么是 0：这个局部就是那种值类型，0 那一路是 `default`。
//! 某一路是另一颗寄存器局部、而那颗的每一路也都是这种值或 0（φ 消解在汇合处放的拷贝）时同样算：按不动点求，链上整串一起定型。
//! 单一定义的拷贝只在它流进被定型的汇合局部时一起定型（它自己的整数用法不归这里管）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::indirect_result_abi::IndirectResultAbi;
use super::semantic_constants::SemanticConstants;

pub struct RegisterValuePhiTyping;

impl RegisterValuePhiTyping {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let method = Self::integer_conflict_webs(method);
        let mut definitions: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                if matches!(
                    &target.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                ) && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    definitions.entry(*id).or_default().push(value.clone());
                }
            }
        }

        // 每颗候选局部（寄存器宽的整数 / 未定型）定成哪种值类型：直接的值给出类型，经别的候选局部的那几路等那颗定下来再看（不动点）。
        let mut value_type: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut rejected: HashSet<i32> = HashSet::new();
        loop {
            let mut changed = false;
            for (id, values) in &definitions {
                if rejected.contains(id) {
                    continue;
                }
                let mut found: Option<TypeConstraint> = value_type.get(id).cloned();
                let mut consistent = true;
                for value in values {
                    if Self::is_zero(value) {
                        continue;
                    }
                    let candidate: Option<TypeConstraint> = match &value.kind {
                        SemanticExpressionKind::Local { id: source, .. }
                            if definitions.contains_key(source) =>
                        {
                            if rejected.contains(source) {
                                None
                            } else {
                                value_type.get(source).cloned()
                            }
                        }
                        _ => match &value.ty {
                            TypeConstraint::ManagedValue { .. } => Some(value.ty.clone()),
                            _ => None,
                        },
                    };
                    let Some(candidate) = candidate else {
                        // 经还没定下来的候选局部：先跳过这一路（乐观），那颗被否决时这里跟着否决。
                        if matches!(&value.kind, SemanticExpressionKind::Local { id: pending, .. } if definitions.contains_key(pending) && !rejected.contains(pending))
                        {
                            continue;
                        }
                        consistent = false;
                        break;
                    };
                    let candidate_type = if let TypeConstraint::ManagedValue { ty, .. } = &candidate
                    {
                        ty.clone()
                    } else {
                        unreachable!()
                    };
                    if IndirectResultAbi::is_primitive(&candidate)
                        || found.as_ref().is_some_and(|existing| {
                            let TypeConstraint::ManagedValue {
                                ty: existing_ty, ..
                            } = existing
                            else {
                                return false;
                            };
                            !khymics_core::model::TypeKey::same_definition(
                                existing_ty,
                                &candidate_type,
                            )
                        })
                    {
                        consistent = false;
                        break;
                    }
                    if found.is_none() {
                        found = Some(candidate);
                    }
                }

                if !consistent {
                    rejected.insert(*id);
                    value_type.remove(id);
                    changed = true;
                } else if let Some(found_ty) = found
                    && !value_type.contains_key(id)
                {
                    value_type.insert(*id, found_ty);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // 定型：几路汇合的局部（≥ 2 次赋值），以及作为它们某一路流进去的单一定义拷贝。
        let mut retyped: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut pending_roots: Vec<i32> = definitions
            .iter()
            .filter(|(id, values)| value_type.contains_key(id) && values.len() >= 2)
            .map(|(id, _)| *id)
            .collect();
        while let Some(id) = pending_roots.pop() {
            if retyped.contains_key(&id) {
                continue;
            }
            let Some(ty) = value_type.get(&id).cloned() else {
                continue;
            };
            retyped.insert(id, ty);
            for value in &definitions[&id] {
                if let SemanticExpressionKind::Local { id: source, .. } = &value.kind
                    && value_type.contains_key(source)
                {
                    pending_roots.push(*source);
                }
            }
        }
        if retyped.is_empty() {
            return method;
        }

        let mut zeroed = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        zeroed.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            let statements: Vec<SemanticStatement> =
                block
                    .statements
                    .iter()
                    .map(|statement| {
                        if let SemanticStatementKind::Assign { target, value } = &statement.kind
                            && let SemanticExpressionKind::Local { id, .. } = &target.kind
                            && let Some(ty) = retyped.get(id)
                            && Self::is_zero(value)
                        {
                            return SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                            name: Arc::from("Default"),
                                            arguments: Arc::from(Vec::<SemanticExpression>::new()),
                                            access: None,
                                            is_slot_address: false,
                                            access_width: 0,
                                            structure_return: None,
                                            calls_resolved_method: false,
                                            float_registers: Arc::from(
                                                Vec::<SemanticExpression>::new(),
                                            ),
                                            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                                            usage_method: None,
                                            usage_field: None,
                                        },
                                        ty: ty.clone(),
                                        evidence: statement.evidence.clone(),
                                    }),
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                        statement.clone()
                    })
                    .collect();
            zeroed.add_block(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }
        zeroed.copy_metadata_from(&method, true);

        SemanticExpressionMap::map_method(&zeroed, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(ty) = retyped.get(id)
            {
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        })
    }

    /// 类型推断互相打架（`Conflict`）的寄存器局部，定义却全是整数：它们就是 64 位整数。
    /// 全是常量的不算：常量说明不了它是整数还是空引用。
    fn integer_conflict_webs(method: SemanticMethod) -> SemanticMethod {
        let mut values: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                if matches!(&target.ty, TypeConstraint::Conflict { .. })
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    values.entry(*id).or_default().push(value.clone());
                }
            }
        }
        if values.is_empty() {
            return method;
        }
        let mut web: HashSet<i32> = values.keys().copied().collect();
        loop {
            let mut changed = false;
            for id in web.clone() {
                if !values[&id]
                    .iter()
                    .all(|value| Self::is_integer_valued(value, &web))
                {
                    web.remove(&id);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        web.retain(|id| {
            !values[id]
                .iter()
                .all(|value| matches!(&value.kind, SemanticExpressionKind::Constant { .. }))
        });
        if web.is_empty() {
            return method;
        }
        let integer = TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Unknown,
            evidence: method.return_type.evidence().clone(),
            is_character: false,
            is_zero_literal: false,
        };
        SemanticExpressionMap::map_method(&method, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && web.contains(id)
            {
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: integer.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            if matches!(&expression.kind, SemanticExpressionKind::Constant { .. })
                && matches!(&expression.ty, TypeConstraint::Conflict { .. })
            {
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: integer.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        })
    }

    fn is_integer_valued(value: &Arc<SemanticExpression>, web: &HashSet<i32>) -> bool {
        match &value.kind {
            SemanticExpressionKind::Constant { value, .. } => matches!(
                value,
                khymics_core::ir::ConstValue::I64(_)
                    | khymics_core::ir::ConstValue::U64(_)
                    | khymics_core::ir::ConstValue::I32(_)
                    | khymics_core::ir::ConstValue::U32(_)
            ),
            SemanticExpressionKind::Local { id, .. } => web.contains(id),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(
                operator.as_ref(),
                "+" | "-" | "*" | "&" | "|" | "^" | "<<" | ">>" | ">>u"
            ) =>
            {
                Self::is_integer_operand(left, web) && Self::is_integer_operand(right, web)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                Self::is_integer_operand(&Arc::new(arguments[1].clone()), web)
                    && Self::is_integer_operand(&Arc::new(arguments[2].clone()), web)
            }
            _ => false,
        }
    }

    fn is_integer_operand(operand: &Arc<SemanticExpression>, web: &HashSet<i32>) -> bool {
        matches!(&operand.ty, TypeConstraint::Integer { .. })
            || Self::is_integer_valued(operand, web)
    }

    fn is_zero(value: &Arc<SemanticExpression>) -> bool {
        SemanticConstants::try_int64(value).is_some_and(|bits| bits == 0)
    }
}
