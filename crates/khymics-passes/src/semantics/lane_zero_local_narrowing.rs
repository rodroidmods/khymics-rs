//! Port of `Khymics.Decompiler/Semantics/LaneZeroLocalNarrowing.cs`.
//!
//! q / d 寄存器局部（f128 / f64）每次被用都只是把第 0 条 lane 当 float 读（`load.compound_part(v, 0)`、标量 f32 运算的操作数）时，
//! 它装的就是一个 float。经拷贝连在一起的局部一起看。收成 f32 时各定义取第 0 条 lane：标量 float 原样；
//! 同构浮点聚合（首字段是 float 的值类型）取首字段；没定义的入口 / 被调用破坏的占位改成 f32 占位。
//! 用处里只要有一次不是按第 0 条 lane 的 float 读，或有一次定义是别的宽浮点值，就不动。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::IInstanceFieldLookup;

/// C# `record LaneZeroLocalNarrowingResult(SemanticMethod Method, int Narrowed)`.
#[derive(Debug)]
pub struct LaneZeroLocalNarrowingResult {
    pub method: SemanticMethod,
    pub narrowed: i32,
}

pub struct LaneZeroLocalNarrowing;

fn count(map: &HashMap<i32, i32>, id: i32) -> i32 {
    map.get(&id).copied().unwrap_or(0)
}

fn bump(map: &mut HashMap<i32, i32>, id: i32) {
    *map.entry(id).or_insert(0) += 1;
}

fn float32(evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Float {
        width: 32,
        evidence: evidence.clone(),
    }
}

impl LaneZeroLocalNarrowing {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> LaneZeroLocalNarrowingResult {
        let context = method.method.declaring_type.clone();
        let mut definitions: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(
                        &target.ty,
                        TypeConstraint::Float {
                            width: 64 | 128,
                            ..
                        }
                    )
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    definitions.entry(*id).or_default().push(value.clone());
                }
            }
        }
        if definitions.is_empty() {
            return LaneZeroLocalNarrowingResult {
                method,
                narrowed: 0,
            };
        }

        // 每颗候选局部出现了几次、其中几次是赋值目标、几次是第 0 条 lane 的 float 读、几次是拷进另一颗候选。
        let mut total: HashMap<i32, i32> = HashMap::new();
        let mut targets: HashMap<i32, i32> = HashMap::new();
        let mut lane_zero: HashMap<i32, i32> = HashMap::new();
        let mut copies: HashMap<i32, i32> = HashMap::new();
        let mut webs: HashMap<i32, i32> = HashMap::new();
        fn find(webs: &HashMap<i32, i32>, mut id: i32) -> i32 {
            while let Some(parent) = webs.get(&id)
                && *parent != id
            {
                id = *parent;
            }
            id
        }
        for id in definitions.keys() {
            webs.insert(*id, *id);
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && definitions.contains_key(target_id)
                {
                    bump(&mut targets, *target_id);
                    if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind
                        && definitions.contains_key(source_id)
                    {
                        bump(&mut copies, *source_id);
                        let source_root = find(&webs, *source_id);
                        let target_root = find(&webs, *target_id);
                        webs.insert(source_root, target_root);
                    }
                } else if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(&target.ty, TypeConstraint::Float { width: 32, .. })
                    && let SemanticExpressionKind::Local { id: read_id, .. } = &value.kind
                    && definitions.contains_key(read_id)
                {
                    // 拷进一颗 float：按 s 寄存器读，也是第 0 条 lane。
                    bump(&mut lane_zero, *read_id);
                }

                for node in SemanticExpressionWalk::all_statement(statement) {
                    match &node.kind {
                        SemanticExpressionKind::Local { id, .. }
                            if definitions.contains_key(id) =>
                        {
                            bump(&mut total, *id);
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref() == "load.compound_part"
                            && arguments.len() == 2
                            && matches!(&node.ty, TypeConstraint::Float { width: 32, .. })
                            && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if definitions.contains_key(id))
                            && SemanticConstants::try_int64(&arguments[1]) == Some(0) =>
                        {
                            if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                                bump(&mut lane_zero, *id);
                            }
                        }
                        SemanticExpressionKind::Binary { .. }
                            if Self::is_scalar_float_operation(&node) =>
                        {
                            if let SemanticExpressionKind::Binary { left, right, .. } = &node.kind {
                                for operand in [left, right] {
                                    if let SemanticExpressionKind::Local { id, .. } = &operand.kind
                                        && definitions.contains_key(id)
                                    {
                                        bump(&mut lane_zero, *id);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut rejected: HashSet<i32> = HashSet::new();
        for (id, values) in &definitions {
            let uses = count(&total, *id) - count(&targets, *id);
            let bad_value = values.iter().any(|value| {
                !(matches!(&value.kind, SemanticExpressionKind::Local { id: source_id, .. } if definitions.contains_key(source_id))
                    || Self::lane_zero(value, lookup, &context).is_some())
            });
            if uses != count(&lane_zero, *id) + count(&copies, *id) || bad_value {
                rejected.insert(find(&webs, *id));
            }
        }

        let narrowed: HashSet<i32> = definitions
            .keys()
            .filter(|id| !rejected.contains(&find(&webs, **id)))
            .copied()
            .collect();
        if narrowed.is_empty() {
            return LaneZeroLocalNarrowingResult {
                method,
                narrowed: 0,
            };
        }
        let narrowed_count = narrowed.len() as i32;

        let rewritten = Cell::new(0i32);
        let narrow = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. } if narrowed.contains(id) => {
                    rewritten.set(rewritten.get() + 1);
                    let mut next = (*expression).clone();
                    next.ty = float32(&expression.evidence);
                    Arc::new(next)
                }
                // 子表达式先改：到这里第 0 条 lane 读的已经是收窄后的 float 局部。
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "load.compound_part"
                    && arguments.len() == 2
                    && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if narrowed.contains(id))
                    && matches!(&arguments[0].ty, TypeConstraint::Float { width: 32, .. })
                    && SemanticConstants::try_int64(&arguments[1]) == Some(0) =>
                {
                    Arc::new(arguments[0].clone())
                }
                _ => expression.clone(),
            }
        };

        let blocks: Vec<_> = method
            .blocks
            .iter()
            .map(|block| {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        if let SemanticStatementKind::Assign { target, value } = &statement.kind
                            && let SemanticExpressionKind::Local { id, .. } = &target.kind
                            && narrowed.contains(id)
                            && !matches!(&value.kind, SemanticExpressionKind::Local { id: source_id, .. } if narrowed.contains(source_id))
                        {
                            let lane_zero_value = Self::lane_zero(value, lookup, &context)
                                .unwrap_or_else(|| value.clone());
                            let replaced = SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: lane_zero_value,
                                },
                                evidence: statement.evidence.clone(),
                            };
                            return SemanticExpressionMap::map_statement(&replaced, &narrow);
                        }
                        SemanticExpressionMap::map_statement(statement, &narrow)
                    })
                    .collect();
                khymics_core::ir::SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        if rewritten.get() == 0 {
            LaneZeroLocalNarrowingResult {
                method,
                narrowed: 0,
            }
        } else {
            LaneZeroLocalNarrowingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                narrowed: narrowed_count,
            }
        }
    }

    /// 一次定义的第 0 条 lane 当 float 是什么；取不出时为 null。
    fn lane_zero(
        value: &Arc<SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        if matches!(&value.ty, TypeConstraint::Float { width: 32, .. }) {
            return Some(value.clone());
        }
        match &value.kind {
            SemanticExpressionKind::Unknown { .. } => {
                let mut next = (**value).clone();
                next.ty = float32(&value.evidence);
                Some(Arc::new(next))
            }
            _ => {
                // 整个寄存器清零（`movi d0, #0`）：第 0 条 lane 是 0f。
                let float_zero = match &value.kind {
                    SemanticExpressionKind::Constant {
                        value: ConstValue::F32(v),
                        ..
                    } => *v == 0.0,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::F64(v),
                        ..
                    } => *v == 0.0,
                    _ => false,
                };
                if float_zero {
                    let mut next = (**value).clone();
                    next.kind = SemanticExpressionKind::Constant {
                        value: ConstValue::F32(0.0),
                        written_to_register: false,
                    };
                    next.ty = float32(&value.evidence);
                    return Some(Arc::new(next));
                }
                if matches!(&value.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::I64(0) | ConstValue::I32(0) | ConstValue::U64(0)))
                {
                    let mut next = (**value).clone();
                    next.kind = SemanticExpressionKind::Constant {
                        value: ConstValue::F32(0.0),
                        written_to_register: false,
                    };
                    next.ty = float32(&value.evidence);
                    return Some(Arc::new(next));
                }
                let TypeConstraint::ManagedValue { ty: aggregate, .. } = &value.ty else {
                    return None;
                };
                let lookup = lookup?;
                let size = lookup.unboxed_instance_size(aggregate, Some(context))?;
                if size <= 0 || size > 16 {
                    return None;
                }
                let first = lookup.find_instance_field(aggregate, 0, Some(context))?;
                if !matches!(&first.ty, TypeConstraint::Float { width: 32, .. }) {
                    return None;
                }
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: first.key.clone(),
                        receiver: Some(value.clone()),
                        is_static: false,
                    },
                    ty: first.ty.clone(),
                    evidence: value.evidence.clone(),
                }))
            }
        }
    }

    /// 标量 float 运算（结果是 f32 的算术，或另一边是 f32 的比较）：操作数按 s 寄存器读，也就是第 0 条 lane。
    fn is_scalar_float_operation(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return false;
        };
        matches!(&expression.ty, TypeConstraint::Float { width: 32, .. })
            || (matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=")
                && (matches!(&left.ty, TypeConstraint::Float { width: 32, .. })
                    || matches!(&right.ty, TypeConstraint::Float { width: 32, .. })))
    }
}
