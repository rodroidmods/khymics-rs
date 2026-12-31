//! Port of `Khymics.Decompiler/Semantics/ArraySubscriptNormalization.cs` (374 lines).
//!
//! `ptr.add(A, I << k)[c]` / `(A + I * s)[c]`：数组寻址折叠先把 `+32` 收成了 `[0]`，
//! 但下标那一段还挂在地址上（下标当时类型不对、或缩放写成了移位）。A 是 `T[]`，
//! 缩放量（`1 << k` 或 `s`）等于 `T` 的元素大小时，这就是 `A[I + c]`。
//! 步长对不上就不动：共享泛型里的 `T[]` 元素大小未知，不能按指针宽猜。
//!
//! 地址先存进只赋值一次的局部（`p = ptr.add(A, I << k)`）再用时，p 里是定义那一刻的 A 与 I。语义 IR 不是 SSA：web 合并之后
//! I 常是循环变量，定义与使用之间被改写过（g3 MeshUtility.MakeDoublesidedHalf：`add x17, x12, x9, lsl #2; add x9, x15, #1; str w15, [x17, #0x20]`，
//! 地址按递增前的 j 算、写在递增之后），照搬定义式就差了一圈步长（成了 `array2[j + 3]`，错码）。
//! 定义式里有多次赋值的局部、且从定义到使用之间被改写过时：下标直接取自定义式的，在定义之后把它抄进一个新局部再用；
//! 下标还要再看穿别的局部才找得到的，不改。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::AccessPathFacts;
use super::array_addressing::ArrayAddressing;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

/// C# `record ArraySubscriptNormalizationResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct ArraySubscriptNormalizationResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

fn int_type(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn const_expr(value: ConstValue, ty: TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Constant {
            value,
            written_to_register: false,
        },
        ty,
        evidence.clone(),
    )
}

/// C# `Normalize` 闭包与外层循环共享的可变状态（Rust 闭包须是 `Fn`，用内部可变性持有）。
struct NormalizeState {
    folded: Cell<i32>,
    next_local: Cell<i32>,
    captures: RefCell<HashMap<i32, SemanticExpression>>,
    insertions: RefCell<IndexMap<i32, Vec<(i32, SemanticStatement)>>>,
}

pub struct ArraySubscriptNormalization;

impl ArraySubscriptNormalization {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> ArraySubscriptNormalizationResult {
        let context = method.method.declaring_type.clone();
        let definitions = SemanticDefinitions::collect(&method);
        let zero_low32 = AccessPathFacts::collect_zero_low32_locals(&method);
        let mut assignments: HashMap<i32, Vec<(i32, i32)>> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assignments
                        .entry(*id)
                        .or_default()
                        .push((block.id, index as i32));
                }
            }
        }

        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut max_local: Option<i32> = None;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for root in SemanticExpressionWalk::roots(statement) {
                    for node in SemanticExpressionWalk::all(Some(&root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            max_local = Some(match max_local {
                                Some(current) => current.max(*id),
                                None => *id,
                            });
                        }
                    }
                }
            }
        }
        let next_local = max_local.unwrap_or(0) + 1;

        let state = NormalizeState {
            folded: Cell::new(0),
            next_local: Cell::new(next_local),
            captures: RefCell::new(HashMap::new()),
            insertions: RefCell::new(IndexMap::new()),
        };
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let use_pos = (block.id, index as i32);
                let next = SemanticExpressionMap::map_statement(
                    &statements[index],
                    &|expression: Arc<SemanticExpression>| {
                        Self::normalize(
                            expression,
                            use_pos,
                            0,
                            lookup,
                            &context,
                            &definitions,
                            &assignments,
                            &zero_low32,
                            &state,
                        )
                    },
                );
                if !next.ptr_eq(&statements[index]) {
                    statements[index] = next;
                    changed = true;
                }
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        let folded = state.folded.get();
        if folded == 0 {
            return ArraySubscriptNormalizationResult { method, folded: 0 };
        }

        let insertions = std::mem::take(&mut *state.insertions.borrow_mut());
        for (block_id, mut inserted) in insertions {
            let source = rewritten
                .get(&block_id)
                .cloned()
                .unwrap_or_else(|| blocks[&block_id].clone());
            let mut statements: Vec<SemanticStatement> = source.statements.to_vec();
            inserted.sort_by(|left, right| right.0.cmp(&left.0));
            for (after, statement) in inserted {
                statements.insert((after + 1) as usize, statement);
            }

            rewritten.insert(
                block_id,
                SemanticBlock::with_exception_successors(
                    block_id,
                    statements,
                    source.exception_successors.clone(),
                ),
            );
        }

        ArraySubscriptNormalizationResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }

    fn normalize(
        expression: Arc<SemanticExpression>,
        use_pos: (i32, i32),
        depth: i32,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        definitions: &Definitions,
        assignments: &HashMap<i32, Vec<(i32, i32)>>,
        zero_low32: &HashSet<i32>,
        state: &NormalizeState,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::ArrayElement {
            array: element_array,
            index: element_index,
            second,
            extra_indices,
        } = &expression.kind
        else {
            return expression;
        };
        if second.is_some() {
            return expression;
        }

        let Some((array, mut index, element_type, holder, through)) =
            Self::try_subscript(element_array, lookup, context, definitions, zero_low32)
        else {
            return expression;
        };

        if let Some(held) = &holder
            && let SemanticExpressionKind::Local { id: held_id, .. } = &held.kind
            && let Some(writes) = assignments.get(held_id)
            && writes.len() == 1
        {
            let at = writes[0];
            let mut defined: Vec<Arc<SemanticExpression>> = vec![definitions[held_id].clone()];
            defined.extend(through.iter().map(|item| Arc::new(item.clone())));
            if Self::rewritten(&defined, at, use_pos, definitions, assignments) {
                if !through.is_empty() {
                    return expression;
                }

                let captured = {
                    let existing = state.captures.borrow().get(held_id).cloned();
                    match existing {
                        Some(captured) => captured,
                        None => {
                            let id = state.next_local.get();
                            state.next_local.set(id + 1);
                            let ty = if matches!(index.ty, TypeConstraint::Integer { .. }) {
                                index.ty.clone()
                            } else {
                                int_type(32, Signedness::Signed, &index.evidence)
                            };
                            let captured = SemanticExpression::new(
                                SemanticExpressionKind::Local {
                                    id,
                                    preferred_name: None,
                                    ssa_identity: 0,
                                },
                                ty,
                                index.evidence.clone(),
                            );
                            state
                                .captures
                                .borrow_mut()
                                .insert(*held_id, captured.clone());
                            let statement = SemanticStatement::new(
                                SemanticStatementKind::Assign {
                                    target: Arc::new(captured.clone()),
                                    value: Arc::new(index.clone()),
                                },
                                index.evidence.clone(),
                            );
                            state
                                .insertions
                                .borrow_mut()
                                .entry(at.0)
                                .or_default()
                                .push((at.1, statement));
                            captured
                        }
                    }
                };

                index = captured;
            }
        }

        state.folded.set(state.folded.get() + 1);
        let subscript = Self::combine(Arc::new(index), element_index.clone());
        let ty = if matches!(expression.ty, TypeConstraint::Unknown { .. }) {
            element_type
        } else {
            expression.ty.clone()
        };
        let normalized = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::ArrayElement {
                array: Arc::new(array),
                index: subscript,
                second: None,
                extra_indices: extra_indices.clone(),
            },
            ty,
            expression.evidence.clone(),
        ));

        // 数组本身又是一层持有者（`A' = ptr.add(A, K << k)`，循环外提的 `&A[K]`）：再规整一次。
        if depth < 3 {
            Self::normalize(
                normalized,
                use_pos,
                depth + 1,
                lookup,
                context,
                definitions,
                assignments,
                zero_low32,
                state,
            )
        } else {
            normalized
        }
    }

    // 定义式里多次赋值的局部，从定义那一句到使用那一句之间可能被改写过：同块、定义在前、中间没有给它赋值才算没改。
    fn rewritten(
        defined: &[Arc<SemanticExpression>],
        at: (i32, i32),
        use_pos: (i32, i32),
        definitions: &Definitions,
        assignments: &HashMap<i32, Vec<(i32, i32)>>,
    ) -> bool {
        let mut locals: Vec<i32> = Vec::new();
        for expression in defined {
            for node in SemanticExpressionWalk::all(Some(expression)) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && !locals.contains(id)
                {
                    locals.push(*id);
                }
            }
        }

        for local in locals {
            if definitions.contains_key(&local) {
                continue;
            }
            let Some(writes) = assignments.get(&local) else {
                continue;
            };

            if at.0 != use_pos.0
                || at.1 >= use_pos.1
                || writes
                    .iter()
                    .any(|write| write.0 == use_pos.0 && write.1 > at.1 && write.1 < use_pos.1)
            {
                return true;
            }
        }

        false
    }

    /// 两段下标相加，常数部分先合并：`(i - 4) + 4` 就是 `i`，`2 + 3` 就是 `5`。
    fn combine(
        left: Arc<SemanticExpression>,
        right: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if SemanticConstants::try_int64(&left).is_some()
            && SemanticConstants::try_int64(&right).is_none()
        {
            return Self::combine(right, left);
        }

        let Some(added) = SemanticConstants::try_int64(&right) else {
            if SemanticConstants::try_int64(&left) == Some(0) {
                return right;
            }
            let ty = left.ty.clone();
            let evidence = right.evidence.clone();
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left,
                    right,
                },
                ty,
                evidence,
            ));
        };

        if added == 0 {
            return left;
        }

        if let Some(both) = SemanticConstants::try_int64(&left) {
            let ty = Self::index_type(&left);
            let evidence = left.evidence.clone();
            return Arc::new(const_expr(
                ConstValue::I64(both.wrapping_add(added)),
                ty,
                &evidence,
            ));
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left: inner_left,
            right: inner_right,
        } = &left.kind
            && matches!(operator.as_ref(), "+" | "-")
            && let Some(inner_constant) = SemanticConstants::try_int64(inner_right)
        {
            let net = (if operator.as_ref() == "+" {
                inner_constant
            } else {
                inner_constant.wrapping_neg()
            })
            .wrapping_add(added);
            if net == 0 {
                return inner_left.clone();
            }
            let ty = Self::index_type(inner_right);
            let evidence = left.evidence.clone();
            let constant = const_expr(ConstValue::I64(net.wrapping_abs()), ty, &evidence);
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from(if net > 0 { "+" } else { "-" }),
                    left: inner_left.clone(),
                    right: Arc::new(constant),
                },
                left.ty.clone(),
                left.evidence.clone(),
            ));
        }

        let ty = left.ty.clone();
        let evidence = right.evidence.clone();
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left,
                right,
            },
            ty,
            evidence,
        ))
    }

    fn index_type(constant: &SemanticExpression) -> TypeConstraint {
        if matches!(constant.ty, TypeConstraint::Integer { .. }) {
            constant.ty.clone()
        } else {
            int_type(32, Signedness::Signed, &constant.evidence)
        }
    }

    /// C# `TrySubscript`：地址是 `ptr.add/arm64.add` 或 `+`，且一侧是数组、一侧缩放恰合步长。
    /// 返回 `(array, index, elementType, holder, through)`。
    fn try_subscript(
        address: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        definitions: &Definitions,
        zero_low32: &HashSet<i32>,
    ) -> Option<(
        SemanticExpression,
        SemanticExpression,
        TypeConstraint,
        Option<SemanticExpression>,
        Vec<SemanticExpression>,
    )> {
        let mut holder: Option<SemanticExpression> = None;
        let mut work = address.clone();
        // 元素地址先存进了只赋值一次的局部：p = ptr.add(A, I << k); … p[c]。
        if let SemanticExpressionKind::Local { id: held_id, .. } = &address.kind
            && let Some(definition) = definitions.get(held_id)
        {
            let is_add = match &definition.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    matches!(name.as_ref(), "ptr.add" | "arm64.add")
                }
                SemanticExpressionKind::Binary { operator, .. } => {
                    matches!(operator.as_ref(), "+" | "add")
                }
                _ => false,
            };
            if is_add {
                holder = Some(address.clone());
                work = (**definition).clone();
            }
        }

        let (left, right): (SemanticExpression, SemanticExpression) = match &work.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                (arguments[0].clone(), arguments[1].clone())
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => ((**left).clone(), (**right).clone()),
            _ => return None,
        };

        for (candidate, scaled) in [(left.clone(), right.clone()), (right.clone(), left.clone())] {
            // `ref int[] triangles` 形参在 C# 视角下是那个变量本身，降层定成 `val Int32[]`：它装的就是那个数组。
            let array_type = match &candidate.ty {
                TypeConstraint::ManagedValue {
                    ty: viewed,
                    evidence: view_evidence,
                } if ManagedArrayType::rank_of_name(&viewed.name) >= 1 => {
                    TypeConstraint::ManagedReference {
                        ty: Some(viewed.clone()),
                        evidence: view_evidence.clone(),
                    }
                }
                _ => candidate.ty.clone(),
            };
            let Some(element) = ManagedArrayType::try_element(&array_type) else {
                continue;
            };

            let refined = ArrayAddressing::refine_value_element(&element, lookup, Some(context));
            let mut through: Vec<SemanticExpression> = Vec::new();
            let Some(stride) = ArrayAddressing::try_element_stride(&refined, lookup, Some(context))
            else {
                continue;
            };
            if stride <= 0 {
                continue;
            }
            let Some(unscaled) = Self::unscaled(
                &scaled,
                stride,
                definitions,
                0,
                &mut through,
                Some(zero_low32),
            ) else {
                continue;
            };

            return Some((candidate, unscaled, refined, holder, through));
        }

        None
    }

    /// 缩放量恰好等于步长时给出未缩放的下标；步长为 1 时下标就是它自己。
    /// 常数字节位移是步长的整数倍时给出常数下标。缩放结果先存进了只赋值一次的局部时，顺着它的定义看
    /// （SSA 值不会变，定义里的操作数在使用点同样可用）。
    fn unscaled(
        scaled: &SemanticExpression,
        stride: i32,
        definitions: &Definitions,
        depth: i32,
        through: &mut Vec<SemanticExpression>,
        zero_low32: Option<&HashSet<i32>>,
    ) -> Option<SemanticExpression> {
        if let Some(bytes) = SemanticConstants::try_int64(scaled) {
            return if bytes >= 0 && bytes % stride as i64 == 0 {
                Some(const_expr(
                    ConstValue::I64(bytes / stride as i64),
                    int_type(32, Signedness::Signed, &scaled.evidence),
                    &scaled.evidence,
                ))
            } else {
                None
            };
        }

        if depth < 2
            && let SemanticExpressionKind::Local { id, .. } = &scaled.kind
            && let Some(defined) = definitions.get(id)
            && matches!(&defined.kind, SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "<<" | "*" | ">>" | ">>u"))
            && let Some(through_definition) =
                Self::unscaled(defined, stride, definitions, depth + 1, through, zero_low32)
        {
            through.push((**defined).clone());
            return Some(through_definition);
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &scaled.kind
        {
            match operator.as_ref() {
                "<<" => {
                    if let Some(bits) = SemanticConstants::try_int64(right)
                        && (0..31).contains(&bits)
                        && (1i64 << bits) == stride as i64
                    {
                        return if Self::is_index(left) {
                            Some((**left).clone())
                        } else {
                            None
                        };
                    }
                }
                ">>" | ">>u" => {
                    if let Some(zero_low32) = zero_low32
                        && let Some(down_bits) = SemanticConstants::try_int64(right)
                        && (16..=31).contains(&down_bits)
                        && (1i64 << (32 - down_bits)) == stride as i64
                        && AccessPathFacts::expr_has_zero_low32(left, zero_low32, 0)
                    {
                        return Some(SemanticExpression::new(
                            SemanticExpressionKind::Binary {
                                operator: operator.clone(),
                                left: left.clone(),
                                right: Arc::new(const_expr(
                                    ConstValue::I32(32),
                                    int_type(32, Signedness::Signed, &scaled.evidence),
                                    &scaled.evidence,
                                )),
                            },
                            int_type(
                                32,
                                if operator.as_ref() == ">>u" {
                                    Signedness::Unsigned
                                } else {
                                    Signedness::Signed
                                },
                                &scaled.evidence,
                            ),
                            scaled.evidence.clone(),
                        ));
                    }
                }
                "*" => {
                    if let Some(factor) = SemanticConstants::try_int64(right)
                        && factor == stride as i64
                    {
                        return if Self::is_index(left) {
                            Some((**left).clone())
                        } else {
                            None
                        };
                    }
                    if let Some(factor) = SemanticConstants::try_int64(left)
                        && factor == stride as i64
                    {
                        return if Self::is_index(right) {
                            Some((**right).clone())
                        } else {
                            None
                        };
                    }
                }
                _ => {}
            }
        }

        if stride == 1 && Self::is_index(scaled) {
            return Some(scaled.clone());
        }

        // 复用 ArrayAddressing 的线性缩放代数求值器，统一处理非 2 次幂结构体步长（如 Vector3=12B 的 `((i << 1) + i) << 2`）。
        if stride > 1
            && let Some((linear_var, linear_factor)) =
                ArrayAddressing::try_linear_scale(scaled, definitions, 0)
            && linear_factor == stride as i64
            && Self::is_index(&linear_var)
        {
            if let SemanticExpressionKind::Local { id, .. } = &scaled.kind
                && let Some(scaled_def) = definitions.get(id)
            {
                through.push((**scaled_def).clone());
            }

            return Some(linear_var);
        }

        None
    }

    /// 下标得是整数值：浮点、引用、常数都不是。
    fn is_index(expression: &SemanticExpression) -> bool {
        !matches!(expression.kind, SemanticExpressionKind::Constant { .. })
            && matches!(
                expression.ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Unknown { .. }
                    | TypeConstraint::Enum { .. }
            )
    }
}
