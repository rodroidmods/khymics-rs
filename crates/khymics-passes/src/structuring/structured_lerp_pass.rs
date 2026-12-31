//! Port of `Khymics.Decompiler/Structuring/StructuredLerpPass.cs`
//! (281 lines): 内联掉的 Lerp 写回去。
//!
//! Unity 的 `Mathf.Lerp(a, b, t)` 就是 `a + (b - a) * Clamp01(t)`，`Vector2 / Vector3 / Vector4 / Color.Lerp`
//! 逐分量同式（t 先 Clamp01），2020–6000 同一实现。il2cpp 内联之后标量剩 `+f / -f / *f`，
//! 向量剩运算符（`op_Addition(a, op_Multiply(b - a, Clamp01(t)))`）。
//! clang 的改写也认：b 是 0 时 `0 - a` 写成 `-a`；a 是常数 c 时 `b - c` 写成 `b + -c`。
//! 权重可以是一个每次写都是 `Clamp01(…)` 的局部：值已在 [0, 1]，Lerp 里再夹一次是恒等。
//! 改写前后要一样：原式里 a 算两次、a / b / t 的先后可能与 `Lerp(a, b, t)` 不同，见 `same_evaluation`。
//!
//! NOTE(port): C# 的 `Lazy<Captured>` 在 Rust 落为改写前一次性计算（结果同一份，
//! 只是求值时机提前；`captured` 只读）；`Func<int, bool> clamped` 的缓存落为
//! `RefCell<HashMap>`，闭包仍是 `Fn`。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

fn mathf_key() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Mathf")
}

/// lambda 体里出现的局部 / 形参：调用可能经委托改写它们，读它们的值不算稳定。
#[derive(Clone, Default)]
struct Captured {
    locals: HashSet<i32>,
    parameters: HashSet<i32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Operand {
    Start,
    End,
    Weight,
}

/// C# `StructuredLerpPass : IStructuredResugaringPass`。
pub struct StructuredLerpPass;

impl Default for StructuredLerpPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredLerpPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_core(
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let clamped_cache: RefCell<HashMap<i32, bool>> = RefCell::new(HashMap::new());
        let captured = Self::capture(&body);
        let clamped = |id: i32| -> bool {
            if let Some(known) = clamped_cache.borrow().get(&id) {
                return *known;
            }
            let value = Self::clamped_everywhere(&body, id);
            clamped_cache.borrow_mut().insert(id, value);
            value
        };
        Box::new(StructuredExpressionMap::map_block(
            &body,
            &|expression: Arc<SemanticExpression>| Self::lerp(expression, &clamped, &captured),
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        ))
    }

    fn capture(body: &StructuredStatement) -> Captured {
        let mut result = Captured::default();
        for node in StructuredExpressionWalk::all(body) {
            if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
                for sub in CoreWalk::all(Some(&node)) {
                    match &sub.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            result.locals.insert(*id);
                        }
                        SemanticExpressionKind::Parameter { index, .. } => {
                            result.parameters.insert(*index);
                        }
                        _ => {}
                    }
                }
            }
        }
        result
    }

    fn lerp<F>(
        expression: Arc<SemanticExpression>,
        clamped: &F,
        captured: &Captured,
    ) -> Arc<SemanticExpression>
    where
        F: Fn(i32) -> bool,
    {
        // 权重局部代回之后：Lerp 自己就夹，外面这层是恒等。
        if let SemanticExpressionKind::Call {
            method: Some(method),
            arguments,
            ..
        } = &expression.kind
            && method.name.as_ref() == "Lerp"
            && arguments.len() == 3
            && let SemanticExpressionKind::Call {
                method: Some(inner_method),
                arguments: inner_arguments,
                ..
            } = &arguments[2].kind
            && inner_method.name.as_ref() == "Clamp01"
            && inner_method.declaring_type.namespace.as_ref() == "UnityEngine"
            && inner_method.declaring_type.name.as_ref() == "Mathf"
            && inner_arguments.len() == 1
            && let Some(lerp_type) = Self::owner(&expression.ty)
            && TypeKey::same_definition(&lerp_type, &method.declaring_type)
        {
            let mut rewritten = (*expression).clone();
            if let SemanticExpressionKind::Call {
                arguments: args, ..
            } = &mut rewritten.kind
            {
                *args = Arc::from(vec![
                    arguments[0].clone(),
                    arguments[1].clone(),
                    inner_arguments[0].clone(),
                ]);
            }
            return Arc::new(rewritten);
        }

        let Some(owner) = Self::owner(&expression.ty) else {
            return expression;
        };
        let Some((left, right)) = Self::operands(&expression, "+", "op_Addition", &owner) else {
            return expression;
        };

        for (start, step, swapped_sum) in [
            (left.clone(), right.clone(), false),
            (right.clone(), left.clone(), true),
        ] {
            let Some((first, second)) = Self::operands(&step, "*", "op_Multiply", &owner) else {
                continue;
            };
            for (span, weight, swapped_product) in [
                (first.clone(), second.clone(), false),
                (second.clone(), first.clone(), true),
            ] {
                let Some(t) = Self::weight(&weight, clamped) else {
                    continue;
                };
                let Some((end, span_order)) = Self::end_of(&span, &start, &owner) else {
                    continue;
                };
                // 原式的求值顺序：a + (span) * w 或其对调；span 自己是 b、a（相减）/ a（取负）/ b（常数起点）。
                let mut product: Vec<Operand> = if swapped_product {
                    let mut order = vec![Operand::Weight];
                    order.extend(span_order.iter().copied());
                    order
                } else {
                    let mut order = span_order.clone();
                    order.push(Operand::Weight);
                    order
                };
                let order: Vec<Operand> = if swapped_sum {
                    product.push(Operand::Start);
                    product
                } else {
                    let mut order = vec![Operand::Start];
                    order.append(&mut product);
                    order
                };
                let mut values_map: HashMap<Operand, Arc<SemanticExpression>> = HashMap::new();
                values_map.insert(Operand::Start, start.clone());
                values_map.insert(Operand::End, end.clone());
                values_map.insert(Operand::Weight, t.clone());
                if !Self::same_evaluation(&order, &values_map, captured) {
                    continue;
                }
                let parameter = if owner == mathf_key() {
                    TypeConstraint::Float {
                        width: 32,
                        evidence: expression.evidence.clone(),
                    }
                } else {
                    start.ty.clone()
                };
                return Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Call {
                        method: Some(khymics_core::model::MethodKey::new(owner.clone(), "Lerp")),
                        display_name: Arc::from("Lerp"),
                        receiver: None,
                        arguments: Arc::from(vec![(*start).clone(), (*end).clone(), (*t).clone()]),
                        dispatch: CallDispatch::Direct,
                        parameter_types: Arc::from(vec![
                            parameter.clone(),
                            parameter.clone(),
                            TypeConstraint::Float {
                                width: 32,
                                evidence: expression.evidence.clone(),
                            },
                        ]),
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
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ));
            }
        }
        expression
    }

    /// 原式按 `order` 求值（a 可能出现两次），`Lerp(a, b, t)` 按 a、b、t 各一次。
    fn same_evaluation(
        order: &[Operand],
        values: &HashMap<Operand, Arc<SemanticExpression>>,
        captured: &Captured,
    ) -> bool {
        let mut sequence: Vec<Operand> = order.to_vec();
        let first = sequence
            .iter()
            .position(|item| *item == Operand::Start)
            .expect("order 含 Start");
        let again = sequence
            .iter()
            .rposition(|item| *item == Operand::Start)
            .expect("order 含 Start");
        if again != first {
            let between: Vec<Arc<SemanticExpression>> = sequence[first + 1..again]
                .iter()
                .map(|item| values.get(item).expect("values 齐全").clone())
                .collect();
            let start_value = values.get(&Operand::Start).expect("values 齐全");
            if SemanticSubstitution::writes(start_value, false)
                || (!Self::stable(start_value, &between, captured)
                    && between
                        .iter()
                        .any(|item| SemanticSubstitution::writes(item, false)))
            {
                return false;
            }
            sequence.remove(again);
        }

        for i in 0..sequence.len() {
            for j in (i + 1)..sequence.len() {
                if sequence[i] > sequence[j]
                    && !Self::commute(
                        values.get(&sequence[i]).expect("values 齐全"),
                        values.get(&sequence[j]).expect("values 齐全"),
                        captured,
                    )
                {
                    return false;
                }
            }
        }
        true
    }

    /// 先后对调看不出差别：一方是稳定值，或两方都没有副作用且至少一方不会抛。
    fn commute(
        x: &Arc<SemanticExpression>,
        y: &Arc<SemanticExpression>,
        captured: &Captured,
    ) -> bool {
        Self::stable(x, std::slice::from_ref(y), captured)
            || Self::stable(y, std::slice::from_ref(x), captured)
            || (!SemanticSubstitution::writes(x, false)
                && !SemanticSubstitution::writes(y, false)
                && (SemanticSubstitution::cannot_throw(x) || SemanticSubstitution::cannot_throw(y)))
    }

    /// 不抛、无副作用，且只读 `others` 改不到的东西。
    fn stable(
        value: &Arc<SemanticExpression>,
        others: &[Arc<SemanticExpression>],
        captured: &Captured,
    ) -> bool {
        SemanticSubstitution::cannot_throw(value)
            && CoreWalk::all(Some(value))
                .iter()
                .all(|node| match &node.kind {
                    SemanticExpressionKind::Field {
                        is_static: false,
                        receiver: Some(receiver),
                        ..
                    } => !matches!(
                        &receiver.kind,
                        SemanticExpressionKind::Parameter { index: -1, .. }
                    ),
                    SemanticExpressionKind::Local { id, .. } => {
                        !captured.locals.contains(id)
                            && !others.iter().any(|other| Self::hands_out(other, node))
                    }
                    SemanticExpressionKind::Parameter { index, .. } => {
                        !captured.parameters.contains(index)
                            && !others.iter().any(|other| Self::hands_out(other, node))
                    }
                    _ => true,
                })
    }

    fn hands_out(other: &Arc<SemanticExpression>, root: &Arc<SemanticExpression>) -> bool {
        let statement = SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: other.clone(),
            },
            evidence: other.evidence.clone(),
        };
        let structured = StructuredStatement::Semantic {
            statement: statement.clone(),
            evidence: statement.evidence.clone(),
        };
        // NOTE(port): C# 此处走 `Writes(statement, node => …)` 的语义语句重载；Rust 的
        // `writes_same` 作用于 StructuredStatement，这里包一层 Semantic，判定面一致。
        StructuredLocalWrites::hands_out(&statement, root)
            || StructuredLocalWrites::writes_same(&structured, &|node: &SemanticExpression| match (
                &node.kind, &root.kind,
            ) {
                (
                    SemanticExpressionKind::Local { id: found, .. },
                    SemanticExpressionKind::Local { id: rooted, .. },
                ) => found == rooted,
                (
                    SemanticExpressionKind::Parameter { index: found, .. },
                    SemanticExpressionKind::Parameter { index: rooted, .. },
                ) => found == rooted,
                _ => false,
            })
    }

    /// 结果的类型决定写哪个 Lerp：单精度是 Mathf，Unity 的向量 / 颜色值类型是它自己。
    fn owner(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::Float { width: 32, .. } => Some(mathf_key()),
            TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "UnityEngine"
                    && matches!(
                        ty.name.as_ref(),
                        "Vector2" | "Vector3" | "Vector4" | "Color"
                    ) =>
            {
                Some(ty.clone())
            }
            _ => None,
        }
    }

    /// 二元运算的两边：标量的 `+ / +f`，或那个值类型自己的运算符方法。
    fn operands(
        expression: &Arc<SemanticExpression>,
        op: &str,
        method: &str,
        owner: &TypeKey,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == op || operator.as_ref() == format!("{op}f") => {
                Some((left.clone(), right.clone()))
            }
            SemanticExpressionKind::Call {
                method: Some(key),
                arguments,
                ..
            } if arguments.len() == 2
                && key.name.as_ref() == method
                && TypeKey::same_definition(&key.declaring_type, owner) =>
            {
                Some((
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                ))
            }
            _ => None,
        }
    }

    /// `Clamp01(t)` 里的 t；或每次写都是 Clamp01 的局部本身。
    fn weight<F>(weight: &Arc<SemanticExpression>, clamped: &F) -> Option<Arc<SemanticExpression>>
    where
        F: Fn(i32) -> bool,
    {
        match &weight.kind {
            SemanticExpressionKind::Call {
                method: Some(method),
                arguments,
                ..
            } if method.name.as_ref() == "Clamp01"
                && method.declaring_type.namespace.as_ref() == "UnityEngine"
                && method.declaring_type.name.as_ref() == "Mathf"
                && arguments.len() == 1 =>
            {
                Some(Arc::new(arguments[0].clone()))
            }
            SemanticExpressionKind::Local { id, .. } if clamped(*id) => Some(weight.clone()),
            _ => None,
        }
    }

    /// span 里的 b 与 span 自己的求值顺序：`b - a`；标量的 `-a` 是 b = 0；a 是常数 c 时的 `b + -c`。
    fn end_of(
        span: &Arc<SemanticExpression>,
        start: &Arc<SemanticExpression>,
        owner: &TypeKey,
    ) -> Option<(Arc<SemanticExpression>, Vec<Operand>)> {
        if let Some((end, subtracted)) = Self::operands(span, "-", "op_Subtraction", owner) {
            if StructuralEquality::equal_expression(&subtracted, start) {
                return Some((end, vec![Operand::End, Operand::Start]));
            }
        }
        if *owner != mathf_key() {
            return None;
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &span.kind
            && operator.as_ref() == "-"
            && StructuralEquality::equal_expression(operand, start)
        {
            let zero = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Constant {
                    value: ConstValue::F32(0.0),
                    written_to_register: false,
                },
                TypeConstraint::Float {
                    width: 32,
                    evidence: span.evidence.clone(),
                },
                span.evidence.clone(),
            ));
            return Some((zero, vec![Operand::Start]));
        }
        let SemanticExpressionKind::Constant {
            value: ConstValue::F32(origin),
            ..
        } = &start.kind
        else {
            return None;
        };
        let origin = *origin;
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &span.kind
            && matches!(operator.as_ref(), "+" | "+f")
            && let SemanticExpressionKind::Constant {
                value: ConstValue::F32(offset),
                ..
            } = &right.kind
            && offset.to_bits() == (-origin).to_bits()
        {
            return Some((left.clone(), vec![Operand::End]));
        }
        None
    }

    /// 局部的每一次写都是 `x = Mathf.Clamp01(…)`。
    fn clamped_everywhere(body: &StructuredStatement, id: i32) -> bool {
        let writes = Cell::new(0i32);
        let rest = Self::unclamped(body, id, &writes);
        writes.get() > 0 && !StructuredLocalWrites::writes(&rest, id)
    }

    fn unclamped(block: &StructuredStatement, id: i32, writes: &Cell<i32>) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut rewritten: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            if let StructuredStatement::Semantic {
                statement: sem,
                evidence,
            } = statement
                && let SemanticStatementKind::Assign { target, value } = &sem.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && *target_id == id
                && matches!(&value.kind, SemanticExpressionKind::Call { method: Some(method), .. } if method.name.as_ref() == "Clamp01" && method.declaring_type.namespace.as_ref() == "UnityEngine" && method.declaring_type.name.as_ref() == "Mathf")
            {
                writes.set(writes.get() + 1);
                rewritten.push(StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: value.clone(),
                        },
                        evidence: sem.evidence.clone(),
                    },
                    evidence: evidence.clone(),
                });
                continue;
            }
            let count = Cell::new(0i32);
            let mapped = StructuredRewrite::map_children(
                statement,
                JumpScope::root(None),
                &|child, _scope| Self::unclamped(child, id, &count),
            );
            writes.set(writes.get() + count.get());
            rewritten.push(mapped);
        }
        StructuredStatementFactory::block(rewritten)
    }
}

impl IStructuredResugaringPass for StructuredLerpPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Self::rewrite_core(body, context)
    }
}
