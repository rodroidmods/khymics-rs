//! Port of `Khymics.Decompiler/Structuring/StructuredMathfPeriodicPass.cs`
//! (342 lines): 内联掉的 Unity 周期函数写回去（UnityEngine.Mathf，2020–6000 同一实现）。
//!
//! - `Repeat(t, length)` 的体是 `Clamp(t - Floor(t / length) * length, 0f, length)`。
//!   Clamp 与 Floor 各自已由 `FloatClampFolding` / `StructuredUnityRoundingPass` 收回，
//!   剩下的就是这个式子；length 是常量时 clang 把 `- x * c` 折成 `+ x * -c`，
//!   2 的幂把 `t / c` 换成乘倒数，都是同一个值。
//! - `DeltaAngle(current, target)` 是
//!   `d = Repeat(target - current, 360f); return d > 180f ? d - 360f : d;`：
//!   局部 d 只赋这一次、除了这个三元式没有别的用处时，赋值改成
//!   `DeltaAngle(current, target)`、三元式换成 d（之后的内联把 d 代进去）。
//! - `SmoothDampAngle(current, target, ref v, …)` 是
//!   `SmoothDamp(current, current + DeltaAngle(current, target), ref v, …)`。
//!
//! 写回之后 t / length / current / target 各算一次、次序可能不同：都得没有副作用、多算几次看不出差别
//! （`SemanticSubstitution::cannot_throw`），几处写法相同。只认单精度。
//! g2 GameManager.FixedUpdate 的欧拉角、GameCamera 的三个 SmoothDampAngle、CoinParticle 的 DeltaAngle，trench / colordots 的计帧。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreExprMap, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredMathfPeriodicPass : IStructuredResugaringPass`。
pub struct StructuredMathfPeriodicPass;

impl Default for StructuredMathfPeriodicPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredMathfPeriodicPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_core(
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let body = StructuredExpressionMap::map_block(
            &body,
            &|node: Arc<SemanticExpression>| Self::power_of_two(Self::repeat(node)),
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        let body = Self::delta_angles(&body);
        let body = StructuredExpressionMap::map_block(
            &body,
            &|expression: Arc<SemanticExpression>| Self::smooth_damp_angle(expression, None),
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        let counts = StructuredExpressionWalk::count_locals(&body);
        Box::new(Self::adjacent_delta_angles(&body, &counts))
    }

    /// clang 把整数次幂规范成 `ldexp(1, n)`（`powf(2, (float)n)`，LibCallSimplifier）。
    /// C# 的 BCL 里对应 ScaleB，但 Unity 的基类库没有它，源码写的就是 Pow。
    fn power_of_two(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver,
            arguments,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if receiver.is_some()
            || method.name.as_ref() != "ScaleB"
            || !(method.declaring_type.namespace.as_ref() == "System"
                && matches!(method.declaring_type.name.as_ref(), "MathF" | "Math"))
            || arguments.len() != 2
        {
            return expression;
        }
        let SemanticExpressionKind::Constant { value: one, .. } = &arguments[0].kind else {
            return expression;
        };
        if !matches!(one, ConstValue::F32(v) if *v == 1.0)
            && !matches!(one, ConstValue::F64(v) if *v == 1.0)
        {
            return expression;
        }
        let owner = method.declaring_type.clone();
        let power = arguments[1].clone();
        let single = owner.name.as_ref() == "MathF";
        let real = TypeConstraint::Float {
            width: if single { 32 } else { 64 },
            evidence: expression.evidence.clone(),
        };
        let new_method = if single {
            MethodKey::new(
                TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Mathf"),
                "Pow",
            )
        } else {
            MethodKey::new(owner, "Pow")
        };
        let two = SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: if single {
                    ConstValue::F32(2.0)
                } else {
                    ConstValue::F64(2.0)
                },
                written_to_register: false,
            },
            real.clone(),
            expression.evidence.clone(),
        );
        let cast = SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: Arc::new(power),
            },
            real.clone(),
            expression.evidence.clone(),
        );
        let mut rewritten = (*expression).clone();
        if let SemanticExpressionKind::Call {
            method: rewritten_method,
            display_name,
            arguments: rewritten_arguments,
            parameter_types,
            ..
        } = &mut rewritten.kind
        {
            *rewritten_method = Some(new_method);
            *display_name = Arc::from("Pow");
            *rewritten_arguments = Arc::from(vec![two, cast]);
            *parameter_types = Arc::from(vec![real.clone(), real]);
        }
        Arc::new(rewritten)
    }

    fn repeat(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver,
            arguments,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if receiver.is_some()
            || method.name.as_ref() != "Clamp"
            || !(method.declaring_type.namespace.as_ref() == "UnityEngine"
                && method.declaring_type.name.as_ref() == "Mathf")
            || arguments.len() != 3
            || !matches!(&expression.ty, TypeConstraint::Float { width: 32, .. })
        {
            return expression;
        }
        let SemanticExpressionKind::Constant {
            value: ConstValue::F32(zero),
            ..
        } = &arguments[1].kind
        else {
            return expression;
        };
        if zero.to_bits() != 0 {
            return expression;
        }
        let mathf = method.declaring_type.clone();
        let value = Arc::new(arguments[0].clone());
        let length = Arc::new(arguments[2].clone());
        let Some(t) = Self::repeated(&value, &length) else {
            return expression;
        };
        Self::mathf(
            &mathf,
            "Repeat",
            vec![(*t).clone(), (*length).clone()],
            &expression,
        )
    }

    /// `t - Mathf.Floor(t / length) * length`（及常量 length 的等值写法）里的 t；不是这个形状返回 None。
    fn repeated(
        value: &Arc<SemanticExpression>,
        length: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left: outer_left,
            right: product_expr,
        } = &value.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "-f" | "+f") {
            return None;
        }
        let SemanticExpressionKind::Binary {
            operator: product_op,
            left: product_left,
            right: product_right,
        } = &product_expr.kind
        else {
            return None;
        };
        if product_op.as_ref() != "*f" || !SemanticSubstitution::cannot_throw(length) {
            return None;
        }
        let (quotient, factor) = match Self::floor(product_left) {
            Some(left) => (Some(left), product_right.clone()),
            None => (Self::floor(product_right), product_left.clone()),
        };
        let t = outer_left.clone();
        let quotient = quotient?;
        if Self::scales(&factor, length, operator.as_ref() == "+f")
            && SemanticSubstitution::cannot_throw(&t)
            && Self::quotient(&quotient, &t, length)
        {
            Some(t)
        } else {
            None
        }
    }

    /// `Mathf.Floor(x)` 的 x。
    fn floor(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver,
            arguments,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if receiver.is_some()
            || method.name.as_ref() != "Floor"
            || !(method.declaring_type.namespace.as_ref() == "UnityEngine"
                && method.declaring_type.name.as_ref() == "Mathf")
            || arguments.len() != 1
        {
            return None;
        }
        Some(Arc::new(arguments[0].clone()))
    }

    /// 乘的那一项就是 length；外层是加法时它是 -length（只有常量能这样折）。
    fn scales(
        factor: &Arc<SemanticExpression>,
        length: &Arc<SemanticExpression>,
        negated: bool,
    ) -> bool {
        if negated {
            match (Self::single(factor), Self::single(length)) {
                (Some(scale), Some(span)) => scale == -span,
                _ => false,
            }
        } else {
            StructuralEquality::equal_expression(factor, length)
        }
    }

    /// `t / length`，或 length 是 2 的幂时乘它的倒数（这时两者是同一个值）。
    fn quotient(
        quotient: &Arc<SemanticExpression>,
        t: &Arc<SemanticExpression>,
        length: &Arc<SemanticExpression>,
    ) -> bool {
        match &quotient.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "/f" => {
                StructuralEquality::equal_expression(left, t)
                    && StructuralEquality::equal_expression(right, length)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*f" => {
                StructuralEquality::equal_expression(left, t)
                    && Self::single(right).is_some_and(|reciprocal| {
                        Self::single(length).is_some_and(|span| {
                            (span.to_bits() & 0x7FFFFF) == 0 && reciprocal == 1.0 / span
                        })
                    })
            }
            _ => false,
        }
    }

    /// `d = Repeat(target - current, 360f)` 且 d 别处只出现在一个
    /// `d > 180f ? d - 360f : d` 里：赋值写成 `DeltaAngle(current, target)`，三元式写成 d。
    fn delta_angles(body: &StructuredStatement) -> StructuredStatement {
        let counts = StructuredExpressionWalk::count_locals(body);
        let wrapped: RefCell<HashMap<i32, (Arc<SemanticExpression>, Arc<SemanticExpression>)>> =
            RefCell::new(HashMap::new());
        Self::visit(body, &|statement: &StructuredStatement| {
            let StructuredStatement::Semantic { statement, .. } = statement else {
                return;
            };
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                return;
            };
            let id = *id;
            let SemanticExpressionKind::Call {
                method: Some(method),
                arguments,
                ..
            } = &value.kind
            else {
                return;
            };
            if method.name.as_ref() != "Repeat"
                || !(method.declaring_type.namespace.as_ref() == "UnityEngine"
                    && method.declaring_type.name.as_ref() == "Mathf")
                || arguments.len() != 2
                || !matches!(&arguments[1].kind, SemanticExpressionKind::Constant { value: ConstValue::F32(v), .. } if *v == 360.0)
            {
                return;
            }
            if counts.get(&id).copied().unwrap_or(0) != 4 {
                return;
            }
            let Some((current, target)) = Self::difference(&arguments[0]) else {
                return;
            };
            if SemanticSubstitution::cannot_throw(&target)
                && SemanticSubstitution::cannot_throw(&current)
            {
                wrapped.borrow_mut().insert(id, (current, target));
            }
        });
        let wrapped = wrapped.into_inner();
        if wrapped.is_empty() {
            return body.clone();
        }

        let folded: RefCell<HashSet<i32>> = RefCell::new(HashSet::new());
        let wrapped_ref = &wrapped;
        let folded_ref = &folded;
        let folded_body = StructuredExpressionMap::map_block(
            body,
            &|expression: Arc<SemanticExpression>| {
                if let Some(local) = Self::wrapped(&expression)
                    && wrapped_ref.contains_key(&local)
                    && folded_ref.borrow_mut().insert(local)
                {
                    for node in khymics_core::ir::SemanticExpressionWalk::all(Some(&expression)) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind
                            && *id == local
                        {
                            return node;
                        }
                    }
                    expression.clone()
                } else {
                    expression
                }
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        let folded = folded.into_inner();
        if folded.is_empty() {
            folded_body
        } else {
            Self::redefine(&folded_body, &folded, &wrapped)
        }
    }

    /// `target - current`；target 是 0 时 clang 写成 `-current`（两者只差 0 的符号，Repeat 之后一样）。
    fn difference(
        difference: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        match &difference.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-f" => Some((right.clone(), left.clone())),
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                let zero = Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Constant {
                        value: ConstValue::F32(0.0),
                        written_to_register: false,
                    },
                    TypeConstraint::Float {
                        width: 32,
                        evidence: difference.evidence.clone(),
                    },
                    difference.evidence.clone(),
                ));
                Some((operand.clone(), zero))
            }
            _ => None,
        }
    }

    fn visit<F>(block: &StructuredStatement, action: &F)
    where
        F: Fn(&StructuredStatement),
    {
        let StructuredStatement::Block { statements, .. } = block else {
            return;
        };
        for statement in statements.iter() {
            action(statement);
            StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _scope| {
                Self::visit(child, action);
                child.clone()
            });
        }
    }

    /// 收掉三元式的那几个 d：赋值写成 `DeltaAngle(current, target)`。
    fn redefine(
        block: &StructuredStatement,
        folded: &HashSet<i32>,
        wrapped: &HashMap<i32, (Arc<SemanticExpression>, Arc<SemanticExpression>)>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let evidence = block.evidence().clone();
        let rewritten: Vec<StructuredStatement> = statements
            .iter()
            .map(|statement| {
                let mut replaced: Option<StructuredStatement> = None;
                if let StructuredStatement::Semantic {
                    statement: sem,
                    evidence: sem_evidence,
                } = statement
                    && let SemanticStatementKind::Assign { target, value } = &sem.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let SemanticExpressionKind::Call {
                        method: Some(method),
                        ..
                    } = &value.kind
                    && folded.contains(id)
                {
                    let mathf = method.declaring_type.clone();
                    let (current, target) = wrapped.get(id).expect("folded subset of wrapped");
                    let new_value = Self::mathf(
                        &mathf,
                        "DeltaAngle",
                        vec![(**current).clone(), (**target).clone()],
                        value,
                    );
                    let mut new_sem = sem.clone();
                    if let SemanticStatementKind::Assign { value: slot, .. } = &mut new_sem.kind {
                        *slot = new_value;
                    }
                    replaced = Some(StructuredStatement::Semantic {
                        statement: new_sem,
                        evidence: sem_evidence.clone(),
                    });
                }
                replaced.unwrap_or_else(|| {
                    StructuredRewrite::map_children(
                        statement,
                        JumpScope::root(None),
                        &|child, _scope| Self::redefine(child, folded, wrapped),
                    )
                })
            })
            .collect();
        let _ = evidence;
        StructuredStatementFactory::block(rewritten)
    }

    /// `d > 180f ? d - 360f : d`（或 `d <= 180f ? d : d - 360f`、180 写在左边）里的 d。
    fn wrapped(expression: &Arc<SemanticExpression>) -> Option<i32> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if arguments.len() != 3 || !SemanticSubstitution::is_select(name) {
            return None;
        }
        let test = &arguments[0];
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &test.kind
        else {
            return None;
        };
        let (local, over): (i32, bool) = match operator.as_ref() {
            ">" => match (&left.kind, &right.kind) {
                (SemanticExpressionKind::Local { id, .. }, _) if Self::is180(right) => (*id, true),
                _ => (-1, false),
            },
            "<=" => match (&left.kind, &right.kind) {
                (SemanticExpressionKind::Local { id, .. }, _) if Self::is180(right) => (*id, false),
                _ => (-1, false),
            },
            "<" => match (&left.kind, &right.kind) {
                (_, SemanticExpressionKind::Local { id, .. }) if Self::is180(left) => (*id, true),
                _ => (-1, false),
            },
            ">=" => match (&left.kind, &right.kind) {
                (_, SemanticExpressionKind::Local { id, .. }) if Self::is180(left) => (*id, false),
                _ => (-1, false),
            },
            _ => (-1, false),
        };
        if local < 0 {
            return None;
        }
        let (wrapped_arm, plain_arm) = if over {
            (
                Arc::new(arguments[1].clone()),
                Arc::new(arguments[2].clone()),
            )
        } else {
            (
                Arc::new(arguments[2].clone()),
                Arc::new(arguments[1].clone()),
            )
        };
        if let SemanticExpressionKind::Local { id: plain, .. } = &plain_arm.kind
            && *plain == local
            && Self::minus360(&wrapped_arm, local)
        {
            Some(local)
        } else {
            None
        }
    }

    fn is180(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value: ConstValue::F32(v), .. } if *v == 180.0)
    }

    /// `d - 360f` 或 `d + -360f`。
    fn minus360(expression: &Arc<SemanticExpression>, local: i32) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let SemanticExpressionKind::Local { id, .. } = &left.kind else {
                    return false;
                };
                if *id != local {
                    return false;
                }
                let SemanticExpressionKind::Constant { value, .. } = &right.kind else {
                    return false;
                };
                (operator.as_ref() == "-f" && matches!(value, ConstValue::F32(v) if *v == 360.0))
                    || (operator.as_ref() == "+f"
                        && matches!(value, ConstValue::F32(v) if *v == -360.0))
            }
            _ => false,
        }
    }

    /// `d = DeltaAngle(c, t);` 紧接着的一句里 `SmoothDamp(c, c + d, …)`、d 别处不出现：
    /// 两句之间没有别的语句，c、t 读到的还是同一个值，收成 `SmoothDampAngle(c, t, …)`、删掉前一句。
    fn adjacent_delta_angles(
        block: &StructuredStatement,
        counts: &indexmap::IndexMap<i32, i32>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut rewritten: Vec<StructuredStatement> = statements
            .iter()
            .map(|statement| {
                StructuredRewrite::map_children(
                    statement,
                    JumpScope::root(None),
                    &|child, _scope| Self::adjacent_delta_angles(child, counts),
                )
            })
            .collect();
        let mut index = rewritten.len().saturating_sub(2);
        loop {
            if index + 1 >= rewritten.len() {
                break;
            }
            let folded = Cell::new(false);
            let mut new_next: Option<StructuredStatement> = None;
            if let StructuredStatement::Semantic { statement: sem, .. } = &rewritten[index]
                && let SemanticStatementKind::Assign { target, value } = &sem.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let SemanticExpressionKind::Call {
                    method: Some(method),
                    ..
                } = &value.kind
                && method.name.as_ref() == "DeltaAngle"
                && method.declaring_type.namespace.as_ref() == "UnityEngine"
                && method.declaring_type.name.as_ref() == "Mathf"
                && counts.get(id).copied().unwrap_or(0) == 2
                && let StructuredStatement::Semantic {
                    statement: next_sem,
                    evidence: next_evidence,
                } = &rewritten[index + 1]
            {
                let delta = value.clone();
                let local_id = *id;
                let rewritten_sem = CoreExprMap::map_statement(next_sem, &|expr| {
                    let old_ptr = Arc::as_ptr(&expr);
                    let result =
                        Self::smooth_damp_angle(expr.clone(), Some((local_id, delta.clone())));
                    if Arc::as_ptr(&result) != old_ptr {
                        folded.set(true);
                    }
                    result
                });
                if folded.get() {
                    new_next = Some(StructuredStatement::Semantic {
                        statement: rewritten_sem,
                        evidence: next_evidence.clone(),
                    });
                }
            }
            if let Some(next_statement) = new_next {
                rewritten[index + 1] = next_statement;
                rewritten.remove(index);
            }
            if index == 0 {
                break;
            }
            index -= 1;
        }
        if rewritten.len() == statements.len()
            && rewritten.iter().zip(statements.iter()).all(|(a, b)| a == b)
        {
            block.clone()
        } else {
            StructuredStatementFactory::block(rewritten)
        }
    }

    /// `SmoothDamp(c, c + DeltaAngle(c, t), …)` → `SmoothDampAngle(c, t, …)`；
    /// `local` 给出时，加上那一项也可以是赋成那次 DeltaAngle 的局部。
    fn smooth_damp_angle(
        expression: Arc<SemanticExpression>,
        local: Option<(i32, Arc<SemanticExpression>)>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver,
            arguments,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if receiver.is_some()
            || method.name.as_ref() != "SmoothDamp"
            || !(method.declaring_type.namespace.as_ref() == "UnityEngine"
                && method.declaring_type.name.as_ref() == "Mathf")
            || arguments.len() < 2
        {
            return expression;
        }
        let current = Arc::new(arguments[0].clone());
        let SemanticExpressionKind::Binary {
            operator,
            left: sum_left,
            right: sum_right,
        } = &arguments[1].kind
        else {
            return expression;
        };
        if operator.as_ref() != "+f" || !SemanticSubstitution::cannot_throw(&current) {
            return expression;
        }
        let mathf = method.declaring_type.clone();
        let resolve = |term: &Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if let Some((known_id, known_delta)) = &local
                && let SemanticExpressionKind::Local { id, .. } = &term.kind
                && id == known_id
            {
                known_delta.clone()
            } else {
                term.clone()
            }
        };
        let resolved_right = resolve(sum_right);
        let (anchor, delta) = if matches!(resolved_right.kind, SemanticExpressionKind::Call { .. })
        {
            (sum_left.clone(), resolved_right)
        } else {
            (sum_right.clone(), resolve(sum_left))
        };
        let SemanticExpressionKind::Call {
            method: Some(delta_method),
            arguments: delta_arguments,
            ..
        } = &delta.kind
        else {
            return expression;
        };
        if delta_method.name.as_ref() != "DeltaAngle"
            || !(delta_method.declaring_type.namespace.as_ref() == "UnityEngine"
                && delta_method.declaring_type.name.as_ref() == "Mathf")
            || delta_arguments.len() != 2
            || !StructuralEquality::equal_expression(&anchor, &current)
            || !StructuralEquality::equal_expression(
                &Arc::new(delta_arguments[0].clone()),
                &current,
            )
        {
            return expression;
        }
        let target = Arc::new(delta_arguments[1].clone());
        if !SemanticSubstitution::cannot_throw(&target) {
            return expression;
        }
        let mut rewritten = (*expression).clone();
        if let SemanticExpressionKind::Call {
            method: rewritten_method,
            display_name,
            arguments: rewritten_arguments,
            ..
        } = &mut rewritten.kind
        {
            *rewritten_method = Some(MethodKey::new(mathf, "SmoothDampAngle"));
            *display_name = Arc::from("SmoothDampAngle");
            let mut new_arguments: Vec<SemanticExpression> =
                vec![(*current).clone(), (*target).clone()];
            new_arguments.extend(arguments.iter().skip(2).cloned());
            *rewritten_arguments = Arc::from(new_arguments);
        }
        Arc::new(rewritten)
    }

    fn mathf(
        mathf: &TypeKey,
        name: &str,
        arguments: Vec<SemanticExpression>,
        original: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let parameter_types: Vec<TypeConstraint> = arguments
            .iter()
            .map(|_| TypeConstraint::Float {
                width: 32,
                evidence: original.evidence.clone(),
            })
            .collect();
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(MethodKey::new(mathf.clone(), name)),
                display_name: Arc::from(name),
                receiver: None,
                arguments: Arc::from(arguments),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(parameter_types),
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
            original.ty.clone(),
            original.evidence.clone(),
        ))
    }

    fn single(expression: &SemanticExpression) -> Option<f32> {
        if let SemanticExpressionKind::Constant {
            value: ConstValue::F32(value),
            ..
        } = &expression.kind
        {
            Some(*value)
        } else {
            None
        }
    }
}

impl IStructuredResugaringPass for StructuredMathfPeriodicPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Self::rewrite_core(body, context)
    }
}
