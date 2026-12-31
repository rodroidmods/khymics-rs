//! Port of `Khymics.Decompiler/Semantics/FloatClampFolding.cs`.
//!
//! 把内联的 `[0, 1]` 浮点夹取收成 `Mathf.Clamp01`，一般的两层选择收成 `Mathf.Clamp`，
//! 带 NaN 检查的界收成 `Mathf.Min` / `Max`（或合成 Clamp）。末趟（`exact_min_max`）才把剩下的单侧选择
//! 写回 `Mathf.Min / Max`，并把 NaN 位测写回 `float.IsNaN` / `double.IsNaN`。
//!
//! FLOAT ORDER: no float arithmetic is performed here — only shape matching on
//! selects/comparisons and constant reinterpretation (1.0f bit patterns). The
//! emitted calls preserve operand order exactly as C#.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

fn mathf_type() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Mathf")
}

fn system_math_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Math")
}

/// C# `record FloatClampFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct FloatClampFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct FloatClampFolding;

impl FloatClampFolding {
    /// `exact_min_max`：末趟才把剩下的单侧选择写回 `Mathf.Min / Max`。
    pub fn apply(method: SemanticMethod, exact_min_max: bool) -> FloatClampFoldingResult {
        let definitions = RefCell::new(SemanticDefinitions::collect(&method));
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    let defs = definitions.borrow();
                    Self::rewrite(expression, &defs, &folded)
                });
                // 定义刚认成 Clamp01，后面的使用就得看见它。
                if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && definitions.borrow().contains_key(id)
                {
                    definitions.borrow_mut().insert(*id, value.clone());
                }
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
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

        let clamped = if folded.get() == 0 {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        let mut total_folded = folded.get();
        let result_method = if exact_min_max {
            let after_minmax = Self::rewrite_min_max(clamped, &mut total_folded);
            Self::rewrite_nan_tests(after_minmax, &mut total_folded)
        } else {
            clamped
        };
        FloatClampFoldingResult {
            method: if total_folded == 0 {
                method
            } else {
                result_method
            },
            folded: total_folded,
        }
    }

    /// 夹取都认完之后，剩下的 NaN 位测写回 `float.IsNaN` / `double.IsNaN`。
    fn rewrite_nan_tests(method: SemanticMethod, folded: &mut i32) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut tests = 0i32;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    Self::nan_test(&expression, &definitions).unwrap_or_else(|| expression.clone())
                });
                if next != *statement {
                    changed = true;
                    tests += 1;
                }
                statements.push(next);
            }
            if changed {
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
        *folded += tests;
        if tests == 0 {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn nan_test(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), ">" | "<=" | ">u" | "<=u") {
            return None;
        }
        let mut bits = left.clone();
        while matches!(&bits.kind, SemanticExpressionKind::Unary { operator, .. }
            if matches!(operator.as_ref(), "truncate" | "zero_extend" | "sign_extend" | "cast" | "unsigned_view" | "signed_view"))
        {
            bits = match &bits.kind {
                SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                _ => unreachable!(),
            };
        }

        let derefed = SemanticDefinitions::deref(&bits, definitions);
        let SemanticExpressionKind::Binary {
            operator: mask_op,
            left: mask_left,
            right: mask_right,
        } = &derefed.kind
        else {
            return None;
        };
        if mask_op.as_ref() != "&" {
            return None;
        }
        let (raw_value, mask) = if Self::is_abs_mask(mask_right) {
            (mask_left.clone(), mask_right.clone())
        } else {
            (mask_right.clone(), mask_left.clone())
        };
        let value = Self::unwrap_float_bits(&SemanticDefinitions::deref(&raw_value, definitions));
        let TypeConstraint::Float { width, .. } = &value.ty else {
            return None;
        };
        if !matches!(width, 32 | 64) {
            return None;
        }
        let mask_bits = SemanticConstants::try_int64(&mask)?;
        let infinity_bits = SemanticConstants::try_int64(right)?;
        let expected = if *width == 64 {
            (
                0x7FFF_FFFF_FFFF_FFFFu64 as i64,
                0x7FF0_0000_0000_0000u64 as i64,
            )
        } else {
            (0x7FFF_FFFFi64, 0x7F80_0000i64)
        };
        if (mask_bits, infinity_bits) != expected {
            return None;
        }

        let flag = TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: expression.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let floating = value.ty.clone();
        let is_nan = Self::static_call(
            &TypeKey::new(
                "mscorlib.dll",
                "System",
                if *width == 64 { "Double" } else { "Single" },
            ),
            "IsNaN",
            &value,
            &floating,
            flag.clone(),
            &expression.evidence,
        );
        if matches!(operator.as_ref(), ">" | ">u") {
            Some(is_nan)
        } else {
            Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("!"),
                    operand: is_nan,
                },
                ty: flag,
                evidence: expression.evidence.clone(),
            }))
        }
    }

    fn unwrap_float_bits(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == super::float_bit_pattern_folding::BIT_CAST =>
            {
                operand.clone()
            }
            SemanticExpressionKind::Call {
                method: Some(method),
                arguments,
                ..
            } if matches!(
                method.name.as_ref(),
                "SingleToInt32Bits" | "DoubleToInt64Bits"
            ) && method.declaring_type.namespace.as_ref() == "System"
                && method.declaring_type.name.as_ref() == "BitConverter"
                && arguments.len() == 1 =>
            {
                Arc::new(arguments[0].clone())
            }
            _ => expression.clone(),
        }
    }

    /// 夹取都认完之后，剩下的单侧选择若正好是 `Mathf.Max(a, b)` / `Mathf.Min(a, b)` 的内联形状就写回调用。
    fn rewrite_min_max(method: SemanticMethod, folded: &mut i32) -> SemanticMethod {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let count = Cell::new(0i32);
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let before = count.get();
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    match Self::try_exact_min_max(&expression) {
                        Some(call) => {
                            count.set(count.get() + 1);
                            call
                        }
                        None => expression.clone(),
                    }
                });
                if count.get() != before {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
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
        if count.get() == 0 {
            return method;
        }
        *folded += count.get();
        SemanticReachability::keep_reachable(&method, &rewritten)
    }

    fn try_exact_min_max(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        let SemanticExpressionKind::Binary {
            operator: compare_op,
            left: compare_left,
            right: compare_right,
        } = &arguments[0].kind
        else {
            return None;
        };
        if !matches!(compare_op.as_ref(), "<" | ">") {
            return None;
        }
        let (when_true, when_false) = (&arguments[1], &arguments[2]);

        let floating = matches!(&expression.ty, TypeConstraint::Float { .. });
        let width = if floating {
            match &expression.ty {
                TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => *width,
                _ => return None,
            }
        } else {
            match &expression.ty {
                TypeConstraint::Integer { width, .. }
                    if !Self::is_unsigned(&compare_left.ty)
                        && !Self::is_unsigned(&compare_right.ty) =>
                {
                    *width
                }
                _ => return None,
            }
        };

        let first = Self::normalize(&Arc::new(when_true.clone()), floating, width);
        let second = Self::normalize(&Arc::new(when_false.clone()), floating, width);
        let left = Self::normalize(compare_left, floating, width);
        let right = Self::normalize(compare_right, floating, width);
        let op = if Self::same_exact(&left, &first) && Self::same_exact(&right, &second) {
            compare_op.to_string()
        } else if Self::same_exact(&left, &second) && Self::same_exact(&right, &first) {
            if compare_op.as_ref() == "<" {
                ">".to_string()
            } else {
                "<".to_string()
            }
        } else {
            return None;
        };

        let call_name = if op == ">" { "Max" } else { "Min" };
        // UnityEngine.Mathf 只有 32 位 float / int 重载；64 位 double / long 必须用 System.Math。
        let owner = if width == 64 {
            system_math_type()
        } else {
            mathf_type()
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner, call_name)),
                display_name: Arc::from(call_name),
                receiver: None,
                arguments: Arc::from([(*first).clone(), (*second).clone()]),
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
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn is_unsigned(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        )
    }

    /// 浮点选择里的整数常量是寄存器位型（fmov 搬进来的），按对应宽度解释。
    fn normalize(
        expression: &Arc<SemanticExpression>,
        floating: bool,
        width: i32,
    ) -> Arc<SemanticExpression> {
        if !floating
            || !matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. } if !matches!(value, ConstValue::F32(_) | ConstValue::F64(_)))
        {
            return expression.clone();
        }
        if width == 64 {
            if let Some(raw_bits) = SemanticConstants::try_int64(expression) {
                let d = f64::from_bits(raw_bits as u64);
                if d.is_finite() {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::F64(d),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Float {
                            width: 64,
                            evidence: expression.evidence.clone(),
                        },
                        evidence: expression.evidence.clone(),
                    });
                }
            }
            return expression.clone();
        }
        if width == 32
            && let Some(value) = Self::try_float_bits(expression)
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F32(value),
                    written_to_register: false,
                },
                ty: TypeConstraint::Float {
                    width: 32,
                    evidence: expression.evidence.clone(),
                },
                evidence: expression.evidence.clone(),
            });
        }
        expression.clone()
    }

    fn same_exact(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => Self::try_double(a).is_some_and(|x| {
                Self::try_double(b).is_some_and(|y| {
                    x == y && (x != 0.0 || x.is_sign_positive() == y.is_sign_positive())
                })
            }),
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    is_static: sa,
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    is_static: sb,
                },
            ) => {
                ka == kb
                    && sa == sb
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a2), Some(b2)) => Self::same_exact(a2, b2),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    fn rewrite(
        expression: Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        // 读一个局部不是夹取发生的地方：只在 select 本身出现处改写。
        if matches!(&expression.kind, SemanticExpressionKind::Local { .. }) {
            return expression;
        }

        if let Some(nan_aware) = Self::try_nan_aware_clamp(&expression, definitions) {
            folded.set(folded.get() + 1);
            return nan_aware;
        }
        if let Some(kept) = Self::try_already_in_range(&expression, definitions) {
            folded.set(folded.get() + 1);
            return kept;
        }
        match Self::try_clamp01(&expression, definitions) {
            Some(clamp) => {
                folded.set(folded.get() + 1);
                clamp
            }
            None => expression,
        }
    }

    fn try_already_in_range(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let (condition, when_true, when_false) = Self::try_select(expression, definitions)?;
        let (compared, op, bound) = Self::try_compare(&condition, definitions)?;
        if !Self::is_clamp01(&when_false, definitions)
            || !Self::same(&compared, &when_false, definitions)
        {
            return None;
        }
        if Self::is_less(&op) && Self::try_zero(&bound) && Self::try_zero(&when_true) {
            return Some(when_false);
        }
        if Self::is_greater(&op) && Self::try_unit(&bound) && Self::try_unit(&when_true) {
            return Some(when_false);
        }
        None
    }

    fn is_clamp01(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Call {
            display_name,
            receiver,
            arguments,
            method,
            ..
        } = &derefed.kind
        else {
            return false;
        };
        if display_name.as_ref() != "Clamp01" || receiver.is_some() || arguments.len() != 1 {
            return false;
        }
        match method {
            None => true,
            Some(method) => {
                let owner = &method.declaring_type;
                (owner.name.as_ref() == "Mathf" && owner.namespace.as_ref() == "UnityEngine")
                    || (matches!(owner.name.as_ref(), "Math" | "MathF")
                        && owner.namespace.as_ref() == "System")
            }
        }
    }

    /// `select(NaN(x) || x > hi, hi, x)` 是 `Min`，`select(NaN(x) || x < lo, lo, x)` 是 `Max`。
    /// 被夹的值本身又是另一方向的同形选择时，合成 `Clamp`。
    fn try_nan_aware_clamp(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let (value, bound, is_low) = Self::try_nan_bound(expression, definitions)?;
        if let Some((inner, inner_bound, inner_is_low)) =
            Self::try_opposite_bound(&value, definitions)
            && is_low != inner_is_low
            && !Self::same(&bound, &inner_bound, definitions)
        {
            let (low, high) = if is_low {
                (bound.clone(), inner_bound.clone())
            } else {
                (inner_bound.clone(), bound.clone())
            };
            return Some(if Self::try_zero(&low) && Self::try_unit(&high) {
                Self::clamp01_call(&inner, expression)
            } else {
                Self::clamp_call(&inner, &low, &high, expression)
            });
        }

        Some(if is_low {
            Self::min_max_call("Max", &value, &bound, expression)
        } else {
            Self::min_max_call("Min", &value, &bound, expression)
        })
    }

    fn try_opposite_bound(
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, bool)> {
        let derefed = SemanticDefinitions::deref(value, definitions);
        if let Some((inner, inner_bound, inner_is_low)) = Self::try_nan_bound(&derefed, definitions)
        {
            return Some((inner, inner_bound, inner_is_low));
        }
        if let SemanticExpressionKind::Call {
            display_name,
            arguments,
            limited_argument,
            ..
        } = &derefed.kind
            && arguments.len() == 2
            && matches!(display_name.as_ref(), "Min" | "Max")
        {
            // 选择收成的 Min / Max 按真臂在前排，被限的值不一定是第 0 个。
            let limited = limited_argument.unwrap_or(0) as usize;
            if limited > 1 {
                return None;
            }
            return Some((
                Arc::new(arguments[limited].clone()),
                Arc::new(arguments[1 - limited].clone()),
                display_name.as_ref() == "Max",
            ));
        }
        None
    }

    fn try_nan_bound(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, bool)> {
        let (condition, when_true, when_false) = Self::try_select(expression, definitions)?;
        let (left, op, right) = Self::try_relational(&condition, definitions)?;

        // 真臂是界、假臂是被夹的值：低于界时取界就是下界。
        if Self::same(&when_false, &left, definitions)
            && Self::same_bound(&when_true, &right, definitions)
            && Self::is_less(&op)
        {
            return (!Self::same(&left, &right, definitions))
                .then(|| (left.clone(), right.clone(), true));
        }
        if Self::same(&when_false, &left, definitions)
            && Self::same_bound(&when_true, &right, definitions)
            && Self::is_greater(&op)
        {
            return (!Self::same(&left, &right, definitions))
                .then(|| (left.clone(), right.clone(), false));
        }
        if Self::same(&when_false, &right, definitions)
            && Self::same_bound(&when_true, &left, definitions)
            && Self::is_greater(&op)
        {
            return (!Self::same(&right, &left, definitions))
                .then(|| (right.clone(), left.clone(), true));
        }
        if Self::same(&when_false, &right, definitions)
            && Self::same_bound(&when_true, &left, definitions)
            && Self::is_less(&op)
        {
            return (!Self::same(&right, &left, definitions))
                .then(|| (right.clone(), left.clone(), false));
        }
        None
    }

    /// 条件必须带 NaN/无序检查。普通 `x > 1 ? 1 : x` 在 NaN 上留下 x，不是 `Min`，这里不收。
    fn try_relational(
        condition: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, String, Arc<SemanticExpression>)> {
        let current = SemanticDefinitions::deref(condition, definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "||" | "|")
        {
            if let Some(nan) = Self::is_nan_test(left, definitions)
                && let Some((cmp_left, op, cmp_right)) = Self::try_compare(right, definitions)
                && (Self::same(&nan, &cmp_left, definitions)
                    || Self::same(&nan, &cmp_right, definitions))
            {
                return Some((cmp_left, op, cmp_right));
            }
            if let Some(nan) = Self::is_nan_test(right, definitions)
                && let Some((cmp_left, op, cmp_right)) = Self::try_compare(left, definitions)
                && (Self::same(&nan, &cmp_left, definitions)
                    || Self::same(&nan, &cmp_right, definitions))
            {
                return Some((cmp_left, op, cmp_right));
            }
            return None;
        }
        Self::try_unordered_less(&current, definitions)
    }

    fn is_nan_test(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = SemanticDefinitions::deref(expression, definitions);
        let mut negated = false;
        if matches!(&current.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!")
        {
            negated = true;
            if let SemanticExpressionKind::Unary { operand, .. } = &current.kind {
                current = SemanticDefinitions::deref(operand, definitions);
            }
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        let value = Self::try_masked_abs(left, definitions)?;
        if !Self::is_inf_bits(right) {
            return None;
        }
        // `(absBits <= +Inf)` 为真表示不是 NaN；严格 `absBits > +Inf`（或 `!(absBits <= +Inf)`）才是 NaN。
        let is_nan = if negated {
            operator.as_ref() == "<="
        } else {
            operator.as_ref() == ">"
        };
        is_nan.then_some(value)
    }

    /// `mi(select(isFinite(x), compare.f(x, bound), 8))`。8 是 N=1，无序时 mi 成立。
    fn try_unordered_less(
        condition: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, String, Arc<SemanticExpression>)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &condition.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.condition.mi" || arguments.len() != 1 {
            return None;
        }
        let flags = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: select_name,
            arguments: select_args,
            ..
        } = &flags.kind
        else {
            return None;
        };
        if select_name.as_ref() != "ssa.select" || select_args.len() != 3 {
            return None;
        }
        if !Self::is_nzcv_negative(&Arc::new(select_args[2].clone())) {
            return None;
        }
        let finite_value = Self::is_finite_test(&Arc::new(select_args[0].clone()), definitions)?;
        let compared = SemanticDefinitions::deref(&Arc::new(select_args[1].clone()), definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &compared.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "compare.f" | "compare") {
            return None;
        }
        if !Self::same(&finite_value, left, definitions)
            && !Self::same(&finite_value, right, definitions)
        {
            return None;
        }
        Some((left.clone(), "<".to_string(), right.clone()))
    }

    fn is_finite_test(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let current = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<=" | "<") {
            return None;
        }
        let value = Self::try_masked_abs(left, definitions)?;
        Self::is_inf_bits(right).then_some(value)
    }

    fn try_masked_abs(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let current = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        if Self::is_abs_mask(right) {
            Some(left.clone())
        } else if Self::is_abs_mask(left) {
            Some(right.clone())
        } else {
            None
        }
    }

    fn is_abs_mask(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        match value {
            ConstValue::I32(bits) => *bits == 0x7FFF_FFFF,
            ConstValue::U32(bits) => *bits == 0x7FFF_FFFF,
            ConstValue::I64(bits) => matches!(*bits, 0x7FFF_FFFF | 0x7FFF_FFFF_FFFF_FFFFi64),
            ConstValue::U64(bits) => matches!(*bits, 0x7FFF_FFFF | 0x7FFF_FFFF_FFFF_FFFF),
            _ => false,
        }
    }

    fn is_inf_bits(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        match value {
            ConstValue::I32(bits) => *bits == 0x7F80_0000,
            ConstValue::U32(bits) => *bits == 0x7F80_0000,
            ConstValue::I64(bits) => matches!(*bits, 0x7F80_0000 | 0x7FF0_0000_0000_0000),
            ConstValue::U64(bits) => matches!(*bits, 0x7F80_0000 | 0x7FF0_0000_0000_0000),
            _ => false,
        }
    }

    fn is_nzcv_negative(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        matches!(
            value,
            ConstValue::I32(8) | ConstValue::U32(8) | ConstValue::I64(8) | ConstValue::U64(8)
        )
    }

    fn min_max_call(
        name: &str,
        value: &Arc<SemanticExpression>,
        bound: &Arc<SemanticExpression>,
        origin: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        Arc::new(call_expr(
            MethodKey::new(mathf_type(), name),
            name,
            vec![(**value).clone(), (**bound).clone()],
            if matches!(&origin.ty, TypeConstraint::Float { .. }) {
                origin.ty.clone()
            } else {
                TypeConstraint::Float {
                    width: 32,
                    evidence: origin.evidence.clone(),
                }
            },
            &origin.evidence,
            vec![],
        ))
    }

    fn clamp_call(
        value: &Arc<SemanticExpression>,
        low: &Arc<SemanticExpression>,
        high: &Arc<SemanticExpression>,
        origin: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        Arc::new(call_expr(
            MethodKey::new(mathf_type(), "Clamp"),
            "Clamp",
            vec![(**value).clone(), (**low).clone(), (**high).clone()],
            if matches!(&origin.ty, TypeConstraint::Float { .. }) {
                origin.ty.clone()
            } else {
                TypeConstraint::Float {
                    width: 32,
                    evidence: origin.evidence.clone(),
                }
            },
            &origin.evidence,
            vec![],
        ))
    }

    fn clamp01_call(
        value: &Arc<SemanticExpression>,
        origin: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        Arc::new(call_expr(
            MethodKey::new(mathf_type(), "Clamp01"),
            "Clamp01",
            vec![(**value).clone()],
            if matches!(&origin.ty, TypeConstraint::Float { .. }) {
                origin.ty.clone()
            } else {
                TypeConstraint::Float {
                    width: 32,
                    evidence: origin.evidence.clone(),
                }
            },
            &origin.evidence,
            vec![],
        ))
    }

    fn try_clamp01(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let (condition, when_true, when_false) = Self::try_select(expression, definitions)?;

        if let Some((compared, op, bound)) = Self::try_compare(&condition, definitions)
            && Self::try_zero(&bound)
            && Self::is_less(&op)
            && Self::try_zero(&when_true)
            && Self::try_high_clamp(&when_false, &compared, definitions)
        {
            return Some(Self::clamp01_call(&compared, expression));
        }

        if let Some((compared, op, bound)) = Self::try_compare(&condition, definitions)
            && Self::try_unit(&bound)
            && Self::is_greater(&op)
            && Self::try_unit(&when_true)
            && Self::try_low_clamp(&when_false, &compared, definitions)
        {
            return Some(Self::clamp01_call(&compared, expression));
        }

        Self::try_clamp(expression, &condition, &when_true, &when_false, definitions)
    }

    /// 一般的 `Mathf.Clamp(value, min, max)`：两层 csel，哪个界是 min 由比较方向定。
    fn try_clamp(
        expression: &Arc<SemanticExpression>,
        condition: &Arc<SemanticExpression>,
        when_true: &Arc<SemanticExpression>,
        when_false: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let (value, outer_bound, outer_is_low, rest) =
            Self::try_bound_arm(condition, when_true, when_false, definitions)?;
        let (inner_condition, inner_true, inner_false) = Self::try_select(&rest, definitions)?;
        let (inner_value, inner_bound, inner_is_low, inner_rest) =
            Self::try_bound_arm(&inner_condition, &inner_true, &inner_false, definitions)?;
        if outer_is_low == inner_is_low
            || !Self::same(&value, &inner_value, definitions)
            || !Self::same(&inner_rest, &value, definitions)
            || Self::same(&outer_bound, &inner_bound, definitions)
        {
            return None;
        }

        let (low, high) = if outer_is_low {
            (outer_bound.clone(), inner_bound.clone())
        } else {
            (inner_bound.clone(), outer_bound.clone())
        };
        let value_type = if matches!(
            &value.ty,
            TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
        ) {
            value.ty.clone()
        } else if matches!(
            &expression.ty,
            TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
        ) {
            expression.ty.clone()
        } else {
            TypeConstraint::Float {
                width: 32,
                evidence: expression.evidence.clone(),
            }
        };
        Some(Arc::new(call_expr(
            MethodKey::new(mathf_type(), "Clamp"),
            "Clamp",
            vec![(*value).clone(), (*low).clone(), (*high).clone()],
            value_type,
            &expression.evidence,
            vec![],
        )))
    }

    /// `select(value ∘ bound, a, b)` 里恰有一臂就是 bound：给出被夹的 value、那个界、它是下界还是上界，以及另一臂。
    fn try_bound_arm(
        condition: &Arc<SemanticExpression>,
        when_true: &Arc<SemanticExpression>,
        when_false: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        bool,
        Arc<SemanticExpression>,
    )> {
        let (left, mut op, right) = Self::try_compare(condition, definitions)?;

        let (value, bound, bound_when_true) = if Self::same(when_true, &right, definitions)
            && !Self::same(when_false, &right, definitions)
        {
            (left.clone(), right.clone(), true)
        } else if Self::same(when_false, &right, definitions)
            && !Self::same(when_true, &right, definitions)
        {
            (left.clone(), right.clone(), false)
        } else if Self::same(when_true, &left, definitions)
            && !Self::same(when_false, &left, definitions)
        {
            op = Self::flip(&op);
            (right.clone(), left.clone(), true)
        } else if Self::same(when_false, &left, definitions)
            && !Self::same(when_true, &left, definitions)
        {
            op = Self::flip(&op);
            (right.clone(), left.clone(), false)
        } else {
            return None;
        };

        // 界被选中的条件：value op bound（在 true 臂）或其否定（在 false 臂）。value 低于界时选界 → 下界。
        let chosen_when_below = Self::is_less(&op) == bound_when_true;
        let rest = if bound_when_true {
            when_false.clone()
        } else {
            when_true.clone()
        };
        (!matches!(&value.kind, SemanticExpressionKind::Constant { .. }))
            .then(|| (value, bound, chosen_when_below, rest))
    }

    fn flip(op: &str) -> String {
        match op {
            "<" => ">".to_string(),
            "<=" => ">=".to_string(),
            ">" => "<".to_string(),
            ">=" => "<=".to_string(),
            _ => op.to_string(),
        }
    }

    fn try_low_clamp(
        expression: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let (condition, when_true, when_false) = match Self::try_select(
            &SemanticDefinitions::deref(expression, definitions),
            definitions,
        ) {
            Some(parts) => parts,
            None => return false,
        };
        if let Some((compared, op, bound)) = Self::try_compare(&condition, definitions) {
            return Self::same(&compared, value, definitions)
                && Self::try_zero(&bound)
                && Self::is_less(&op)
                && Self::try_zero(&when_true)
                && Self::same(&when_false, value, definitions);
        }
        false
    }

    fn try_high_clamp(
        expression: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        // clang 把 `value > 1 ? 1 : value` 那一层并成一条 fminnm（Mathf.Min(value, 1f)），只剩下界的 csel。
        if let SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } = &derefed.kind
            && display_name.as_ref() == "Min"
            && arguments.len() == 2
            && ((Self::try_unit(&Arc::new(arguments[1].clone()))
                && Self::same(&Arc::new(arguments[0].clone()), value, definitions))
                || (Self::try_unit(&Arc::new(arguments[0].clone()))
                    && Self::same(&Arc::new(arguments[1].clone()), value, definitions)))
        {
            return true;
        }

        // 只有一侧夹取（`x < 0 ? 0 : x`）是 Mathf.Max(0, x)，不是 Clamp01。
        let Some((condition, when_true, when_false)) = Self::try_select(&derefed, definitions)
        else {
            return false;
        };
        let Some((compared, op, bound)) = Self::try_compare(&condition, definitions) else {
            return false;
        };
        Self::same(&compared, value, definitions)
            && Self::try_unit(&bound)
            && Self::is_greater(&op)
            && Self::try_unit(&when_true)
            && Self::same(&when_false, value, definitions)
    }

    fn try_select(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    )> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &derefed.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        let mut condition = Arc::new(arguments[0].clone());
        let mut when_true = Arc::new(arguments[1].clone());
        let mut when_false = Arc::new(arguments[2].clone());
        // `!(v < 0) ? a : b` 与 `v < 0 ? b : a` 选的是同一颗：条件折叠常留下取反的写法。
        while matches!(&condition.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!")
        {
            condition = match &condition.kind {
                SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                _ => unreachable!(),
            };
            std::mem::swap(&mut when_true, &mut when_false);
        }
        Some((condition, when_true, when_false))
    }

    fn try_compare(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, String, Arc<SemanticExpression>)> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &derefed.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") {
            return None;
        }
        Some((left.clone(), operator.to_string(), right.clone()))
    }

    fn is_greater(op: &str) -> bool {
        matches!(op, ">" | ">=")
    }

    fn is_less(op: &str) -> bool {
        matches!(op, "<" | "<=")
    }

    fn same_bound(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if Self::same(left, right, definitions) {
            return true;
        }
        if (Self::try_unit(left) && Self::try_unit(right))
            || (Self::try_zero(left) && Self::try_zero(right))
        {
            return true;
        }
        Self::try_float_bits(left)
            .is_some_and(|first| Self::try_float_bits(right).is_some_and(|second| first == second))
    }

    fn try_float_bits(expression: &Arc<SemanticExpression>) -> Option<f32> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        match value {
            ConstValue::F32(number) => Some(*number),
            ConstValue::F64(number) if *number >= f32::MIN as f64 && *number <= f32::MAX as f64 => {
                Some(*number as f32)
            }
            ConstValue::I32(bits) => Some(f32::from_bits(*bits as u32)),
            ConstValue::U32(bits) => Some(f32::from_bits(*bits)),
            ConstValue::I64(bits) if *bits >= i32::MIN as i64 && *bits <= u32::MAX as i64 => {
                Some(f32::from_bits(*bits as u32))
            }
            ConstValue::U64(bits) if *bits <= u32::MAX as u64 => Some(f32::from_bits(*bits as u32)),
            _ => None,
        }
    }

    fn same(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let a = SemanticDefinitions::deref(left, definitions);
        let b = SemanticDefinitions::deref(right, definitions);
        if a == b {
            return true;
        }

        // 同宽的同一运算、两边逐项相同（常数定型可不同）；可交换的两边对调也算。
        if let (
            SemanticExpressionKind::Binary {
                operator: oa,
                left: la,
                right: ra,
            },
            SemanticExpressionKind::Binary {
                operator: ob,
                left: lb,
                right: rb,
            },
        ) = (&a.kind, &b.kind)
            && oa == ob
            && Self::same_width(&a.ty, &b.ty)
            && ((Self::same(la, lb, definitions) && Self::same(ra, rb, definitions))
                || (matches!(oa.as_ref(), "+" | "*" | "+f" | "*f")
                    && Self::same(la, rb, definitions)
                    && Self::same(ra, lb, definitions)))
        {
            return true;
        }

        // 同一次 Clamp01 写了两遍，Evidence 不同，record 相等对不上。
        if let (
            SemanticExpressionKind::Call {
                display_name: da,
                arguments: aa,
                ..
            },
            SemanticExpressionKind::Call {
                display_name: db,
                arguments: ab,
                ..
            },
        ) = (&a.kind, &b.kind)
            && da == db
            && aa.len() == ab.len()
            && aa
                .iter()
                .zip(ab.iter())
                .all(|(x, y)| Self::same(&Arc::new(x.clone()), &Arc::new(y.clone()), definitions))
        {
            return true;
        }

        // 同一个界在两处的定型不同：按数值比。
        if let (
            SemanticExpressionKind::Constant { value: x, .. },
            SemanticExpressionKind::Constant { value: y, .. },
        ) = (&a.kind, &b.kind)
        {
            return Self::try_double(x)
                .is_some_and(|dx| Self::try_double(y).is_some_and(|dy| dx == dy));
        }
        false
    }

    fn same_width(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::Integer { width: wa, .. },
                TypeConstraint::Integer { width: wb, .. },
            ) => wa == wb,
            (TypeConstraint::Float { width: wa, .. }, TypeConstraint::Float { width: wb, .. }) => {
                wa == wb
            }
            _ => false,
        }
    }

    fn try_double(value: &ConstValue) -> Option<f64> {
        match value {
            ConstValue::F32(v) => Some(*v as f64),
            ConstValue::F64(v) => Some(*v),
            ConstValue::I8(v) => Some(*v as f64),
            ConstValue::U8(v) => Some(*v as f64),
            ConstValue::I16(v) => Some(*v as f64),
            ConstValue::U16(v) => Some(*v as f64),
            ConstValue::I32(v) => Some(*v as f64),
            ConstValue::U32(v) => Some(*v as f64),
            ConstValue::I64(v) => Some(*v as f64),
            ConstValue::U64(v) => Some(*v as f64),
            _ => None,
        }
    }

    fn try_zero(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        matches!(
            value,
            ConstValue::I32(0)
                | ConstValue::I64(0)
                | ConstValue::U64(0)
                | ConstValue::F32(0.0)
                | ConstValue::F64(0.0)
        )
    }

    fn try_unit(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        const SINGLE_ONE_BITS: u32 = 0x3F80_0000;
        const DOUBLE_ONE_BITS: u64 = 0x3FF0_0000_0000_0000;
        match value {
            ConstValue::F32(v) => *v == 1.0,
            ConstValue::F64(v) => *v == 1.0,
            ConstValue::I32(1) | ConstValue::I64(1) | ConstValue::U64(1) => true,
            ConstValue::U32(bits) => *bits == SINGLE_ONE_BITS,
            ConstValue::I32(bits) => *bits as u32 == SINGLE_ONE_BITS,
            ConstValue::I64(bits) => {
                *bits as u64 == SINGLE_ONE_BITS as u64 || *bits as u64 == DOUBLE_ONE_BITS
            }
            ConstValue::U64(bits) => *bits == SINGLE_ONE_BITS as u64 || *bits == DOUBLE_ONE_BITS,
            _ => false,
        }
    }

    fn static_call(
        owner: &TypeKey,
        name: &str,
        argument: &Arc<SemanticExpression>,
        parameter: &TypeConstraint,
        result: TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(call_expr(
            MethodKey::new(owner.clone(), name),
            name,
            vec![(**argument).clone()],
            result,
            evidence,
            vec![parameter.clone()],
        ))
    }
}

fn call_expr(
    method: MethodKey,
    display_name: &str,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
    parameter_types: Vec<TypeConstraint>,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: Some(method),
            display_name: Arc::from(display_name),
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
        ty,
        evidence: evidence.clone(),
    }
}
