//! Port of `Khymics.Decompiler/Structuring/StructuredForIteratorTypingPass.cs` (580 lines):
//! 把计数 `for` 的循环变量收成整数。
//!
//! il2cpp（2020–6000）把 `for (int i = 0; i < n; i++)` 编进 64 位寄存器，
//! SSA 再和别的宽度并成 Conflict。发射层看到 `object i`，步进就只能写成
//! `i = (long)((long)i + 1L)`，C# 也不能对 object 做 `i++`。
//!
//! 判据只看循环自己：初值是整数、条件是整数上界（Length / GetValues / 整型局部）、
//! 步进是 ±1。不猜脚本、不改已经是托管类型的迭代器。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

use crate::semantics::semantic_constants::SemanticConstants;

/// C# `StructuredForIteratorTypingPass : IStructuredResugaringPass`。
pub struct StructuredForIteratorTypingPass;

impl Default for StructuredForIteratorTypingPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredForIteratorTypingPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredForIteratorTypingPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut integers: HashMap<i32, TypeConstraint> = HashMap::new();
        Self::collect(&body, &mut integers);
        if integers.is_empty() {
            return body;
        }
        Box::new(Self::apply_statement(&body, &integers))
    }
}

fn integer_type(
    width: i32,
    signedness: Signedness,
    evidence: khymics_core::evidence::EvidenceSet,
) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence,
        is_character: false,
        is_zero_literal: false,
    }
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

impl StructuredForIteratorTypingPass {
    fn collect(statement: &StructuredStatement, integers: &mut HashMap<i32, TypeConstraint>) {
        match statement {
            StructuredStatement::For {
                initializer, body, ..
            } => {
                let matched = (|| {
                    let SemanticStatementKind::Assign { target, .. } = &initializer.kind else {
                        return None;
                    };
                    let iterator_id = local_id(target)?;
                    // target 本身（owned 面）在 TryIntegerCounter 里按引用读即可。
                    Self::try_integer_counter(statement, target, iterator_id)
                })();
                if let Some(integer) = matched
                    && let SemanticStatementKind::Assign { target, .. } = &initializer.kind
                    && let Some(iterator_id) = local_id(target)
                {
                    integers.entry(iterator_id).or_insert(integer);
                }
                Self::collect(body, integers);
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect(child, integers);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect(then, integers);
                if let Some(otherwise) = otherwise {
                    Self::collect(otherwise, integers);
                }
            }
            StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
                Self::collect(body, integers);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        Self::collect(body, integers);
                    }
                }
                Self::collect(default, integers);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect(body, integers);
                Self::collect(handler, integers);
            }
            _ => {}
        }
    }

    fn try_integer_counter(
        loop_statement: &StructuredStatement,
        iterator: &SemanticExpression,
        iterator_id: i32,
    ) -> Option<TypeConstraint> {
        let StructuredStatement::For {
            initializer,
            condition,
            iterator: iterator_stmt,
            ..
        } = loop_statement
        else {
            return None;
        };
        if Self::is_non_countable(&iterator.ty) {
            return None;
        }
        let SemanticStatementKind::Assign {
            value: init_value, ..
        } = &initializer.kind
        else {
            return None;
        };
        if !Self::is_integer_value(init_value) {
            return None;
        }
        let SemanticStatementKind::Assign {
            value: step_value, ..
        } = &iterator_stmt.kind
        else {
            return None;
        };
        if !Self::is_unit_step_value(step_value, iterator_id) {
            return None;
        }
        let bound = Self::try_integer_bound(condition, iterator_id)?;
        if let TypeConstraint::Integer { width: 32, .. } = iterator.ty {
            return Some(iterator.ty.clone());
        }
        // ARM64 把 int 循环变量放进 X 寄存器。上界是 CLR 的 Length/Count
        // （或 Length - 1）时，源码就是 32 位；真正的 long 上界保持 64。
        let width = match &bound {
            TypeConstraint::Integer { width: 64, .. } => 64,
            _ => 32,
        };
        Some(integer_type(
            width,
            Signedness::Signed,
            iterator.evidence.clone(),
        ))
    }

    /// <summary>
    /// 指针、浮点、托管对象上的 for 不是 C# 计数循环。已经是枚举的迭代器
    /// 也不改——源码就是 <c>for (E e = …)</c>。
    /// </summary>
    fn is_non_countable(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedValue { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::Float { .. }
        )
    }

    fn is_integer_value(expression: &SemanticExpression) -> bool {
        let peeled = Self::peel(expression);
        // 原文第一支是 C# 的 `Constant{Value: byte|sbyte|...}` 模式；Rust 侧
        // ConstValue 的整数诸变体即其等价面。
        let is_int_constant = matches!(
            &peeled.kind,
            SemanticExpressionKind::Constant { value, .. }
                if matches!(
                    value,
                    khymics_core::ir::ConstValue::I8(_)
                        | khymics_core::ir::ConstValue::I16(_)
                        | khymics_core::ir::ConstValue::I32(_)
                        | khymics_core::ir::ConstValue::I64(_)
                        | khymics_core::ir::ConstValue::U8(_)
                        | khymics_core::ir::ConstValue::U16(_)
                        | khymics_core::ir::ConstValue::U32(_)
                        | khymics_core::ir::ConstValue::U64(_)
                )
        );
        is_int_constant
            || matches!(&peeled.ty, TypeConstraint::Integer { width, .. } if *width != 1)
            || matches!(&peeled.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    #[allow(dead_code)] // C# 具名面保留（正文经 is_unit_step_value 走同一逻辑）
    fn is_unit_step(iterator: &SemanticStatement, local_id_value: i32) -> bool {
        let SemanticStatementKind::Assign { value, .. } = &iterator.kind else {
            return false;
        };
        Self::is_unit_step_value(value, local_id_value)
    }

    fn is_unit_step_value(value: &Arc<SemanticExpression>, local_id_value: i32) -> bool {
        let peeled_value = Self::peel(value);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled_value.kind
        else {
            return false;
        };
        let left = Self::peel(left);
        let right = Self::peel(right);
        (operator.as_ref() == "+"
            && ((Self::is_local(&left, local_id_value) && Self::is_one(&right))
                || (Self::is_one(&left) && Self::is_local(&right, local_id_value))))
            || (operator.as_ref() == "-"
                && Self::is_local(&left, local_id_value)
                && Self::is_one(&right))
    }

    fn try_integer_bound(
        condition: &SemanticExpression,
        iterator_id: i32,
    ) -> Option<TypeConstraint> {
        let peeled_condition = Self::peel(condition);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled_condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") {
            return None;
        }
        let left = Self::peel(left);
        let right = Self::peel(right);
        if Self::is_local(&left, iterator_id) && !Self::uses_local(&right, iterator_id) {
            let bound = Self::count_like_type(&right).unwrap_or_else(|| right.ty.clone());
            return Self::is_integer_bound(&right).then_some(bound);
        }
        if Self::is_local(&right, iterator_id) && !Self::uses_local(&left, iterator_id) {
            let bound = Self::count_like_type(&left).unwrap_or_else(|| left.ty.clone());
            return Self::is_integer_bound(&left).then_some(bound);
        }
        None
    }

    fn is_integer_bound(expression: &SemanticExpression) -> bool {
        let peeled = Self::peel(expression);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && matches!(operator.as_ref(), "+" | "-")
        {
            if Self::is_integer_literal(right) {
                return Self::is_integer_bound(left);
            }
            if operator.as_ref() == "+" && Self::is_integer_literal(left) {
                return Self::is_integer_bound(right);
            }
        }
        if Self::count_like_type(&peeled).is_some() {
            return true;
        }
        if matches!(&peeled.ty, TypeConstraint::Integer { width, .. } if *width != 1) {
            return true;
        }
        if matches!(&peeled.kind, SemanticExpressionKind::Call { display_name, .. } if display_name.as_ref() == "GetValues")
        {
            return true;
        }
        if matches!(peeled.kind, SemanticExpressionKind::Constant { .. }) {
            return true;
        }
        // C# 原文尾支：`Local or Parameter && (Integer{not 1} or Unknown or Conflict)`，
        // 运算符优先级使后三项实际不限于 Local/Parameter；逐字保留该形状。
        (matches!(
            &peeled.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) && matches!(&peeled.ty, TypeConstraint::Integer { width, .. } if *width != 1))
            || matches!(
                peeled.ty,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            )
    }

    /// <summary>
    /// <c>s.Length</c> / <c>list.Count</c> 在 CLR 里是 Int32。ARM64 把
    /// <c>i &lt; Length - 1</c> 算成 i64 并不改变上界是 32 位计数。
    /// </summary>
    fn count_like_type(expression: &SemanticExpression) -> Option<TypeConstraint> {
        let peeled = Self::peel(expression);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && matches!(operator.as_ref(), "+" | "-")
        {
            if Self::is_integer_literal(right) {
                return Self::count_like_type(left);
            }
            if operator.as_ref() == "+" && Self::is_integer_literal(left) {
                return Self::count_like_type(right);
            }
        }
        if matches!(&peeled.kind, SemanticExpressionKind::Call { display_name, .. }
            if matches!(display_name.as_ref(), "get_Length" | "get_Count" | "Length" | "Count"))
        {
            return Some(integer_type(
                32,
                Signedness::Signed,
                peeled.evidence.clone(),
            ));
        }
        if matches!(&peeled.kind, SemanticExpressionKind::Field { key, .. }
            if matches!(key.name.as_ref(), "Length" | "Count" | "_size"))
        {
            return Some(integer_type(
                32,
                Signedness::Signed,
                peeled.evidence.clone(),
            ));
        }
        match &peeled.ty {
            TypeConstraint::Integer { width, .. } if *width != 1 => Some(peeled.ty.clone()),
            _ => None,
        }
    }

    fn is_integer_literal(expression: &SemanticExpression) -> bool {
        let peeled = Self::peel(expression);
        matches!(&peeled.kind, SemanticExpressionKind::Constant { value, .. }
            if SemanticConstants::try_int64_value(value).is_some())
    }

    fn is_local(expression: &SemanticExpression, id: i32) -> bool {
        local_id(expression) == Some(id)
    }

    fn is_one(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
            if SemanticConstants::try_int64_value(value) == Some(1))
    }

    fn uses_local(expression: &SemanticExpression, id: i32) -> bool {
        for node in CoreWalk::all(Some(&Arc::new(expression.clone()))) {
            if local_id(&node) == Some(id) {
                return true;
            }
        }
        false
    }

    fn peel(expression: &SemanticExpression) -> SemanticExpression {
        // 返回 owned 剥离结果；调用方按引用读即可（不回写）。
        peel_owned(&Arc::new(expression.clone()))
    }

    fn is_integer_conversion(op: &str) -> bool {
        matches!(
            op,
            "truncate" | "zero_extend" | "sign_extend" | "int_convert" | "uint_convert" | "cast"
        )
    }

    /// <summary>
    /// 步进 <c>i + 1</c> 的结果常停在 Conflict。发射层拿这个类型决定能不能写成
    /// <c>i++</c>，必须跟迭代器一起收成整数。
    /// </summary>
    fn keeps_wide_arithmetic(
        operator: &str,
        ty: &TypeConstraint,
        left: &SemanticExpression,
        right: &SemanticExpression,
        integers: &HashMap<i32, TypeConstraint>,
    ) -> bool {
        matches!(operator, "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>")
            && matches!(ty, TypeConstraint::Integer { width: 64, .. })
            && (Self::narrowed_iterator(left, integers) || Self::narrowed_iterator(right, integers))
    }

    fn narrowed_iterator(
        operand: &SemanticExpression,
        integers: &HashMap<i32, TypeConstraint>,
    ) -> bool {
        let peeled = Self::peel(operand);
        let Some(id) = local_id(&peeled) else {
            return false;
        };
        matches!(integers.get(&id), Some(TypeConstraint::Integer { width, .. }) if *width < 64)
    }

    fn widened(
        operand: Arc<SemanticExpression>,
        ty: &TypeConstraint,
        integers: &HashMap<i32, TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        if local_id(&operand).is_some_and(|id| {
            matches!(integers.get(&id), Some(TypeConstraint::Integer { width, .. }) if *width < 64)
        }) {
            let evidence = operand_evidence(&operand);
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("sign_extend"),
                    operand,
                },
                ty.clone(),
                evidence,
            ))
        } else {
            operand
        }
    }

    fn retyped_arithmetic(
        operator: &str,
        ty: &TypeConstraint,
        left: &SemanticExpression,
        right: &SemanticExpression,
        integers: &HashMap<i32, TypeConstraint>,
    ) -> TypeConstraint {
        if !matches!(
            operator,
            "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>"
        ) || matches!(
            ty,
            TypeConstraint::NativePointer { .. } | TypeConstraint::ManagedByRef { .. }
        ) {
            return ty.clone();
        }
        let peeled_left = Self::peel(left);
        if let Some(id) = local_id(&peeled_left)
            && let Some(from_left) = integers.get(&id)
        {
            return from_left.clone();
        }
        let peeled_right = Self::peel(right);
        if let Some(id) = local_id(&peeled_right)
            && let Some(from_right) = integers.get(&id)
        {
            return from_right.clone();
        }
        ty.clone()
    }

    fn apply_block(
        block: &StructuredStatement,
        integers: &HashMap<i32, TypeConstraint>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(
            statements
                .iter()
                .map(|statement| Self::apply_statement(statement, integers)),
        )
    }

    fn apply_statement(
        statement: &StructuredStatement,
        integers: &HashMap<i32, TypeConstraint>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => StructuredStatement::Semantic {
                statement: Self::apply_semantic(semantic, integers),
                evidence: semantic.evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::apply_block(statement, integers),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: Self::retype(condition, integers),
                then: Box::new(Self::apply_block(then, integers)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::apply_block(otherwise, integers))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: Self::retype(condition, integers),
                body: Box::new(Self::apply_block(body, integers)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::apply_block(body, integers)),
                condition: Self::retype(condition, integers),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                evidence,
            } => StructuredStatement::For {
                initializer: Self::apply_semantic(initializer, integers),
                extra_initializers: extra_initializers.clone(),
                condition: Self::retype(condition, integers),
                iterator: Self::apply_semantic(iterator, integers),
                extra_iterators: extra_iterators.clone(),
                body: Box::new(Self::apply_block(body, integers)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: Self::retype(selector, integers),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|case| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = case
                            else {
                                return case.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::apply_block(body, integers)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::apply_block(default, integers)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(Self::apply_block(body, integers)),
                handler: Box::new(Self::apply_block(handler, integers)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn apply_semantic(
        statement: &SemanticStatement,
        integers: &HashMap<i32, TypeConstraint>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let retyped_value = Self::retype(value, integers);
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Self::retype(target, integers),
                        value: Self::narrow_iterator_constant(target, retyped_value, integers),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::retype(value, integers),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value.as_ref().map(|value| Self::retype(value, integers)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::retype(value, integers),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(
                        arguments
                            .iter()
                            .map(|item| (*Self::retype(&Arc::new(item.clone()), integers)).clone())
                            .collect::<Vec<_>>(),
                    ),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::retype(condition, integers),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn retype(
        expression: &Arc<SemanticExpression>,
        integers: &HashMap<i32, TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
                if local_id(expression).is_some_and(|id| integers.contains_key(&id)) =>
            {
                let id = local_id(expression).unwrap();
                let mut retyped = (**expression).clone();
                retyped.ty = integers[&id].clone();
                Arc::new(retyped)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if Self::is_integer_conversion(operator) =>
            {
                let peeled = Self::peel(operand);
                if local_id(&peeled).is_some_and(|id| integers.contains_key(&id)) {
                    return Self::retype(operand, integers);
                }
                let mut result = (**expression).clone();
                if let SemanticExpressionKind::Unary { operand: op, .. } = &mut result.kind {
                    *op = Self::retype(operand, integers);
                }
                Arc::new(result)
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(display_name.as_ref(), "op_Implicit" | "op_Explicit")
                && arguments.len() == 1
                && local_id(&Self::peel(&Arc::new(arguments[0].clone())))
                    .is_some_and(|id| integers.contains_key(&id))
                && matches!(
                    expression.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Unknown { .. }
                        | TypeConstraint::Conflict { .. }
                ) =>
            {
                Self::retype(&Arc::new(arguments[0].clone()), integers)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if Self::keeps_wide_arithmetic(operator, &expression.ty, left, right, integers) => {
                let mut result = (**expression).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut result.kind
                {
                    *l = Self::widened(Self::retype(left, integers), &expression.ty, integers);
                    *r = if matches!(operator.as_ref(), "<<" | ">>") {
                        Self::retype(right, integers)
                    } else {
                        Self::widened(Self::retype(right, integers), &expression.ty, integers)
                    };
                }
                Arc::new(result)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let mut result = (**expression).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut result.kind
                {
                    *l = Self::retype(left, integers);
                    *r = Self::retype(right, integers);
                }
                result.ty =
                    Self::retyped_arithmetic(operator, &expression.ty, left, right, integers);
                Arc::new(result)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut result = (**expression).clone();
                if let SemanticExpressionKind::Unary { operand: op, .. } = &mut result.kind {
                    *op = Self::retype(operand, integers);
                }
                Arc::new(result)
            }
            SemanticExpressionKind::Call { receiver, .. } => {
                let mut result = (**expression).clone();
                if let SemanticExpressionKind::Call {
                    receiver: recv,
                    arguments: args,
                    ..
                } = &mut result.kind
                {
                    *recv = receiver
                        .as_ref()
                        .map(|receiver| Self::retype(receiver, integers));
                    *args = Arc::from(
                        args.iter()
                            .map(|item| (*Self::retype(&Arc::new(item.clone()), integers)).clone())
                            .collect::<Vec<_>>(),
                    );
                }
                Arc::new(result)
            }
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                let mut result = (**expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut result.kind
                {
                    *args = Arc::from(
                        args.iter()
                            .map(|item| (*Self::retype(&Arc::new(item.clone()), integers)).clone())
                            .collect::<Vec<_>>(),
                    );
                }
                Arc::new(result)
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut result = (**expression).clone();
                if let SemanticExpressionKind::Field { receiver: recv, .. } = &mut result.kind {
                    *recv = receiver
                        .as_ref()
                        .map(|receiver| Self::retype(receiver, integers));
                }
                Arc::new(result)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let mut result = (**expression).clone();
                if let SemanticExpressionKind::ArrayElement {
                    array: arr,
                    index: idx,
                    second: sec,
                    ..
                } = &mut result.kind
                {
                    *arr = Self::retype(array, integers);
                    *idx = Self::retype(index, integers);
                    *sec = second.as_ref().map(|second| Self::retype(second, integers));
                }
                Arc::new(result)
            }
            SemanticExpressionKind::NewObject { .. } => {
                let mut result = (**expression).clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: args, ..
                } = &mut result.kind
                {
                    *args = Arc::from(
                        args.iter()
                            .map(|item| (*Self::retype(&Arc::new(item.clone()), integers)).clone())
                            .collect::<Vec<_>>(),
                    );
                }
                Arc::new(result)
            }
            SemanticExpressionKind::NewArray { .. } => {
                SemanticExpression::map_operands(expression, &|operand: Arc<SemanticExpression>| {
                    Self::retype(&operand, integers)
                })
            }
            _ => expression.clone(),
        }
    }

    /// <summary>
    /// 迭代器已经收成 32 位时，初值 <c>1L</c> 必须跟着写成 32 位，否则发射出
    /// <c>int i = 1L</c>（CS0266）。
    /// </summary>
    fn narrow_iterator_constant(
        target: &SemanticExpression,
        value: Arc<SemanticExpression>,
        integers: &HashMap<i32, TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        let Some(id) = local_id(target) else {
            return value;
        };
        let width = match integers.get(&id) {
            Some(TypeConstraint::Integer { width, .. }) => *width,
            _ => return value,
        };
        if width >= 64 {
            return value;
        }
        let SemanticExpressionKind::Constant {
            value: const_value, ..
        } = &value.kind
        else {
            return value;
        };
        let Some(number) = SemanticConstants::try_int64_value(const_value) else {
            return value;
        };
        let integer = integers[&id].clone();
        if width == 32 && (i32::MIN as i64..=i32::MAX as i64).contains(&number) {
            let mut narrowed = (*value).clone();
            narrowed.ty = integer.clone();
            if let SemanticExpressionKind::Constant {
                value: slot,
                written_to_register,
            } = &mut narrowed.kind
            {
                *slot = khymics_core::ir::ConstValue::I32(number as i32);
                let _ = written_to_register;
            }
            narrowed.evidence = value.evidence.union(&integer.evidence().clone());
            return Arc::new(narrowed);
        }
        value
    }
}

fn operand_evidence(expression: &Arc<SemanticExpression>) -> khymics_core::evidence::EvidenceSet {
    expression.evidence.clone()
}

/// C# `Peel`：剥整数转换与 `op_Implicit`/`op_Explicit`/`abi.return_cast`。
/// 返回 owned 结果（C# 返回同一节点引用，Rust 侧每次现算）。
fn peel_owned(expression: &Arc<SemanticExpression>) -> SemanticExpression {
    match &expression.kind {
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "truncate"
                    | "zero_extend"
                    | "sign_extend"
                    | "float_convert"
                    | "int_convert"
                    | "uint_convert"
                    | "cast"
            ) =>
        {
            peel_owned(operand)
        }
        SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } if matches!(display_name.as_ref(), "op_Implicit" | "op_Explicit")
            && arguments.len() == 1 =>
        {
            peel_owned(&Arc::new(arguments[0].clone()))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "op_Implicit" | "op_Explicit" | "abi.return_cast"
        ) && arguments.len() == 1 =>
        {
            peel_owned(&Arc::new(arguments[0].clone()))
        }
        _ => (**expression).clone(),
    }
}
