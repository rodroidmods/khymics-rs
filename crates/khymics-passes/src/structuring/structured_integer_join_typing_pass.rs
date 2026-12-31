//! Port of `Khymics.Decompiler/Structuring/StructuredIntegerJoinTypingPass.cs` (427 lines):
//! 把「只被赋过整数」却停在 Conflict 上的局部收成整数。
//!
//! switch 各臂往同一个汇合下标写 `0` / `i` 时，SSA 常把
//! 64 位立即数和 32 位迭代器并成 Conflict。发射层看到 `object`，
//! 下标就得写成 `(int)x`。所有到达定义都是整数时，声明就是
//! `int`。出现托管 / 浮点 / 指针赋值的不动。
//! 整数运算也算整数定义：TrackTerrain 被溢出到栈上的计数器 `i = 0; …; i = 1 + i`（x8 在循环头上和 adrp 页地址共用一个 φ，
//! SSA 把它染成了 Conflict，发出来是 `object stack_sp__248_4 = 0UL`）。宽度取运算本身的宽度，64 位的随后由
//! `StructuredWidenedCounterPass` 收回 int。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredIntegerJoinTypingPass : IStructuredResugaringPass`。
pub struct StructuredIntegerJoinTypingPass;

impl Default for StructuredIntegerJoinTypingPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredIntegerJoinTypingPass {
    pub fn new() -> Self {
        Self
    }

    fn boolean_arguments(body: &StructuredStatement) -> HashSet<i32> {
        let mut booleans: HashSet<i32> = HashSet::new();
        for call in StructuredExpressionWalk::all(body) {
            let (parameter_types, arguments) = match &call.kind {
                SemanticExpressionKind::Call {
                    parameter_types,
                    arguments,
                    ..
                } => (parameter_types.clone(), arguments.clone()),
                _ => continue,
            };
            if parameter_types.is_empty() {
                continue;
            }

            let count = arguments.len().min(parameter_types.len());
            for index in 0..count {
                if let SemanticExpressionKind::Local { id, .. } = &arguments[index].kind
                    && Self::is_boolean(&parameter_types[index])
                {
                    booleans.insert(*id);
                }
            }
        }

        booleans
    }

    /// lambda 体里被赋过布尔常量的局部：C# 的整数接不住 true / false，它就是 bool（外层的这种赋值 `Observe` 自己就拒：布尔常量不是整数）。
    /// GameManager.Start 的 `bool touched = false; SubToInteract(d => touched = true); yield return new WaitUntil(() => touched);`：
    /// 外层只有 `touched = 0` 这一句（清零的 wzr），写 true 的在 lambda 里，以前收成了 int，`() => touched` 就编不过。
    /// 写的是布尔式子也一样（sa SpawnManager：`success = handler.GetSpawnPosition(…)`，以前写成 `int success = 0; … ? 1 : 0; return success != 0;`）。
    fn boolean_literals(body: &StructuredStatement, booleans: &mut HashSet<i32>) {
        for lambda in StructuredExpressionWalk::all(body) {
            let body_statements = match &lambda.kind {
                SemanticExpressionKind::Lambda { body, .. } => body.clone(),
                _ => continue,
            };
            let assigned: Vec<&SemanticStatement> = body_statements
                .iter()
                .filter(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }))
                })
                .collect();
            for statement in &assigned {
                let (target, value) = match &statement.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        (target.clone(), value.clone())
                    }
                    _ => unreachable!("checked above"),
                };
                // 寄存器局部先接住调用的结果再写进捕获的局部。
                let value = if let SemanticExpressionKind::Local { id: carrier, .. } = &value.kind {
                    let carriers: Vec<&SemanticStatement> = assigned
                        .iter()
                        .filter(|other| {
                            matches!(&other.kind, SemanticStatementKind::Assign { target: other_target, .. }
                                if matches!(&other_target.kind, SemanticExpressionKind::Local { id: other_id, .. } if other_id == carrier))
                        })
                        .copied()
                        .collect();
                    if carriers.len() == 1 {
                        match &carriers[0].kind {
                            SemanticStatementKind::Assign { value: only, .. } => only.clone(),
                            _ => unreachable!("checked above"),
                        }
                    } else {
                        value
                    }
                } else {
                    value
                };
                if matches!(
                    &value.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Bool(_),
                        ..
                    }
                ) || matches!(&value.ty, TypeConstraint::Integer { width: 1, .. })
                {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        booleans.insert(*id);
                    }
                }
            }
        }
    }

    fn is_boolean(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(
                ty,
                TypeConstraint::ManagedByRef {
                    ty: Some(key),
                    ..
                } if key.namespace.as_ref() == "System" && key.name.as_ref() == "Boolean"
            )
            || matches!(
                ty,
                TypeConstraint::ManagedValue { ty: key, .. }
                    if key.namespace.as_ref() == "System" && key.name.as_ref() == "Boolean"
            )
    }

    fn collect(
        statement: &StructuredStatement,
        integers: &mut IndexMap<i32, TypeConstraint>,
        rejected: &mut HashSet<i32>,
    ) {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } => {
                Self::observe(Some(target), value, integers, rejected);
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect(child, integers, rejected);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect(then, integers, rejected);
                if let Some(otherwise) = otherwise {
                    Self::collect(otherwise, integers, rejected);
                }
            }
            StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
                Self::collect(body, integers, rejected);
            }
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                ..
            } => {
                Self::observe_assign(initializer, integers, rejected);
                Self::observe_assign(iterator, integers, rejected);
                Self::collect(body, integers, rejected);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        Self::collect(body, integers, rejected);
                    }
                }

                Self::collect(default, integers, rejected);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect(body, integers, rejected);
                Self::collect(handler, integers, rejected);
            }
            _ => {}
        }
    }

    fn observe_assign(
        statement: &SemanticStatement,
        integers: &mut IndexMap<i32, TypeConstraint>,
        rejected: &mut HashSet<i32>,
    ) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            Self::observe(Some(target), value, integers, rejected);
        }
    }

    fn observe(
        local: Option<&Arc<SemanticExpression>>,
        value: &Arc<SemanticExpression>,
        integers: &mut IndexMap<i32, TypeConstraint>,
        rejected: &mut HashSet<i32>,
    ) {
        let Some(local) = local else {
            return;
        };
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return;
        };
        let id = *id;
        if rejected.contains(&id)
            || Self::is_non_integer_storage(&local.ty)
            || Self::is_default(value)
        {
            return;
        }

        let Some(integer) = Self::try_integer(value, integers, id) else {
            rejected.insert(id);
            integers.shift_remove(&id);
            return;
        };

        if matches!(&local.ty, TypeConstraint::Integer { width, .. } if *width != 1) {
            return;
        }

        if let Some(existing) = integers.get(&id) {
            let existing_width = integer_width(existing);
            if integer_width(&integer) > existing_width {
                integers.insert(id, integer);
            }
            return;
        }

        integers.insert(id, integer);
    }

    fn is_non_integer_storage(ty: &TypeConstraint) -> bool {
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

    fn is_default(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    /// 正在被赋值的局部作运算的一侧时（步进 `i = 1 + i`）不拦，它的整数性由别的定义决定（`self` 参数）。
    fn try_integer(
        expression: &SemanticExpression,
        integers: &IndexMap<i32, TypeConstraint>,
        self_id: i32,
    ) -> Option<TypeConstraint> {
        let peeled = Self::peel(expression);
        if let SemanticExpressionKind::Constant { value: raw, .. } = &peeled.kind
            && let Some(bits) = SemanticConstants::try_int64_value(raw)
        {
            let width = if bits >= i64::from(i32::MIN) && bits <= i64::from(i32::MAX) {
                32
            } else {
                64
            };
            return Some(TypeConstraint::Integer {
                width,
                signedness: Signedness::Signed,
                evidence: peeled.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            });
        }

        if let SemanticExpressionKind::Local { id, .. } = &peeled.kind {
            if let Some(integer) = integers.get(id) {
                return Some(integer.clone());
            }

            if matches!(&peeled.ty, TypeConstraint::Integer { width, .. } if *width != 1) {
                return Some(peeled.ty.clone());
            }
        }

        if matches!(&peeled.kind, SemanticExpressionKind::Parameter { .. })
            && matches!(&peeled.ty, TypeConstraint::Integer { width, .. } if *width != 1)
        {
            return Some(peeled.ty.clone());
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && matches!(
                operator.as_ref(),
                "+" | "-" | "*" | "&" | "|" | "^" | "<<" | ">>" | ">>u"
            )
        {
            let left_width = Self::operand(left, integers, self_id)?;
            let right_width = Self::operand(right, integers, self_id)?;
            let mut width = left_width.max(right_width);
            if let TypeConstraint::Integer { width: own, .. } = &peeled.ty
                && *own > 1
            {
                width = width.max(*own);
            }
            if width > 1 {
                return Some(TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Signed,
                    evidence: peeled.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                });
            }
        }

        None
    }

    /// 运算一侧的宽度：整数给它的宽度，被赋值的局部自己给 0（不定宽）；不是整数给 null。
    fn operand(
        operand: &SemanticExpression,
        integers: &IndexMap<i32, TypeConstraint>,
        self_id: i32,
    ) -> Option<i32> {
        let peeled = Self::peel(operand);
        if let SemanticExpressionKind::Local { id, .. } = &peeled.kind
            && *id == self_id
            && !integers.contains_key(id)
        {
            return Some(0);
        }
        Self::try_integer(operand, integers, self_id).map(|found| integer_width(&found))
    }

    fn peel(expression: &SemanticExpression) -> SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "truncate"
                        | "zero_extend"
                        | "sign_extend"
                        | "int_convert"
                        | "uint_convert"
                        | "cast"
                ) =>
            {
                Self::peel(operand)
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(display_name.as_ref(), "op_Implicit" | "op_Explicit")
                && arguments.len() == 1 =>
            {
                Self::peel(&arguments[0])
            }
            _ => expression.clone(),
        }
    }

    fn apply_block(
        block: &StructuredStatement,
        integers: &IndexMap<i32, TypeConstraint>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(
            statements
                .iter()
                .map(|statement| Self::apply(statement, integers)),
        )
    }

    fn apply(
        statement: &StructuredStatement,
        integers: &IndexMap<i32, TypeConstraint>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::apply_semantic(semantic, integers),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::apply_block(statement, integers),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: Self::retype(condition, integers),
                then: Box::new(Self::apply(then, integers)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::apply(otherwise, integers))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: Self::retype(condition, integers),
                body: Box::new(Self::apply(body, integers)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::apply(body, integers)),
                condition: Self::retype(condition, integers),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: Self::apply_assign(initializer, integers),
                condition: Self::retype(condition, integers),
                iterator: Self::apply_assign(iterator, integers),
                body: Box::new(Self::apply(body, integers)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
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
                        .map(|item| match item {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::apply(body, integers)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::apply(default, integers)),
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
                body: Box::new(Self::apply(body, integers)),
                handler: Box::new(Self::apply(handler, integers)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }

    fn apply_assign(
        statement: &SemanticStatement,
        integers: &IndexMap<i32, TypeConstraint>,
    ) -> SemanticStatement {
        let mapped = Self::apply_semantic(statement, integers);
        if matches!(mapped.kind, SemanticStatementKind::Assign { .. }) {
            mapped
        } else {
            statement.clone()
        }
    }

    fn apply_semantic(
        statement: &SemanticStatement,
        integers: &IndexMap<i32, TypeConstraint>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::retype(target, integers),
                    value: Self::retype(value, integers),
                },
                evidence: statement.evidence.clone(),
            },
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
            _ => statement.clone(),
        }
    }

    /// 整数运算节点自己也停在 Conflict / 未定（随停在 Conflict 的局部一起没定下来）：两侧收成整数之后它就是整数，宽度取两侧的
    /// （字面量按值放不放得进 int），有一侧是无符号局部 / 形参时取无符号。本来就定了类型的不动——那是指令本身的宽度。
    /// StaticShadowMap.RedistributeTileCentersEvenly 的 `array[(int)(object)(num6 + 1)]` 成 `array[num6 + 1]`。
    fn typed(
        binary: &SemanticExpression,
        integers: &IndexMap<i32, TypeConstraint>,
    ) -> SemanticExpression {
        if !Self::is_untyped_arithmetic(binary) {
            return binary.clone();
        }
        let Some(integer) = Self::try_integer(binary, integers, -1) else {
            return binary.clone();
        };

        let unsigned = match &binary.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                [left, right].iter().any(|operand| {
                    let peeled = Self::peel(operand);
                    matches!(
                        peeled.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) && matches!(
                        &peeled.ty,
                        TypeConstraint::Integer {
                            signedness: Signedness::Unsigned,
                            ..
                        }
                    )
                })
            }
            _ => false,
        };
        let ty = if unsigned {
            match &integer {
                TypeConstraint::Integer {
                    width,
                    evidence,
                    is_character,
                    is_zero_literal,
                    ..
                } => TypeConstraint::Integer {
                    width: *width,
                    signedness: Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: *is_character,
                    is_zero_literal: *is_zero_literal,
                },
                _ => integer,
            }
        } else {
            integer
        };
        SemanticExpression {
            kind: binary.kind.clone(),
            ty,
            evidence: binary.evidence.clone(),
        }
    }

    fn is_untyped_arithmetic(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "+" | "-" | "*" | "&" | "|" | "^" | "<<" | ">>" | ">>u"))
            && matches!(
                expression.ty,
                TypeConstraint::Conflict { .. } | TypeConstraint::Unknown { .. }
            )
    }

    /// 收成整数的局部换上整数类型，未定型的整数运算节点随之定型（自底向上；子表达式种类交给通用改写，不漏——
    /// 手写分派以前漏了 `new T(…)` 的实参、`new T[n]` 的长度、await、sret 与第二下标）。
    fn retype(
        expression: &Arc<SemanticExpression>,
        integers: &IndexMap<i32, TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        SemanticExpressionRewrite::expression(
            expression.clone(),
            &|node: Arc<SemanticExpression>| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => match integers.get(id) {
                    Some(integer) => Arc::new(SemanticExpression {
                        kind: node.kind.clone(),
                        ty: integer.clone(),
                        evidence: node.evidence.clone(),
                    }),
                    None => node,
                },
                SemanticExpressionKind::Binary { .. } => Arc::new(Self::typed(&node, integers)),
                _ => node,
            },
            false,
        )
    }
}

fn integer_width(ty: &TypeConstraint) -> i32 {
    match ty {
        TypeConstraint::Integer { width, .. } => *width,
        _ => 0,
    }
}

impl IStructuredResugaringPass for StructuredIntegerJoinTypingPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut integers: IndexMap<i32, TypeConstraint> = IndexMap::new();
        // 作 bool / ref bool 形参的实参（metadata 的签名）就是 bool：只赋过 0 / 1 也不收成 int，
        // 否则 `bool hasProjectedPoint = false; Foo(ref hasProjectedPoint)` 会成 `int …; Foo(ref hasProjectedPoint != 0)`。
        let mut rejected = StructuredIntegerJoinTypingPass::boolean_arguments(&body);
        StructuredIntegerJoinTypingPass::boolean_literals(&body, &mut rejected);
        for _round in 0..8 {
            let before = integers.len();
            StructuredIntegerJoinTypingPass::collect(&body, &mut integers, &mut rejected);
            if integers.len() == before {
                break;
            }
        }

        // 没有要收的局部，运算节点自己也可能停在 Conflict（见 Typed），照样走一遍。
        if integers.is_empty()
            && !StructuredExpressionWalk::all(&body)
                .iter()
                .any(|node| StructuredIntegerJoinTypingPass::is_untyped_arithmetic(node))
        {
            return body;
        }
        Box::new(StructuredIntegerJoinTypingPass::apply_block(
            &body, &integers,
        ))
    }
}
