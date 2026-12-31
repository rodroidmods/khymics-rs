//! Port of `Khymics.Decompiler/Structuring/StructuredNullablePackedComparePass.cs` (566 lines):
//! 把整字加载的 `Nullable<T>` 位测试收成源码比较。
//!
//! il2cpp（2020–6000，`vm/Object.h` `NullableHasValue`）规定
//! hasValue 永远是托管结构的第一个字节。ARM 常把整个可空值装进 32 位寄存器：
//! `(x & 255) != 0` 就是 `x.HasValue`。
//! `Nullable<bool>` 的 value 紧随其后（第二字节），于是
//! `x <= 255 && (x & 255) != 0` 是 `x == false`，
//! `x > 255 || (x & 255) == 0` 是 `x != false`。
//!
//! 只在操作数的声明类型（字段 Type、或 `IInstanceFieldLookup`）
//! 是 `Nullable<T>` 时改写。用户的 `flags & 255` 不动。
//! 不绑字段名、脚本或 Unity 版本。
//!
//! NOTE(port): C# `CSharpTypeRenderer.IsNullable`（Emit 层）尚未落地为共享面，
//! 此处按其原文（定义名 `Nullable`1`/`Nullable`，或全名 `System.Nullable*`，
//! 打印形泛型先经 `PrintedGenericTypeKeys::try_parse` 改写）作本地镜像；
//! Emit 波次落地后换回共享面。`PrintedGenericTypeKeys.TryParse` 在 Rust 侧为
//! `try_parse`，签名一致。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use crate::semantics::printed_generic_type_keys::PrintedGenericTypeKeys;
use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredNullablePackedComparePass : IStructuredResugaringPass`。
pub struct StructuredNullablePackedComparePass;

impl Default for StructuredNullablePackedComparePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredNullablePackedComparePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredNullablePackedComparePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body, context))
    }
}

fn bool_type(evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width: 1,
        signedness: Signedness::Unsigned,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn binary_expr(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence,
    ))
}

fn constant_expr(
    value: ConstValue,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Constant {
            value,
            written_to_register: false,
        },
        ty,
        evidence.clone(),
    ))
}

impl StructuredNullablePackedComparePass {
    fn rewrite_block(
        block: &StructuredStatement,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(
            statements
                .iter()
                .map(|item| Self::rewrite_statement(item, context)),
        )
    }

    fn rewrite_statement(
        statement: &StructuredStatement,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::rewrite_semantic(semantic, context),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, context),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: Self::rewrite_expr(condition, context),
                then: Box::new(Self::rewrite_block(then, context)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise, context))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: Self::rewrite_expr(condition, context),
                body: Box::new(Self::rewrite_block(body, context)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, context)),
                condition: Self::rewrite_expr(condition, context),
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
                // C# `(SemanticStatement.Assign)Rewrite(loop.Initializer, context)`：强转面；
                // Rust 无强转，恒以改写后语句顶替（赋值形状由 Rewrite 保持）。
                initializer: Self::rewrite_semantic(initializer, context),
                extra_initializers: extra_initializers.clone(),
                condition: Self::rewrite_expr(condition, context),
                iterator: Self::rewrite_semantic(iterator, context),
                extra_iterators: extra_iterators.clone(),
                body: Box::new(Self::rewrite_block(body, context)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: Self::rewrite_expr(selector, context),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: Arc::from(
                                    matches
                                        .iter()
                                        .map(|m| {
                                            (*Self::rewrite_expr(&Arc::new(m.clone()), context))
                                                .clone()
                                        })
                                        .collect::<Vec<_>>(),
                                ),
                                body: Box::new(Self::rewrite_block(body, context)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default, context)),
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
                body: Box::new(Self::rewrite_block(body, context)),
                handler: Box::new(Self::rewrite_block(handler, context)),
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

    fn rewrite_semantic(
        statement: &SemanticStatement,
        context: &StructuredResugaringContext,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::rewrite_expr(target, context),
                    value: Self::rewrite_expr(value, context),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite_expr(value, context),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value
                        .as_ref()
                        .map(|value| Self::rewrite_expr(value, context)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite_expr(value, context),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::rewrite_expr(condition, context),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_expr(
        expression: &Arc<SemanticExpression>,
        context: &StructuredResugaringContext,
    ) -> Arc<SemanticExpression> {
        let current = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut rebuilt.kind
                {
                    *l = Self::rewrite_expr(left, context);
                    *r = Self::rewrite_expr(right, context);
                    let _ = operator;
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Unary { operand: op, .. } = &mut rebuilt.kind {
                    *op = Self::rewrite_expr(operand, context);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Call { receiver, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Call {
                    receiver: recv,
                    arguments: args,
                    ..
                } = &mut rebuilt.kind
                {
                    *recv = receiver
                        .as_ref()
                        .map(|receiver| Self::rewrite_expr(receiver, context));
                    *args = Arc::from(
                        args.iter()
                            .map(|item| {
                                (*Self::rewrite_expr(&Arc::new(item.clone()), context)).clone()
                            })
                            .collect::<Vec<_>>(),
                    );
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = Arc::from(
                        args.iter()
                            .map(|item| {
                                (*Self::rewrite_expr(&Arc::new(item.clone()), context)).clone()
                            })
                            .collect::<Vec<_>>(),
                    );
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Field { receiver: recv, .. } = &mut rebuilt.kind {
                    *recv = receiver
                        .as_ref()
                        .map(|receiver| Self::rewrite_expr(receiver, context));
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::ArrayElement {
                    array: arr,
                    index: idx,
                    second: sec,
                    ..
                } = &mut rebuilt.kind
                {
                    *arr = Self::rewrite_expr(array, context);
                    *idx = Self::rewrite_expr(index, context);
                    *sec = second
                        .as_ref()
                        .map(|trailing| Self::rewrite_expr(trailing, context));
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::NewObject { .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = Arc::from(
                        args.iter()
                            .map(|item| {
                                (*Self::rewrite_expr(&Arc::new(item.clone()), context)).clone()
                            })
                            .collect::<Vec<_>>(),
                    );
                }
                Arc::new(rebuilt)
            }
            _ => expression.clone(),
        };
        Self::try_packed(&current, context).unwrap_or(current)
    }

    fn try_packed(
        expression: &Arc<SemanticExpression>,
        context: &StructuredResugaringContext,
    ) -> Option<Arc<SemanticExpression>> {
        // 子节点会先把 (x & 255) != 0 收成 x.HasValue。组合要认
        // `x <= 255 && x.HasValue` / `x > 255 || !x.HasValue`。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "&&"
            && let Some(equal) = Self::try_boolean_packed(left, right, true, true, context)
        {
            return Some(Self::equal_false(&equal.0, equal.1, &expression.evidence));
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "||"
            && let Some(not_equal) = Self::try_boolean_packed(left, right, false, false, context)
        {
            return Some(Self::not_equal_false(
                &not_equal.0,
                not_equal.1,
                &expression.evidence,
            ));
        }
        if let Some((operand, has_value)) = Self::try_mask(expression)
            && let Some(key) = Self::try_nullable(&operand, context)
        {
            let access = Self::has_value_expr(&operand, &key, &expression.evidence);
            return Some(if has_value {
                access
            } else {
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("!"),
                        operand: access,
                    },
                    bool_type(&expression.evidence),
                    expression.evidence.clone(),
                ))
            });
        }
        // Nullable<bool> 的 value 是第二个字节，没有值的 bool? 只能是 default（两个字节都是 0）：value 字节非 0 就是 `== true`，
        // 为 0 就是 `!= true`（null 或 false）。单独出现时（`return d.Authorized > 255`、`x < 256`）就是这两个比较；
        // 与 HasValue 组合的那几种由上面按收好的 `== true` / `!= true` 再收成 `== false` / `!= false`。
        // 注：方法名 `typed` 是本文件的局部自由函数（见文件尾），与本 impl 无关。
        if let Some((bounded, below)) = Self::try_relational_bound(expression)
            && let Some(boolean) = Self::try_nullable(&bounded, context)
            && Self::is_boolean_argument(&boolean)
        {
            return Some(binary_expr(
                if below { "!=" } else { "==" },
                typed(&bounded, &boolean, &expression.evidence),
                constant_expr(
                    ConstValue::Bool(true),
                    bool_type(&expression.evidence),
                    &expression.evidence,
                ),
                bool_type(&expression.evidence),
                expression.evidence.clone(),
            ));
        }
        None
    }

    fn try_boolean_packed(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        below: bool,
        has_value: bool,
        context: &StructuredResugaringContext,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        if let Some((bound_op, left_below)) = Self::try_bound(left)
            && left_below == below
            && let Some((mask_op, right_has)) = Self::try_has_value(right)
            && right_has == has_value
            && Self::same_operand(&bound_op, &mask_op)
            && let Some(nullable) = Self::try_nullable(&bound_op, context)
            && Self::is_boolean_argument(&nullable)
        {
            return Some((bound_op, nullable));
        }
        if let Some((mask_op, left_has)) = Self::try_has_value(left)
            && left_has == has_value
            && let Some((bound_op, right_below)) = Self::try_bound(right)
            && right_below == below
            && Self::same_operand(&mask_op, &bound_op)
            && let Some(nullable) = Self::try_nullable(&mask_op, context)
            && Self::is_boolean_argument(&nullable)
        {
            return Some((mask_op, nullable));
        }
        None
    }

    fn try_has_value(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && operator.as_ref() == "!"
        {
            if let Some((operand, inner_has)) = Self::try_has_value(operand) {
                return Some((operand, !inner_has));
            }
            return None;
        }
        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(receiver),
            ..
        } = &expression.kind
            && matches!(display_name.as_ref(), "get_HasValue" | "HasValue")
        {
            return Some((peel(receiver), true));
        }
        Self::try_mask(expression)
    }

    /// <summary>value 字节的测试：数值上下界，或者子节点已经收成的 <c>x != true</c>（为 0）/ <c>x == true</c>（非 0）。</summary>
    fn try_bound(expression: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, bool)> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "==" | "!=")
            && matches!(
                &right.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(true),
                    ..
                }
            )
        {
            return Some((peel(left), operator.as_ref() == "!="));
        }
        Self::try_relational_bound(expression)
    }

    /// <summary>
    /// 整颗像与 255 / 256 比：<c>x &lt;= 255</c>、<c>x &lt; 256</c>（value 字节为 0）、<c>x &gt; 255</c>、<c>x &gt;= 256</c>（非 0），常数在左边的镜像，
    /// 以及它们的无符号形（<c>cmp w8, #0x100; b.lo</c>）——像是零扩展的，有无符号一样。
    /// </summary>
    fn try_relational_bound(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        let relation = Self::relation(operator)?;
        let (value, constant, oriented) = match (
            SemanticConstants::try_int64(right),
            SemanticConstants::try_int64(left),
        ) {
            (Some(right_const), None) => (left.clone(), right_const, relation),
            (None, Some(left_const)) => (right.clone(), left_const, mirror(relation)),
            _ => return None,
        };
        let below = match (oriented, constant) {
            ("<=", 255) | ("<", 256) => Some(true),
            (">", 255) | (">=", 256) => Some(false),
            _ => None,
        }?;
        Some((peel(&value), below))
    }

    fn relation(op: &str) -> Option<&'static str> {
        match op {
            "<=" | "<=u" => Some("<="),
            "<" | "<u" => Some("<"),
            ">" | ">u" => Some(">"),
            ">=" | ">=u" => Some(">="),
            _ => None,
        }
    }

    fn try_mask(expression: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=" | ">" | "<") {
            return None;
        }
        if let Some(operand) = Self::try_masked(left)
            && Self::is_zero(right)
        {
            let has_value = matches!(operator.as_ref(), "!=" | ">");
            return matches!(operator.as_ref(), "==" | "!=" | ">").then_some((operand, has_value));
        }
        if let Some(operand) = Self::try_masked(right)
            && Self::is_zero(left)
        {
            let has_value = matches!(operator.as_ref(), "!=" | "<");
            return matches!(operator.as_ref(), "==" | "!=" | "<").then_some((operand, has_value));
        }
        None
    }

    fn try_masked(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let peeled = peel(expression);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        if Self::is255(right) && !Self::is255(left) {
            return Some(peel(left));
        }
        if Self::is255(left) && !Self::is255(right) {
            return Some(peel(right));
        }
        None
    }

    fn try_nullable(
        expression: &SemanticExpression,
        context: &StructuredResugaringContext,
    ) -> Option<TypeKey> {
        if let Some(written) = type_key_of(&expression.ty)
            && is_nullable(&written)
        {
            return Some(written);
        }
        if let SemanticExpressionKind::Field { key, .. } = &expression.kind
            && let Some(lookup) = context.field_lookup.as_deref()
            && let Some(binding) =
                lookup.find_instance_field_by_name(&key.declaring_type, &key.name, None)
            && let Some(looked) = type_key_of(&binding.ty)
            && is_nullable(&looked)
        {
            return Some(looked);
        }
        None
    }

    fn is_boolean_argument(nullable: &TypeKey) -> bool {
        let Some(argument) = Self::try_argument(nullable) else {
            return false;
        };
        let name = argument.name.as_ref();
        let full = argument.full_name();
        matches!(name, "Boolean" | "bool") || full == "System.Boolean"
    }

    fn try_argument(nullable: &TypeKey) -> Option<TypeKey> {
        if nullable.generic_arguments.len() == 1 {
            return Some(nullable.generic_arguments[0].clone());
        }
        // 按构造定型的值（`t = new Nullable<bool>(x)`）键是打印形 `Nullable<bool>`，实参写在名字里。
        PrintedGenericTypeKeys::try_parse(nullable)
            .filter(|constructed| constructed.generic_arguments.len() == 1)
            .map(|constructed| constructed.generic_arguments[0].clone())
    }

    fn same_operand(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        let left = peel(left);
        let right = peel(right);
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Field {
                    key: first_key,
                    receiver: first_recv,
                    is_static: first_static,
                },
                SemanticExpressionKind::Field {
                    key: second_key,
                    receiver: second_recv,
                    is_static: second_static,
                },
            ) => {
                first_key == second_key
                    && first_static == second_static
                    && match (first_recv, second_recv) {
                        (None, None) => true,
                        (Some(first), Some(second)) => Self::same_operand(first, second),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Local { id: first_id, .. },
                SemanticExpressionKind::Local { id: second_id, .. },
            ) => first_id == second_id,
            (
                SemanticExpressionKind::Parameter {
                    index: first_index, ..
                },
                SemanticExpressionKind::Parameter {
                    index: second_index,
                    ..
                },
            ) => first_index == second_index,
            _ => false,
        }
    }

    fn equal_false(
        operand: &Arc<SemanticExpression>,
        nullable: TypeKey,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        binary_expr(
            "==",
            typed(operand, &nullable, evidence),
            constant_expr(ConstValue::Bool(false), bool_type(evidence), evidence),
            bool_type(evidence),
            evidence.clone(),
        )
    }

    fn not_equal_false(
        operand: &Arc<SemanticExpression>,
        nullable: TypeKey,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        binary_expr(
            "!=",
            typed(operand, &nullable, evidence),
            constant_expr(ConstValue::Bool(false), bool_type(evidence), evidence),
            bool_type(evidence),
            evidence.clone(),
        )
    }

    fn has_value_expr(
        operand: &Arc<SemanticExpression>,
        nullable: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(MethodKey::new(nullable.clone(), "get_HasValue")),
                display_name: Arc::from("get_HasValue"),
                receiver: Some(typed(operand, nullable, evidence)),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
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
            bool_type(evidence),
            evidence.clone(),
        ))
    }

    fn is255(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(255)
    }

    fn is_zero(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(0)
    }
}

fn mirror(relation: &str) -> &'static str {
    match relation {
        "<=" => ">=",
        "<" => ">",
        ">" => "<",
        _ => "<=",
    }
}

/// NOTE(port): `Emit.CSharpTypeRenderer.IsNullable` 本地镜像（见文件头）。
fn is_nullable(ty: &TypeKey) -> bool {
    let rewritten = PrintedGenericTypeKeys::try_parse(ty).unwrap_or_else(|| ty.clone());
    let definition = rewritten.definition();
    let name = definition.name.as_ref();
    name == "Nullable`1"
        || name == "Nullable"
        || definition.full_name() == "System.Nullable`1"
        || definition.full_name() == "System.Nullable"
}

fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        _ => None,
    }
}

fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    match &expression.kind {
        SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } if matches!(display_name.as_ref(), "op_Implicit" | "op_Explicit")
            && arguments.len() == 1 =>
        {
            peel(&Arc::new(arguments[0].clone()))
        }
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "int_convert"
                    | "uint_convert"
                    | "cast"
                    | "truncate"
                    | "zero_extend"
                    | "sign_extend"
            ) =>
        {
            peel(operand)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "op_Implicit" | "op_Explicit" | "int_convert" | "uint_convert" | "cast"
        ) && arguments.len() == 1 =>
        {
            peel(&Arc::new(arguments[0].clone()))
        }
        _ => expression.clone(),
    }
}

fn typed(
    operand: &Arc<SemanticExpression>,
    nullable: &TypeKey,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    let type_constraint = TypeConstraint::ManagedValue {
        ty: nullable.clone(),
        evidence: evidence.clone(),
    };
    let peeled = peel(operand);
    let mut retyped = (*peeled).clone();
    match &peeled.kind {
        SemanticExpressionKind::Field { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => {
            retyped.ty = type_constraint;
            Arc::new(retyped)
        }
        _ => peeled,
    }
}
