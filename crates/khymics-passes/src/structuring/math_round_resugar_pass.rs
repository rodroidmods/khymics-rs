//! Port of `Khymics.Decompiler/Structuring/MathRoundResugarPass.cs` (1199 lines):
//! 把 IL2CPP 内联的 `Math.Round` 收回去。
//!
//! mscorlib 的 banker's rounding 在 ARM64 上是：负半边 `frintp(x-0.5)`、
//! 正半边 `frintm(x+0.5)`，恰为 ±0.5 时用整数奇偶决定方向，最后 `NaN → INT_MIN`。
//! 源码只是 `(int)Math.Round(x)`。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticStatement, SemanticStatementKind,
    Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use crate::semantics::float_to_int_sentinel::FloatToIntSentinel;
use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `MathRoundResugarPass.MathType`。
fn math_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Math")
}

/// C# `MathRoundResugarPass : IStructuredResugaringPass`。
pub struct MathRoundResugarPass;

impl Default for MathRoundResugarPass {
    fn default() -> Self {
        Self
    }
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// `Math.Round(source)` 调用（C# 构造的 `SemanticExpression.Call`，其余字段取默认值）。
fn round_call(
    source: &Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: Some(MethodKey {
                declaring_type: math_type(),
                name: Arc::from("Round"),
                token: None,
                generic_arity: 0,
                generic_arguments: Arc::from(Vec::<TypeKey>::new()),
            }),
            display_name: Arc::from("Round"),
            receiver: None,
            arguments: Arc::from([(**source).clone()]),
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
        ty,
        evidence: evidence.clone(),
    })
}

fn float64(evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Float {
        width: 64,
        evidence: evidence.clone(),
    }
}

impl MathRoundResugarPass {
    pub fn new() -> Self {
        Self
    }

    /// banker's rounding 内联先算 x 的小数部分，只为 ±0.5 那两支判奇偶：`r = modf(&ip, x)`
    /// （libm 把小数部分放在 d0）或 `ModfFolding` 写开的 `r = x - Truncate(x)`。
    /// 那两支折成 `Round(x)` 之后整个方法里再没人读 r，这句就是内联留下的临时，
    /// 和表达式语句形的 modf 一样删掉；r 还有人读时不动。`x - Truncate(x)` 本身无副作用、不抛：x 是局部、形参、常数
    /// 或 this 上的字段（CoinsScreen 的 `displayedValue - Math.Truncate(displayedValue)`；Round 的实参没绑成同一个值时 x 还会是别的，
    /// CurrencyCounterUI 的 `num - Math.Truncate(num)`）就删，不再要求 x 是某个 Round 的局部实参——用户写的未读小数部分 clang 早已删掉，
    /// 留到这里的只有内联的临时。modf 形还经指针写整数部分，仍只认 Round 的局部实参。
    fn drop_unread_round_fractions(body: &StructuredStatement) -> StructuredStatement {
        let mut sources: HashSet<i32> = HashSet::new();
        let mut truncates = false;
        for expression in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } = &expression.kind
                && display_name.as_ref() == "Round"
                && arguments.len() == 1
            {
                let argument = Arc::new(arguments[0].clone());
                if let SemanticExpressionKind::Local { id, .. } =
                    &Self::peel_convert(&argument).kind
                {
                    sources.insert(*id);
                }
            }

            truncates |= matches!(&expression.kind, SemanticExpressionKind::Call { display_name, .. } if display_name.as_ref() == "Truncate");
        }

        if sources.is_empty() && !truncates {
            return body.clone();
        }

        let mentions = StructuredExpressionWalk::count_locals(body);
        Self::without_statements_block(body, &|statement| {
            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } = statement
            else {
                return false;
            };
            let Some(fraction_id) = local_id(target) else {
                return false;
            };
            mentions.get(&fraction_id).copied().unwrap_or(0) == 1
                && Self::is_fraction_of_round_source(value, &sources)
        })
    }

    fn is_fraction_of_round_source(
        value: &Arc<SemanticExpression>,
        sources: &HashSet<i32>,
    ) -> bool {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if Self::is_modf_name(name) =>
            {
                arguments.iter().any(|argument| {
                    let argument = Arc::new(argument.clone());
                    matches!(&Self::peel_convert(&argument).kind, SemanticExpressionKind::Local { id, .. } if sources.contains(id))
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left: whole,
                right,
            } if operator.as_ref() == "-" => {
                let SemanticExpressionKind::Call {
                    display_name,
                    arguments,
                    ..
                } = &right.kind
                else {
                    return false;
                };
                if display_name.as_ref() != "Truncate" || arguments.len() != 1 {
                    return false;
                }
                let truncated = Arc::new(arguments[0].clone());
                let peeled_whole = Self::peel_convert(whole);
                let whole_shape = matches!(
                    &peeled_whole.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. }
                ) || matches!(
                    &peeled_whole.kind,
                    SemanticExpressionKind::Field { is_static: false, receiver: Some(receiver), .. }
                        if matches!(&receiver.kind, SemanticExpressionKind::Parameter { index: -1, .. })
                );
                whole_shape
                    && StructuralEquality::equal_expression(
                        &peeled_whole,
                        &Self::peel_convert(&truncated),
                    )
            }
            _ => false,
        }
    }

    /// 删掉满足 `drop` 的语句；哪一层都没删时原样返回那一层。
    /// NOTE(port): C# 以引用等同判「没删」并原样返回原节点；Rust 侧Arc 身份
    /// 在克隆后不可比对，这里恒重建，输出内容等同。
    fn without_statements_block(
        block: &StructuredStatement,
        drop: &dyn Fn(&StructuredStatement) -> bool,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return Self::without_statements(block, drop);
        };
        let mut kept: Vec<StructuredStatement> = Vec::new();
        for statement in statements.iter() {
            if drop(statement) {
                continue;
            }
            kept.push(Self::without_statements(statement, drop));
        }
        StructuredStatement::Block {
            statements: Arc::from(kept),
            evidence: evidence.clone(),
        }
    }

    fn without_statements(
        statement: &StructuredStatement,
        drop: &dyn Fn(&StructuredStatement) -> bool,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::without_statements_block(statement, drop),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::without_statements(then, drop)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::without_statements(otherwise, drop))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::without_statements(body, drop)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::without_statements(body, drop)),
                condition: condition.clone(),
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
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::without_statements(body, drop)),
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
                selector: selector.clone(),
                cases: cases
                    .iter()
                    .map(|case| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } = case
                        else {
                            unreachable!("Switch.cases 恒为 SwitchCase 变体")
                        };
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(Self::without_statements(body, drop)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect(),
                default: Box::new(Self::without_statements(default, drop)),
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
                body: Box::new(Self::without_statements(body, drop)),
                handler: Box::new(Self::without_statements(handler, drop)),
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

    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return Self::rewrite_statement(block);
        };
        let mut output: Vec<StructuredStatement> = Vec::new();
        for index in 0..statements.len() {
            let statement = &statements[index];
            if matches!(statement, StructuredStatement::If { .. })
                && let Some(rounded) = Self::try_round(statement)
            {
                output.push(Self::rewrite_statement(&rounded));
                continue;
            }

            if let Some(tail) = Self::try_tail_round(statements, index) {
                output.push(tail);
                break;
            }

            output.push(Self::rewrite_statement(statement));
        }

        StructuredStatementFactory::block(Self::recover_modf_in_ifs_using_later_use(
            Self::recover_collapsed_modf_round(Self::drop_round_spills(output)),
        ))
    }

    fn rewrite_statement(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement),
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::rewrite_semantic(semantic),
                evidence: evidence.clone(),
            },
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body)),
                condition: condition.clone(),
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
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::rewrite_block(body)),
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
                selector: selector.clone(),
                cases: cases
                    .iter()
                    .map(|case| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } = case
                        else {
                            unreachable!("Switch.cases 恒为 SwitchCase 变体")
                        };
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(Self::rewrite_block(body)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect(),
                default: Box::new(Self::rewrite_block(default)),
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
                body: Box::new(Self::rewrite_block(body)),
                handler: Box::new(Self::rewrite_block(handler)),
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

    fn try_round(conditional: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(otherwise),
            evidence,
        } = conditional
        else {
            return None;
        };
        if !Self::looks_like_sign_split(condition)
            || !Self::is_rounding_only(then)
            || !Self::is_rounding_only(otherwise)
        {
            return None;
        }
        let (negative_target, negative_source) = Self::try_rounded_source(then)?;
        let (positive_target, positive_source) = Self::try_rounded_source(otherwise)?;
        if !Self::same_source(&negative_source, &positive_source)
            || local_id(&negative_target) != local_id(&positive_target)
        {
            return None;
        }

        let rounded = round_call(&negative_source, float64(evidence), evidence);
        Some(StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: negative_target,
                    value: rounded,
                },
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        })
    }

    /// Round 是方法的最后一步时（`return Math.Round(x)`），内联进来的几个出口直接就是方法的 return：
    /// `if (x >= 0) { if (r != 0.5) return frintm(x + 0.5); s = 1; } else { if (r != -0.5) return frintp(x - 0.5); s = -1; }
    /// t = Truncate(x); return cselect(((long)t & 1) == 0, t, t + s);`（Dreamteck 的 DMath.Round、GameManager 的
    /// `return Mathf.Round(…)`）。两臂的早返回取整的是同一个 x、恰为 ±0.5 的那一支只给同一个 s 赋常量、末尾按 Truncate(x)
    /// 的奇偶在 t 与 t ± s 里选：从这条 if 到块尾整段就是 `return Math.Round(x)`，末句里包在选择外面的转换原样留着。
    /// float 版（`Mathf.Round`）先把 x 转成 double 再 Truncate、选之前又转回来：两次比较剥掉转换，中间的纯转换局部顺着走。
    /// 小数部分 r 随之没人读，由 `DropUnreadRoundFractions` 删掉。
    fn try_tail_round(
        statements: &[StructuredStatement],
        index: usize,
    ) -> Option<StructuredStatement> {
        if index + 3 > statements.len() {
            return None;
        }
        let StructuredStatement::If {
            condition: split_condition,
            then: split_then,
            otherwise: Some(split_otherwise),
            evidence: split_evidence,
        } = &statements[index]
        else {
            return None;
        };
        if !Self::looks_like_sign_split(split_condition) {
            return None;
        }
        let (first_source, first_step) = Self::tail_arm(split_then)?;
        let (second_source, second_step) = Self::tail_arm(split_otherwise)?;
        if local_id(&first_step) != local_id(&second_step)
            || !Self::same_source(&first_source, &second_source)
        {
            return None;
        }
        let step_id = local_id(&first_step).expect("TailArm 返回局部");
        let (truncated_id, whole) = match &statements[index + 1] {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } => {
                let truncated_id = local_id(target)?;
                let SemanticExpressionKind::Call {
                    display_name,
                    arguments,
                    ..
                } = &value.kind
                else {
                    return None;
                };
                if display_name.as_ref() != "Truncate" || arguments.len() != 1 {
                    return None;
                }
                (truncated_id, Arc::new(arguments[0].clone()))
            }
            _ => return None,
        };
        if !Self::same_source(
            &Self::peel_return(&whole),
            &Self::peel_return(&first_source),
        ) {
            return None;
        }
        let (tail_statement, tail_evidence, return_value) = match &statements[statements.len() - 1]
        {
            StructuredStatement::Semantic {
                statement:
                    stmt @ SemanticStatement {
                        kind: SemanticStatementKind::Return { value: Some(value) },
                        ..
                    },
                evidence,
            } => (stmt.clone(), evidence.clone(), value.clone()),
            _ => return None,
        };

        // Truncate 的结果在选之前可能又转了几次型（double → float）：选择读的是最后那颗。
        let mut parity_local = truncated_id;
        for cursor in index + 2..statements.len() - 1 {
            let (converted_id, from_id) = match &statements[cursor] {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } => {
                    let converted_id = local_id(target)?;
                    let SemanticExpressionKind::Unary { operator, operand } = &value.kind else {
                        return None;
                    };
                    if !matches!(
                        operator.as_ref(),
                        "cast" | "float_convert" | "float_extend" | "float_truncate"
                    ) {
                        return None;
                    }
                    let from_id = local_id(operand)?;
                    (converted_id, from_id)
                }
                _ => return None,
            };
            if from_id != parity_local {
                return None;
            }
            parity_local = converted_id;
        }

        let evidence = split_evidence.clone();
        let round = round_call(&first_source, float64(&evidence), &evidence);
        let replaced = Cell::new(false);
        let rewritten = SemanticExpressionRewrite::expression(
            return_value,
            &|node: Arc<SemanticExpression>| {
                if !replaced.get() && Self::is_parity_select(&node, parity_local, step_id) {
                    replaced.set(true);
                    if matches!(&node.ty, TypeConstraint::Float { width: 32, .. }) {
                        return Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Unary {
                                operator: Arc::from("cast"),
                                operand: round.clone(),
                            },
                            ty: node.ty.clone(),
                            evidence: evidence.clone(),
                        });
                    }
                    return round.clone();
                }
                node
            },
            false,
        );
        if !replaced.get() {
            return None;
        }
        Some(StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(rewritten),
                },
                evidence: tail_statement.evidence.clone(),
            },
            evidence: tail_evidence,
        })
    }

    /// 一侧符号的臂：`if (r != ±0.5) return 取整(x ± 0.5); s = 常数;`。返回取整的源 x 与 s。
    fn tail_arm(
        arm: &StructuredStatement,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let StructuredStatement::Block { statements, .. } = arm else {
            return None;
        };
        if statements.len() != 2 {
            return None;
        }
        let StructuredStatement::If {
            condition: test,
            then: nested_then,
            otherwise: None,
            ..
        } = &statements[0]
        else {
            return None;
        };
        let SemanticExpressionKind::Binary {
            operator,
            left: test_left,
            right: test_right,
        } = &test.kind
        else {
            return None;
        };
        if operator.as_ref() != "!=" {
            return None;
        }
        let StructuredStatement::Block {
            statements: then_statements,
            ..
        } = &**nested_then
        else {
            return None;
        };
        if then_statements.len() != 1 {
            return None;
        }
        let early = match &then_statements[0] {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Return { value: Some(value) },
                        ..
                    },
                ..
            } => value.clone(),
            _ => return None,
        };
        let step = match &statements[1] {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if matches!(target.kind, SemanticExpressionKind::Local { .. })
                && matches!(value.kind, SemanticExpressionKind::Constant { .. }) =>
            {
                target.clone()
            }
            _ => return None,
        };

        if !Self::is_half(test_left) && !Self::is_half(test_right) {
            return None;
        }
        let none: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let peeled = Self::peel_return(&early);
        let source = Self::try_round_input(&peeled, &none)
            .or_else(|| Self::try_round_call(&peeled, &none))?;
        Some((source, step))
    }

    /// 返回值外面的 `abi.return_cast` 与转换。
    fn peel_return(value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
                Self::peel_return(&Arc::new(arguments[0].clone()))
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast" | "float_convert" | "float_extend" | "float_truncate"
                ) =>
            {
                Self::peel_return(operand)
            }
            _ => value.clone(),
        }
    }

    /// 恰为一半时按整数部分的奇偶选：`cselect((… t … & 1) == 0, t, t ± s)`。
    fn is_parity_select(node: &Arc<SemanticExpression>, truncated: i32, step: i32) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &node.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "cselect" | "ssa.select") || arguments.len() != 3 {
            return false;
        }
        let parity = Arc::new(arguments[0].clone());
        let even = Arc::new(arguments[1].clone());
        let odd = Arc::new(arguments[2].clone());
        let has_mask = SemanticExpressionWalk::all(Some(&parity))
            .iter()
            .any(|part| match &part.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "&" => {
                    SemanticConstants::try_int64(right).is_some_and(|bit| bit == 1)
                        || SemanticConstants::try_int64(left).is_some_and(|bit| bit == 1)
                }
                _ => false,
            });
        if !has_mask {
            return false;
        }
        if local_id(&Self::peel_return(&even)) != Some(truncated) {
            return false;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &Self::peel_return(&odd).kind
        else {
            return false;
        };
        if !matches!(operator.as_ref(), "+" | "+f" | "-" | "-f") {
            return false;
        }
        let operands = [Self::peel_return(left), Self::peel_return(right)];
        operands
            .iter()
            .any(|operand| local_id(operand) == Some(truncated))
            && operands
                .iter()
                .any(|operand| local_id(operand) == Some(step))
    }

    /// 臂里只有取整本身：局部赋值（frint / Truncate 之类的纯算术）和嵌套的同类 if。尾巴复制把后续的调用、await、
    /// continue 抄进了臂时不收——整颗 if 换成一句 Round 会把那些一起扔掉。
    fn is_rounding_only(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().all(Self::is_rounding_only)
            }
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Assign {
                                target,
                                value,
                            },
                        ..
                    },
                ..
            } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {
                SemanticExpressionWalk::all(Some(value)).iter().all(|node| {
                    !matches!(
                        node.kind,
                        SemanticExpressionKind::NewObject { .. }
                            | SemanticExpressionKind::NewArray { .. }
                            | SemanticExpressionKind::Await { .. }
                    ) && !matches!(&node.kind, SemanticExpressionKind::Call { display_name, .. }
                        if !matches!(display_name.as_ref(), "Truncate" | "Floor" | "Ceiling" | "Round" | "frintp" | "frintm" | "frintn"))
                })
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::is_rounding_only(then)
                    && otherwise
                        .as_ref()
                        .is_none_or(|otherwise| Self::is_rounding_only(otherwise))
            }
            _ => StructuredContinuation::is_invisible(statement),
        }
    }

    fn rewrite_semantic(statement: &SemanticStatement) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite_expr(value),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite_expr(value),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite_expr(value)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite_expr(value),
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
                    condition: Self::rewrite_expr(condition),
                    true_block: *true_block,
                    false_block: *false_block,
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
                    arguments: arguments
                        .iter()
                        .map(|argument| (*Self::rewrite_expr(&Arc::new(argument.clone()))).clone())
                        .collect(),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_expr(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "ssa.select" && arguments.len() == 3)
            && let Some(unwrapped) = FloatToIntSentinel::is_select(expression)
        {
            let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind
            else {
                unreachable!("checked above")
            };
            // fcvtzs 到 X 寄存器时哨兵是 long.MinValue，转换必须是 (long)，不是 (int)。
            let width = if Self::is_long_min(&arguments[1])
                || Self::is_long_min(&arguments[2])
                || Self::conversion_width(&arguments[2]) == 64
            {
                64
            } else {
                32
            };
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("float_convert"),
                    operand: Self::rewrite_expr(&unwrapped),
                },
                ty: TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Signed,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: expression.evidence.clone(),
            });
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let mut cloned = (**expression).clone();
                let SemanticExpressionKind::Call {
                    receiver: call_receiver,
                    arguments: call_arguments,
                    ..
                } = &mut cloned.kind
                else {
                    unreachable!("checked above")
                };
                *call_receiver = receiver
                    .as_ref()
                    .map(|receiver| Self::rewrite_expr(receiver));
                *call_arguments = arguments
                    .iter()
                    .map(|argument| (*Self::rewrite_expr(&Arc::new(argument.clone()))).clone())
                    .collect();
                Arc::new(cloned)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite_expr(left),
                    right: Self::rewrite_expr(right),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite_expr(operand),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut cloned = (**expression).clone();
                let SemanticExpressionKind::NewObject {
                    arguments: object_arguments,
                    ..
                } = &mut cloned.kind
                else {
                    unreachable!("checked above")
                };
                *object_arguments = arguments
                    .iter()
                    .map(|argument| (*Self::rewrite_expr(&Arc::new(argument.clone()))).clone())
                    .collect();
                Arc::new(cloned)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut cloned = (**expression).clone();
                let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: intrinsic_arguments,
                    ..
                } = &mut cloned.kind
                else {
                    unreachable!("checked above")
                };
                *intrinsic_arguments = arguments
                    .iter()
                    .map(|argument| (*Self::rewrite_expr(&Arc::new(argument.clone()))).clone())
                    .collect();
                Arc::new(cloned)
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut cloned = (**expression).clone();
                let SemanticExpressionKind::Field {
                    receiver: field_receiver,
                    ..
                } = &mut cloned.kind
                else {
                    unreachable!("checked above")
                };
                *field_receiver = receiver
                    .as_ref()
                    .map(|receiver| Self::rewrite_expr(receiver));
                Arc::new(cloned)
            }
            _ => expression.clone(),
        }
    }

    /// banker's rounding 会先 `modf(x, &iptr)` 或把 double 打到栈槽（`call.unknown(sp+K, x)`）。
    /// 2020–6000 的 mscorlib 都这样。折成 `Math.Round` 之后那次写和被破坏的寄存器都没人用了。
    /// `Round` 常嵌在 `(acc + (float)Round(x))` 里，不能只认独立赋值。
    fn drop_round_spills(statements: Vec<StructuredStatement>) -> Vec<StructuredStatement> {
        let mut sources: HashSet<i32> = HashSet::new();
        for statement in statements.iter() {
            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = statement
            {
                Self::collect_round_sources(semantic, &mut sources);
            }
        }

        if sources.is_empty() {
            return statements;
        }

        statements
            .into_iter()
            .filter(|statement| match statement {
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                } => !Self::is_round_spill(semantic, &sources),
                _ => true,
            })
            .collect()
    }

    fn collect_round_sources(statement: &SemanticStatement, sources: &mut HashSet<i32>) {
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } = &expression.kind
                && display_name.as_ref() == "Round"
                && arguments.len() == 1
                && let Some(id) = local_id(&arguments[0])
            {
                sources.insert(id);
            }
        }

        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let Some(id) = local_id(target)
            && matches!(&value.kind, SemanticExpressionKind::Call { display_name, .. } if display_name.as_ref() == "Round")
        {
            sources.insert(id);
        }
    }

    fn is_round_spill(statement: &SemanticStatement, sources: &HashSet<i32>) -> bool {
        if let SemanticStatementKind::Assign { value, .. } = &statement.kind
            && let SemanticExpressionKind::Unknown { reason, .. } = &value.kind
            && reason.starts_with("调用破坏了 caller-saved")
        {
            return true;
        }

        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return false;
        };

        if Self::is_modf_name(name)
            && arguments
                .iter()
                .any(|argument| matches!(local_id(argument), Some(id) if sources.contains(&id)))
        {
            return true;
        }

        name.as_ref() == "call.unknown"
            && arguments.len() == 2
            && matches!(local_id(&arguments[1]), Some(spilled) if sources.contains(&spilled))
            && Self::is_stack_address(&Arc::new(arguments[0].clone()))
    }

    fn is_modf_name(name: &str) -> bool {
        let leaf = name.strip_prefix("call.").unwrap_or(name);
        matches!(leaf, "modf" | "modff")
    }

    /// 共享的 banker-round 尾被收成 `if (x>=0) goto L else L` 之后，
    /// 结构化里只剩 `modf(tmp, x)`，真正的 `Round` 结果局部还是 Default。
    /// 2020–6000 的 `Mathf.RoundToInt` 都是这次 `modf` 加后面的 frint 树；
    /// 树丢了就把 `modf` 收成对那个未赋值浮点局部的 `Round(x)`。
    fn recover_collapsed_modf_round(
        mut statements: Vec<StructuredStatement>,
    ) -> Vec<StructuredStatement> {
        let mut output: Vec<StructuredStatement> = Vec::new();
        for index in 0..statements.len() {
            let statement = statements[index].clone();
            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: value_expr },
                        ..
                    },
                ..
            } = &statement
                && let SemanticExpression {
                    kind:
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        },
                    evidence,
                    ..
                } = &**value_expr
                && Self::is_modf_name(name)
                && let Some(value) = Self::try_modf_value(arguments)
                && let Some(target) = Self::try_bind_float_hole(&mut statements, index)
            {
                let _ = value_expr;
                output.push(StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: round_call(
                                &Self::peel_convert(&value),
                                target.ty.clone(),
                                evidence,
                            ),
                        },
                        evidence: evidence.clone(),
                    },
                    evidence: evidence.clone(),
                });
                continue;
            }

            output.push(statement);
        }

        output
    }

    fn try_modf_value(arguments: &[SemanticExpression]) -> Option<Arc<SemanticExpression>> {
        let mut skipped_destination = false;
        for argument in arguments {
            if !skipped_destination && Self::is_modf_destination(argument) {
                skipped_destination = true;
                continue;
            }

            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &argument.kind
                && (name.starts_with("runtime.methodinfo") || name.starts_with("metadata.method"))
            {
                continue;
            }

            return Some(Arc::new(argument.clone()));
        }

        None
    }

    fn is_modf_destination(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized"))
            || matches!(expression.kind, SemanticExpressionKind::Local { .. })
            || matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+" | "-" | "add" | "sub"))
    }

    fn peel_convert(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "float_convert" =>
            {
                operand.clone()
            }
            _ => expression.clone(),
        }
    }

    fn is_compiler_temp(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    fn try_unassigned_float_use(
        statements: &[StructuredStatement],
        after: usize,
    ) -> Option<Arc<SemanticExpression>> {
        let mut assigned: HashSet<i32> = HashSet::new();
        for (index, statement) in statements.iter().enumerate() {
            let (local, value) = match statement {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } => match local_id(target) {
                    Some(local) => (local, value),
                    None => continue,
                },
                _ => continue,
            };
            if Self::is_compiler_temp(value) {
                continue;
            }

            if index < after {
                assigned.insert(local);
            }
        }

        for statement in statements.iter().skip(after + 1) {
            let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = statement
            else {
                continue;
            };

            if let SemanticStatementKind::Assign {
                target,
                value: assigned_value,
            } = &semantic.kind
                && let Some(written) = local_id(target)
                && !Self::is_compiler_temp(assigned_value)
            {
                assigned.insert(written);
            }

            for expression in SemanticExpressionWalk::all_statement(semantic) {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && matches!(expression.ty, TypeConstraint::Float { .. })
                    && !assigned.contains(id)
                {
                    return Some(expression);
                }
            }
        }

        None
    }

    /// 丢失的 frint 结果要么还是未赋值浮点局部，要么发射成 `Format(..., default(float))` 这种 Default 洞。
    /// 后者要先抬一个局部再绑。2020–6000 的 `Mathf.RoundToInt` 都是这次 `modf` 加后面的结果使用点。
    fn try_bind_float_hole(
        statements: &mut Vec<StructuredStatement>,
        after: usize,
    ) -> Option<Arc<SemanticExpression>> {
        Self::try_unassigned_float_use(statements, after)
            .or_else(|| Self::try_replace_default_float_use(statements, after))
    }

    fn try_replace_default_float_use(
        statements: &mut Vec<StructuredStatement>,
        after: usize,
    ) -> Option<Arc<SemanticExpression>> {
        for index in after + 1..statements.len() {
            let (semantic, outer_evidence) = match &statements[index] {
                StructuredStatement::Semantic {
                    statement: semantic,
                    evidence,
                } => (semantic.clone(), evidence.clone()),
                _ => continue,
            };
            let Some((hole_type, evidence)) = Self::try_first_default_float_hole(&semantic) else {
                continue;
            };

            let ty = if matches!(hole_type, TypeConstraint::Float { .. }) {
                hole_type
            } else {
                float64(&evidence)
            };
            let target = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: Self::next_local_id(statements),
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty,
                evidence: evidence.clone(),
            });
            let Some(rewritten) = Self::try_replace_default_float_in_statement(&semantic, &target)
            else {
                continue;
            };

            statements[index] = StructuredStatement::Semantic {
                statement: rewritten,
                evidence: outer_evidence,
            };
            return Some(target);
        }

        None
    }

    fn try_first_default_float_hole(
        statement: &SemanticStatement,
    ) -> Option<(TypeConstraint, EvidenceSet)> {
        for expression in SemanticExpressionWalk::all_statement(statement) {
            let SemanticExpressionKind::Call { arguments, .. } = &expression.kind else {
                continue;
            };
            for argument in arguments.iter() {
                if Self::is_default_float_hole(argument) {
                    return Some((argument.ty.clone(), argument.evidence.clone()));
                }
            }
        }

        None
    }

    fn is_default_float_hole(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized"))
            && matches!(expression.ty, TypeConstraint::Float { .. })
    }

    fn try_replace_default_float_in_statement(
        statement: &SemanticStatement,
        target: &Arc<SemanticExpression>,
    ) -> Option<SemanticStatement> {
        match &statement.kind {
            SemanticStatementKind::Assign {
                target: assign_target,
                value,
            } if Self::try_replace_default_float(value, target).is_some() => {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: assign_target.clone(),
                        value: Self::try_replace_default_float(value, target)?,
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::Expression { value }
                if Self::try_replace_default_float(value, target).is_some() =>
            {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Self::try_replace_default_float(value, target)?,
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::Return { value: Some(value) }
                if Self::try_replace_default_float(value, target).is_some() =>
            {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Self::try_replace_default_float(value, target),
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            _ => None,
        }
    }

    fn try_replace_default_float(
        expression: &Arc<SemanticExpression>,
        target: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call { arguments, .. } = &expression.kind else {
            return None;
        };
        for (index, argument) in arguments.iter().enumerate() {
            let replacement = if Self::is_default_float_hole(argument) {
                Some((**target).clone())
            } else {
                Self::try_replace_default_float(&Arc::new(argument.clone()), target)
                    .map(|inner| (*inner).clone())
            };
            if let Some(replacement_value) = replacement {
                let mut new_arguments: Vec<SemanticExpression> =
                    arguments.iter().cloned().collect();
                new_arguments[index] = replacement_value;
                let mut cloned = (**expression).clone();
                let SemanticExpressionKind::Call {
                    arguments: call_arguments,
                    ..
                } = &mut cloned.kind
                else {
                    unreachable!("checked above")
                };
                *call_arguments = Arc::from(new_arguments);
                return Some(Arc::new(cloned));
            }
        }

        None
    }

    fn next_local_id(statements: &[StructuredStatement]) -> i32 {
        StructuredLocalNumbering::next_outer_id(
            statements
                .iter()
                .flat_map(Self::locals_in)
                .filter_map(|local| local_id(&local)),
        )
    }

    fn locals_in(statement: &StructuredStatement) -> Vec<Arc<SemanticExpression>> {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                SemanticExpressionWalk::all_statement(statement)
                    .into_iter()
                    .filter(|expression| {
                        matches!(expression.kind, SemanticExpressionKind::Local { .. })
                    })
                    .collect()
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                let mut result: Vec<Arc<SemanticExpression>> =
                    SemanticExpressionWalk::all(Some(condition))
                        .into_iter()
                        .filter(|expression| {
                            matches!(expression.kind, SemanticExpressionKind::Local { .. })
                        })
                        .collect();
                result.extend(Self::nested_block_locals(then));
                if let Some(otherwise) = otherwise {
                    result.extend(Self::nested_block_locals(otherwise));
                }
                result
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().flat_map(Self::locals_in).collect()
            }
            _ => Vec::new(),
        }
    }

    fn nested_block_locals(block: &StructuredStatement) -> Vec<Arc<SemanticExpression>> {
        match block {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().flat_map(Self::locals_in).collect()
            }
            _ => Self::locals_in(block),
        }
    }

    fn contains_modf(conditional: &StructuredStatement) -> bool {
        let StructuredStatement::If {
            then, otherwise, ..
        } = conditional
        else {
            return false;
        };
        Self::has_modf(then)
            || otherwise
                .as_ref()
                .is_some_and(|otherwise| Self::has_modf(otherwise))
    }

    fn has_modf(block: &StructuredStatement) -> bool {
        for statement in Self::walk(block) {
            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: value_expr },
                        ..
                    },
                ..
            } = &statement
                && let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value_expr.kind
                && Self::is_modf_name(name)
            {
                return true;
            }
        }

        false
    }

    /// `if (…) { modf(x); 格式串 } Format(…, 未赋值浮点)`：Round 结果在 if 之后才用，两臂里的 `modf` 要一起收。
    fn recover_modf_in_ifs_using_later_use(
        mut statements: Vec<StructuredStatement>,
    ) -> Vec<StructuredStatement> {
        let mut output: Vec<StructuredStatement> = Vec::new();
        for index in 0..statements.len() {
            let statement = statements[index].clone();
            if matches!(statement, StructuredStatement::If { .. })
                && Self::contains_modf(&statement)
                && let Some(target) = Self::try_bind_float_hole(&mut statements, index)
            {
                let StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } = &statement
                else {
                    unreachable!("checked above")
                };
                output.push(StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(Self::replace_modf_with_round(then, &target)),
                    otherwise: otherwise.as_ref().map(|otherwise| {
                        Box::new(Self::replace_modf_with_round(otherwise, &target))
                    }),
                    evidence: evidence.clone(),
                });
                continue;
            }

            output.push(statement);
        }

        output
    }

    fn replace_modf_with_round(
        block: &StructuredStatement,
        target: &Arc<SemanticExpression>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut result: Vec<StructuredStatement> = Vec::new();
        for statement in statements.iter() {
            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: value_expr },
                        ..
                    },
                ..
            } = statement
                && let SemanticExpression {
                    kind:
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        },
                    evidence,
                    ..
                } = &**value_expr
                && Self::is_modf_name(name)
                && let Some(value) = Self::try_modf_value(arguments)
            {
                result.push(StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: round_call(
                                &Self::peel_convert(&value),
                                target.ty.clone(),
                                evidence,
                            ),
                        },
                        evidence: evidence.clone(),
                    },
                    evidence: evidence.clone(),
                });
                continue;
            }

            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } = statement
            {
                result.push(StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(Self::replace_modf_with_round(then, target)),
                    otherwise: otherwise.as_ref().map(|otherwise| {
                        Box::new(Self::replace_modf_with_round(otherwise, target))
                    }),
                    evidence: evidence.clone(),
                });
                continue;
            }

            result.push(statement.clone());
        }

        StructuredStatementFactory::block(result)
    }

    fn is_stack_address(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return false;
        };
        matches!(operator.as_ref(), "+" | "-" | "add")
            && (matches!(left.kind, SemanticExpressionKind::Local { .. })
                || matches!(right.kind, SemanticExpressionKind::Local { .. }))
            && (matches!(left.kind, SemanticExpressionKind::Constant { .. })
                || matches!(right.kind, SemanticExpressionKind::Constant { .. }))
    }

    fn looks_like_sign_split(condition: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return false;
        };
        matches!(operator.as_ref(), "<" | "<=" | ">" | ">=")
            && (Self::is_zero(left) || Self::is_zero(right))
    }

    fn try_rounded_source(
        block: &StructuredStatement,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        // `frintp(v)` 里的 `v` 常常是一颗单独的局部：`v = x - 0.5` 被降层分成两条语句
        // （实测 `SeaWaterPlane::ComputeSettingsHash`：`v0#448 = v8#377 + (-0.5)` 与
        // `v9#450 = frintp(v0#448)`），`StripHalfAdjustment` 看不见 ±0.5，源就落成那颗
        // 局部——它随后跟分支一起消失，发射层只能印 `Round(Default())`。
        // 顺序遍历时把赋值记下来，取用点之前的那一版。
        let mut definitions: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for statement in Self::walk(block) {
            let (target, value) = match &statement {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } => match local_id(target) {
                    Some(_) => (target.clone(), value.clone()),
                    None => continue,
                },
                _ => continue,
            };

            if let Some(source) = Self::try_round_input(&value, &definitions)
                .or_else(|| Self::try_round_call(&value, &definitions))
            {
                return Some((target, source));
            }

            definitions.insert(local_id(&target).expect("checked above"), value);
        }

        None
    }

    fn try_round_input(
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if matches!(
            name.as_ref(),
            "arm64.frintp" | "arm64.frintm" | "arm64.frintn" | "arm64.frinta"
        ) && arguments.len() == 1
        {
            return Some(Self::strip_through(
                &Arc::new(arguments[0].clone()),
                definitions,
            ));
        }
        None
    }

    fn try_round_call(
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } = &value.kind
        else {
            return None;
        };
        if matches!(
            display_name.as_ref(),
            "Ceiling" | "Floor" | "Round" | "frintp" | "frintm" | "frintn"
        ) && arguments.len() == 1
        {
            return Some(Self::strip_through(
                &Arc::new(arguments[0].clone()),
                definitions,
            ));
        }
        None
    }

    /// 先把 `±0.5` 剥掉；剥不动而实参是颗局部时，看它用到这里为止的定义再剥一次。
    /// 只看一层、只在第一次剥不动时兜底——不会把已经剥好的表达式改坏。
    fn strip_through(
        rounded: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        if let Some(stripped) = Self::strip_half_adjustment(rounded) {
            return stripped;
        }

        if let SemanticExpressionKind::Local { id, .. } = &rounded.kind
            && let Some(definition) = definitions.get(id)
            && let Some(stripped) = Self::strip_half_adjustment(definition)
        {
            return stripped;
        }

        rounded.clone()
    }

    fn strip_half_adjustment(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "+f" | "-" | "-f") {
            return None;
        }
        if Self::is_half(right) {
            return Some(left.clone());
        }
        if Self::is_half(left) {
            return Some(right.clone());
        }
        None
    }

    fn is_long_min(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        match value {
            ConstValue::I64(v) => *v == i64::MIN,
            ConstValue::U64(v) => *v == 0x8000_0000_0000_0000u64,
            _ => false,
        }
    }

    fn conversion_width(expression: &SemanticExpression) -> i32 {
        if matches!(&expression.kind, SemanticExpressionKind::Unary { operator, .. }
            if matches!(operator.as_ref(), "float_convert" | "int_convert" | "uint_convert" | "cast"))
            && matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width >= 64)
        {
            64
        } else {
            32
        }
    }

    fn is_half(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        match value {
            ConstValue::F32(number) => number.abs() == 0.5f32,
            ConstValue::F64(number) => number.abs() == 0.5f64,
            ConstValue::U32(bits) => matches!(*bits, 0x3F00_0000 | 0xBF00_0000),
            ConstValue::I32(bits) => matches!(*bits as u32, 0x3F00_0000 | 0xBF00_0000),
            ConstValue::U64(bits) => matches!(*bits, 0x3FE0_0000_0000_0000 | 0xBFE0_0000_0000_0000),
            ConstValue::I64(bits) => {
                matches!(*bits as u64, 0x3FE0_0000_0000_0000 | 0xBFE0_0000_0000_0000)
            }
            _ => false,
        }
    }

    fn is_zero(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        match value {
            ConstValue::F32(number) => *number == 0.0,
            ConstValue::F64(number) => *number == 0.0,
            ConstValue::I32(number) => *number == 0,
            ConstValue::I64(number) => *number == 0,
            ConstValue::U32(number) => *number == 0,
            ConstValue::U64(number) => *number == 0,
            _ => false,
        }
    }

    fn same_source(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        FloatToIntSentinel::same_value(left, right)
    }

    fn walk(block: &StructuredStatement) -> Vec<StructuredStatement> {
        let mut result: Vec<StructuredStatement> = Vec::new();
        Self::walk_into(block, &mut result);
        result
    }

    fn walk_into(block: &StructuredStatement, result: &mut Vec<StructuredStatement>) {
        let StructuredStatement::Block { statements, .. } = block else {
            result.push(block.clone());
            return;
        };
        for statement in statements.iter() {
            result.push(statement.clone());
            if let StructuredStatement::If {
                then, otherwise, ..
            } = statement
            {
                Self::walk_into(then, result);
                if let Some(otherwise) = otherwise {
                    Self::walk_into(otherwise, result);
                }
            }
        }
    }
}

impl IStructuredResugaringPass for MathRoundResugarPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if !matches!(&*body, StructuredStatement::Block { .. }) {
            return body;
        }
        let rewritten = MathRoundResugarPass::rewrite_block(&body);
        Box::new(MathRoundResugarPass::drop_unread_round_fractions(
            &rewritten,
        ))
    }
}
