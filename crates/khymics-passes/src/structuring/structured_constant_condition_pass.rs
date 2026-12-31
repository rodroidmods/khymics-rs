//! Port of `Khymics.Decompiler/Structuring/StructuredConstantConditionPass.cs` (512 lines):
//! 条件全由常量构成的 if：恒真只留 then 臂，恒假只留 else 臂，判断本身删掉。
//!
//! 常量代进条件之后才露出来：leave 目标分派剩下的上界比较（`if ((uint)13 <= 13) return;`）、
//! 已证不为空之后的判空（`if (null != null)`）。源码里没有这句判断。
//! 只求整数 / bool / null 常量上的六种比较、`!`、`&&`、`||` 与位宽转换；参与比较的值都要落在
//! 各自位宽的非负半区（有符号、无符号两种读法一致），否则不下结论。条件里有局部、字段、调用的不动。
//! 丢掉的那一臂里有标签时不动：别处的 goto 还可能跳进来。
//!
//! 外层守卫已经定下的条件同样是常量：外层 if 的条件只读局部、按值形参、常量和局部数组的 Length 时，进 then 臂它为真、进 else 臂为假，
//! 守卫子句（一臂 return / throw / break / continue）之后为另一臂的值，while / for 的体开头条件为真；直到某一句可能改写其中的局部为止
//! （进循环、try 时先按整句的写去掉）。内层同一个条件或它的取反因此恒真 / 恒假：clang 把同一个判断复制进汇合后的各路
//! （g3 ObjectBreak.RefreshFallCheck 的 `if (vertices.Length < 1) {…} else {…; if (vertices.Length >= 1) {…}}`）。
//! 读字段、调用的条件不算（别的线程、调用都改得了，双重检查的 `_instance == null` 是源码）；lambda 里提到的局部不算；
//! 方法里有标签时不推（goto 可能绕过外层守卫跳进来）。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreMap, SemanticExpressionWalk as CoreWalk, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

use crate::semantics::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::{FlowEquivalence, StructuralEquality};
use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

const RELATIONS: [&str; 8] = ["==", "!=", "<", "<=", ">", ">=", "&&", "||"];
const CONVERSIONS: [&str; 7] = [
    "!",
    "truncate",
    "zero_extend",
    "sign_extend",
    "int_convert",
    "uint_convert",
    "cast",
];

/// C# `Known`：守卫定下的一个条件——在这里它的值是 `value`，读的局部 / 形参是 `reads`。
#[derive(Clone)]
struct Known {
    condition: Arc<SemanticExpression>,
    value: bool,
    reads: Arc<[SemanticExpression]>,
}

type KnownList = Vec<Known>;

struct Rewriter {
    #[allow(dead_code)] // faithful to C# field; read only via Known tracking in C# original
    tracking: bool,
    captured: HashSet<i32>,
}

impl Rewriter {
    fn block(&self, block: &StructuredStatement, mut known: KnownList) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            let rewritten = self.nested(statement, &known);

            let mut folded = false;
            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } = &rewritten
            {
                if let Some(truth) = evaluate(condition).or_else(|| Self::decide(condition, &known))
                {
                    // 丢掉的那一臂里有标签时不动：别处的 goto 还可能跳进来。
                    let dead: Option<&StructuredStatement> = if truth {
                        otherwise.as_deref()
                    } else {
                        Some(then.as_ref())
                    };
                    if !has_label(dead) {
                        folded = true;
                        let taken: Option<&StructuredStatement> = if truth {
                            Some(then.as_ref())
                        } else {
                            otherwise.as_deref()
                        };
                        if let Some(taken) = taken {
                            if let StructuredStatement::Block {
                                statements: taken_statements,
                                ..
                            } = taken
                            {
                                output.extend(taken_statements.iter().cloned());
                            }
                            known = Self::after(known, taken);
                        }
                    }
                }
            }
            if folded {
                continue;
            }

            output.push(rewritten.clone());
            known = Self::after(known, &rewritten);
            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } = &rewritten
            {
                // 守卫子句：落不出去的那一臂走不到后面，后面的路上条件是另一臂的值（另一臂不改写它读的局部）。
                let else_falls = otherwise
                    .as_ref()
                    .is_some_and(|otherwise| Self::falls_through(otherwise));
                if !Self::falls_through(then)
                    && (otherwise.is_none()
                        || (else_falls && !self.rewrites(otherwise.as_deref().unwrap(), condition)))
                {
                    known = self.with(known, condition.clone(), false);
                } else if let Some(otherwise) = otherwise
                    && !Self::falls_through(otherwise)
                    && Self::falls_through(then)
                    && !self.rewrites(then, condition)
                {
                    known = self.with(known, condition.clone(), true);
                }
            }
        }

        StructuredStatementFactory::block(output)
    }

    fn nested(&self, statement: &StructuredStatement, known: &KnownList) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => self.simplify_semantic(statement, semantic, known),
            StructuredStatement::Block { .. } => self.block(statement, known.clone()),
            StructuredStatement::If { .. } => self.simplify_if(statement, known),
            StructuredStatement::While { .. } => self.simplify_while(statement, known),
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body, Self::after(known.clone(), statement))),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For { .. } => self.simplify_for(statement, known),
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(self.block(body, Self::after(known.clone(), statement))),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(self.block(body, Self::after(known.clone(), statement))),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let after = Self::after(known.clone(), statement);
                StructuredStatement::Switch {
                    selector: self.simplify_selects(selector.clone(), known),
                    cases: Arc::from(
                        cases
                            .iter()
                            .map(|item| {
                                if let StructuredStatement::SwitchCase {
                                    matches,
                                    body,
                                    evidence,
                                    includes_default,
                                } = item
                                {
                                    StructuredStatement::SwitchCase {
                                        matches: matches.clone(),
                                        body: Box::new(self.block(body, after.clone())),
                                        evidence: evidence.clone(),
                                        includes_default: *includes_default,
                                    }
                                } else {
                                    item.clone()
                                }
                            })
                            .collect::<Vec<_>>(),
                    ),
                    default: Box::new(self.block(default, after)),
                    evidence: evidence.clone(),
                }
            }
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
            } => {
                let after = Self::after(known.clone(), statement);
                StructuredStatement::Try {
                    body: Box::new(self.block(body, after.clone())),
                    handler: Box::new(self.block(handler, after.clone())),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: if catches.is_empty() {
                        catches.clone()
                    } else {
                        Arc::from(
                            catches
                                .iter()
                                .map(|clause| CatchClause {
                                    body: Box::new(self.block(&clause.body, after.clone())),
                                    evidence: clause.evidence.clone(),
                                    exception: clause.exception.clone(),
                                    catch_type: clause.catch_type.clone(),
                                    filter: clause
                                        .filter
                                        .clone()
                                        .map(|filter| self.simplify_selects(filter, &after)),
                                })
                                .collect::<Vec<_>>(),
                        )
                    },
                    finally: finally
                        .as_ref()
                        .map(|fin| Box::new(self.block(fin, after.clone()))),
                    is_fault: *is_fault,
                }
            }
            other => other.clone(),
        }
    }

    fn simplify_while(
        &self,
        statement: &StructuredStatement,
        known: &KnownList,
    ) -> StructuredStatement {
        let StructuredStatement::While {
            condition,
            body,
            evidence,
        } = statement
        else {
            return statement.clone();
        };
        // 循环条件在回边上每轮都会重新求值：只能用循环体不修改的事实化简条件，绝不能把循环前的一次性条件带进后续迭代。
        let invariant = Self::after(known.clone(), statement);
        let condition = self.simplify_selects(condition.clone(), &invariant);
        let body_known = self.with(
            Self::evaluated(invariant, &condition),
            condition.clone(),
            true,
        );
        StructuredStatement::While {
            condition,
            body: Box::new(self.block(body, body_known)),
            evidence: evidence.clone(),
        }
    }

    fn simplify_for(
        &self,
        statement: &StructuredStatement,
        known: &KnownList,
    ) -> StructuredStatement {
        let StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            evidence,
            extra_initializers,
            extra_iterators,
        } = statement
        else {
            return statement.clone();
        };
        let invariant = Self::after(known.clone(), statement);
        let condition = self.simplify_selects(condition.clone(), &invariant);
        let body_known = self.with(
            Self::evaluated(invariant, &condition),
            condition.clone(),
            true,
        );
        StructuredStatement::For {
            initializer: initializer.clone(),
            condition,
            iterator: iterator.clone(),
            body: Box::new(self.block(body, body_known)),
            evidence: evidence.clone(),
            extra_initializers: extra_initializers.clone(),
            extra_iterators: extra_iterators.clone(),
        }
    }

    fn simplify_if(
        &self,
        statement: &StructuredStatement,
        known: &KnownList,
    ) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = statement
        else {
            return statement.clone();
        };
        let condition = self.simplify_selects(condition.clone(), known);
        // 条件自己也可能写局部（`if (TryGet(out x))`）：先去掉它改写了的事实，再记它定下的值。
        let after_cond = Self::evaluated(known.clone(), &condition);
        let then_known = self.with(after_cond.clone(), condition.clone(), true);
        StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(self.block(then, then_known)),
            otherwise: otherwise.as_ref().map(|otherwise| {
                let else_known = self.with(after_cond.clone(), condition.clone(), false);
                Box::new(self.block(otherwise, else_known))
            }),
            evidence: evidence.clone(),
        }
    }

    /// 化简语句内的 `ssa.select` / `cselect`（含赋值目标的接收者与下标）：
    /// 两臂结构相同（`c ? x : x`）直接取 `x`；条件由常量或外层已知守卫定下真假时直接取对应臂，
    /// 既消除冗余三元也避免 `(flag ? a : b).y = v` 触发 CS0131。
    fn simplify_semantic(
        &self,
        node: &StructuredStatement,
        semantic: &SemanticStatement,
        known: &KnownList,
    ) -> StructuredStatement {
        let StructuredStatement::Semantic { evidence, .. } = node else {
            return node.clone();
        };
        let simplified = CoreMap::map_reads(
            semantic,
            &|expr| self.simplify_selects(expr, known),
            Some(&|target: Arc<SemanticExpression>| {
                if matches!(&target.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "ssa.select" | "cselect"))
                {
                    Self::simplify_select_node(target, known)
                } else {
                    target
                }
            }),
        );
        if simplified == *semantic {
            node.clone()
        } else {
            StructuredStatement::Semantic {
                statement: simplified,
                evidence: evidence.clone(),
            }
        }
    }

    fn simplify_selects(
        &self,
        expression: Arc<SemanticExpression>,
        known: &KnownList,
    ) -> Arc<SemanticExpression> {
        CoreMap::map_evaluated(expression, &|node| Self::simplify_select_node(node, known))
    }

    fn simplify_select_node(
        node: Arc<SemanticExpression>,
        known: &KnownList,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &node.kind
        else {
            return node;
        };
        if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
            return node;
        }
        let cond = Arc::new(arguments[0].clone());
        let when_true = Arc::new(arguments[1].clone());
        let when_false = Arc::new(arguments[2].clone());

        if StructuralEquality::equal_expression(&arguments[1], &arguments[2])
            && FlowEquivalence::is_pure(&cond)
        {
            return when_true;
        }

        if let Some(truth) = evaluate(&cond).or_else(|| Self::decide(&cond, known)) {
            return if truth { when_true } else { when_false };
        }

        node
    }

    /// 按短路求值顺序用已定下的条件判真值；判不出的部分不跳过（只在左边已定时才看右边）。
    fn decide(condition: &Arc<SemanticExpression>, known: &KnownList) -> Option<bool> {
        if known.is_empty() {
            return None;
        }

        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "!" && Self::decide(operand, known).is_some() =>
            {
                Self::decide(operand, known).map(|inner| !inner)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" => match Self::decide(left, known) {
                Some(false) => Some(false),
                Some(true) => Self::decide(right, known),
                None => Self::lookup(condition, known),
            },
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" => match Self::decide(left, known) {
                Some(true) => Some(true),
                Some(false) => Self::decide(right, known),
                None => Self::lookup(condition, known),
            },
            _ => Self::lookup(condition, known),
        }
    }

    fn lookup(condition: &Arc<SemanticExpression>, known: &KnownList) -> Option<bool> {
        for fact in known.iter().rev() {
            if StructuralEquality::equal_expression(condition, &fact.condition) {
                return Some(fact.value);
            }

            let negated_fact = StructuredStatementFactory::negate(&fact.condition);
            let negated_condition = StructuredStatementFactory::negate(condition);
            if StructuralEquality::equal_expression(condition, &negated_fact)
                || StructuralEquality::equal_expression(&negated_condition, &fact.condition)
            {
                return Some(!fact.value);
            }
        }

        None
    }

    /// 条件在这条路上取 `value`：条件读得住（`Reads`）才记；
    /// 真的 `a && b`、假的 `a || b` 两边各记一条。
    fn with(
        &self,
        mut known: KnownList,
        condition: Arc<SemanticExpression>,
        value: bool,
    ) -> KnownList {
        let Some(reads) = self.reads(&condition) else {
            return known;
        };
        known.push(Known {
            condition: condition.clone(),
            value,
            reads,
        });
        match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" && value => {
                let known = self.with(known, left.clone(), true);
                self.with(known, right.clone(), true)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" && !value => {
                let known = self.with(known, left.clone(), false);
                self.with(known, right.clone(), false)
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                self.with(known, operand.clone(), !value)
            }
            _ => known,
        }
    }

    /// 条件读的局部 / 按值形参；读了别的（字段、调用、lambda 里提到的局部）为 null。
    fn reads(&self, condition: &SemanticExpression) -> Option<Arc<[SemanticExpression]>> {
        let mut reads: Vec<SemanticExpression> = Vec::new();
        if self.visit_reads(condition, &mut reads) && !reads.is_empty() {
            Some(Arc::from(reads))
        } else {
            None
        }
    }

    fn visit_reads(&self, node: &SemanticExpression, reads: &mut Vec<SemanticExpression>) -> bool {
        match &node.kind {
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Local { id, .. } if !self.captured.contains(id) => {
                reads.push(node.clone());
                true
            }
            SemanticExpressionKind::Parameter { index, .. }
                if *index >= 0 && !ByRefParameterAccessFolding::is_by_ref(node) =>
            {
                reads.push(node.clone());
                true
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(array),
                ..
            } if key.name.as_ref() == "Length"
                && is_local_or_value_parameter(array)
                && ManagedArrayType::is_array(&array.ty) =>
            {
                self.visit_reads(array, reads)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if RELATIONS.contains(&operator.as_ref()) => {
                self.visit_reads(left, reads) && self.visit_reads(right, reads)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if CONVERSIONS.contains(&operator.as_ref()) =>
            {
                self.visit_reads(operand, reads)
            }
            _ => false,
        }
    }

    fn evaluated(mut known: KnownList, condition: &Arc<SemanticExpression>) -> KnownList {
        let statement = StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: condition.clone(),
                },
                evidence: condition.evidence.clone(),
            },
            evidence: condition.evidence.clone(),
        };
        known = Self::after(std::mem::take(&mut known), &statement);
        known
    }

    fn after(mut known: KnownList, statement: &StructuredStatement) -> KnownList {
        if known.is_empty() {
            return known;
        }
        known.retain(|fact| !fact.reads.iter().any(|read| Self::writes(statement, read)));
        known
    }

    fn rewrites(
        &self,
        statement: &StructuredStatement,
        condition: &Arc<SemanticExpression>,
    ) -> bool {
        match self.reads(condition) {
            None => true,
            Some(reads) => reads.iter().any(|read| Self::writes(statement, read)),
        }
    }

    fn writes(statement: &StructuredStatement, read: &SemanticExpression) -> bool {
        StructuredLocalWrites::writes_same(statement, &|node: &SemanticExpression| match (
            &node.kind, &read.kind,
        ) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        })
    }

    /// 块能不能正常落出：末句是 return / throw / break / continue / goto 就不能（只看末句，保守）。
    fn falls_through(block: &StructuredStatement) -> bool {
        let StructuredStatement::Block { statements, .. } = block else {
            return true;
        };
        match statements.last() {
            None => true,
            Some(StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. },
                        ..
                    },
                ..
            }) => false,
            Some(
                StructuredStatement::Break { .. }
                | StructuredStatement::Continue { .. }
                | StructuredStatement::Goto { .. },
            ) => false,
            Some(_) => true,
        }
    }
}

/// 条件全由常量构成时的真值；有任何一处不是常量就是 None（短路掉的那一侧不必是常量——它根本不会求值）。
pub fn evaluate(condition: &SemanticExpression) -> Option<bool> {
    match &condition.kind {
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
            evaluate(operand).map(|inner| !inner)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "&&" => match evaluate(left) {
            Some(false) => Some(false),
            Some(true) => evaluate(right),
            None => None,
        },
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "||" => match evaluate(left) {
            Some(true) => Some(true),
            Some(false) => evaluate(right),
            None => None,
        },
        // UnityEngine.Object 的 == / != 是调用（比的是原生对象是否还活着），LLVM 折不掉：
        // 路径上已知为 null 的局部代进来之后才看得出恒真。两个 null 总相等。
        SemanticExpressionKind::Call {
            method: Some(method),
            arguments,
            ..
        } if matches!(method.name.as_ref(), "op_Equality" | "op_Inequality")
            && method.declaring_type.namespace.as_ref() == "UnityEngine"
            && method.declaring_type.name.as_ref() == "Object"
            && arguments.len() == 2
            && is_null(&arguments[0])
            && is_null(&arguments[1]) =>
        {
            Some(method.name.as_ref() == "op_Equality")
        }
        // System.Type 的 == / != 是静态运算符调用：两个闭合类型字面量在编译期恒定。
        SemanticExpressionKind::Call {
            method: Some(method),
            arguments,
            ..
        } if matches!(method.name.as_ref(), "op_Equality" | "op_Inequality")
            && method.declaring_type.namespace.as_ref() == "System"
            && method.declaring_type.name.as_ref() == "Type"
            && arguments.len() == 2 =>
        {
            try_typeof_equality(
                &arguments[0],
                &arguments[1],
                method.name.as_ref() == "op_Equality",
            )
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=") => {
            if matches!(operator.as_ref(), "==" | "!=")
                && let Some(same_type) = try_typeof_equality(left, right, operator.as_ref() == "==")
            {
                return Some(same_type);
            }
            let left_value = value(left)?;
            let right_value = value(right)?;
            Some(match operator.as_ref() {
                "==" => left_value == right_value,
                "!=" => left_value != right_value,
                "<" => left_value < right_value,
                "<=" => left_value <= right_value,
                ">" => left_value > right_value,
                _ => left_value >= right_value,
            })
        }
        _ => value(condition).map(|value| value != 0),
    }
}

fn is_null(value: &SemanticExpression) -> bool {
    matches!(
        &value.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || SemanticConstants::try_int64(value) == Some(0)
}

/// 两个闭合 `typeof(T)` / `metadata.type:T` 常量之间的 `==` / `!=`：
/// 不含未实例化泛型形参（`T`、`!0`、`!!0`、`__Il2CppFullySharedGenericType`）时结果在编译期恒定。
fn try_typeof_equality(
    left_expr: &SemanticExpression,
    right_expr: &SemanticExpression,
    is_equality: bool,
) -> Option<bool> {
    let left = closed_type_literal(&Arc::new(left_expr.clone()))?;
    let right = closed_type_literal(&Arc::new(right_expr.clone()))?;
    let equal = left == right;
    Some(if is_equality { equal } else { !equal })
}

fn closed_type_literal(expression: &Arc<SemanticExpression>) -> Option<String> {
    let mut current = expression.clone();
    for _ in 0..6 {
        match &current.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "cast" => {
                current = operand.clone();
                continue;
            }
            SemanticExpressionKind::Call {
                method: Some(method),
                arguments,
                ..
            } if method.name.as_ref() == "GetTypeFromHandle"
                && method.declaring_type.namespace.as_ref() == "System"
                && method.declaring_type.name.as_ref() == "Type"
                && arguments.len() == 1 =>
            {
                current = Arc::new(arguments[0].clone());
                continue;
            }
            _ => break,
        }
    }

    let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind else {
        return None;
    };
    let raw: &str = if let Some(suffix) = name.strip_prefix("typeof:") {
        suffix
    } else if let Some(suffix) = name.strip_prefix("metadata.type:") {
        suffix
    } else {
        return None;
    };

    if raw.trim().is_empty() || raw.contains("__Il2CppFullySharedGeneric") || raw.contains('!') {
        return None;
    }

    // 裸类型形参通常无命名空间/程序集前缀（如 `:T` 或 `::T`），保守只认带程序集与类型全名的闭合类型。
    let colon = raw.find(':')?;
    if colon == 0 || colon + 1 >= raw.len() {
        return None;
    }
    let full_name = &raw[colon + 1..];
    if !full_name.contains('.') || full_name.contains('<') {
        return None;
    }
    Some(full_name.to_string())
}

/// 常量（或常量上的位宽转换）的值；要落在它的位宽的非负半区，两种符号读法才一致。
fn value(expression: &SemanticExpression) -> Option<i64> {
    match &expression.kind {
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(flag),
            ..
        } => Some(if *flag { 1 } else { 0 }),
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        } => Some(0),
        SemanticExpressionKind::Constant { value: raw, .. }
            if !matches!(raw, ConstValue::Str(_)) =>
        {
            let bits = SemanticConstants::try_int64(expression)?;
            if fits_non_negative(bits, &expression.ty) {
                Some(bits)
            } else {
                None
            }
        }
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
            let inner = value(operand)?;
            if fits_non_negative(inner, &expression.ty) {
                Some(inner)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn fits_non_negative(value: i64, ty: &TypeConstraint) -> bool {
    match ty {
        TypeConstraint::Integer { width, .. } if *width <= 1 => value == 0 || value == 1,
        TypeConstraint::Integer { width, .. } if *width < 64 => {
            value >= 0 && (*width < 2 || value < (1i64 << (width - 1)))
        }
        TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. } => value >= 0,
        // 引用 / 值类型上的常量只有 0（null / default）有意义。
        TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. } => value == 0,
        _ => false,
    }
}

fn is_local_or_value_parameter(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { .. } => true,
        SemanticExpressionKind::Parameter { index, .. } => *index >= 0,
        _ => false,
    }
}

fn has_label(statement: Option<&StructuredStatement>) -> bool {
    match statement {
        None => false,
        Some(statement) => has_label_in(statement),
    }
}

fn has_label_in(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Label { .. } => true,
        StructuredStatement::Block { statements, .. } => statements.iter().any(has_label_in),
        StructuredStatement::If {
            then, otherwise, ..
        } => has_label_in(then) || has_label(otherwise.as_deref()),
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => has_label_in(body),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| match item {
                StructuredStatement::SwitchCase { body, .. } => has_label_in(body),
                other => has_label_in(other),
            }) || has_label_in(default)
        }
        StructuredStatement::Try { body, handler, .. } => {
            has_label_in(body) || has_label_in(handler)
        }
        _ => false,
    }
}

/// C# `StructuredConstantConditionPass : IStructuredResugaringPass`。
pub struct StructuredConstantConditionPass;

impl Default for StructuredConstantConditionPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredConstantConditionPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredConstantConditionPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let _ = context;
        let tracking = !has_label(Some(&body));
        let captured: HashSet<i32> = if tracking {
            let mut captured = HashSet::new();
            for node in StructuredExpressionWalk::all(&body) {
                if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
                    for sub in CoreWalk::all(Some(&node)) {
                        if let SemanticExpressionKind::Local { id, .. } = &sub.kind {
                            captured.insert(*id);
                        }
                    }
                }
            }
            captured
        } else {
            HashSet::new()
        };
        Box::new(Rewriter { tracking, captured }.block(&body, Vec::new()))
    }
}
