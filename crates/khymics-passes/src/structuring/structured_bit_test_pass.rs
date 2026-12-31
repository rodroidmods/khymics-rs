//! Port of `Khymics.Decompiler/Structuring/StructuredBitTestPass.cs` (532 lines):
//! LLVM（SimplifyCFG、switch 降层）把几个等值比较并成一次位测试：先判范围，再查掩码。`(uint)x > 58 || (1L << x & M) == 0`、
//! `if ((uint)x > 12) return true; return (M >> x & 1) != 0;`、InstCombine 再并一步的 `((M >> x) | (x > 9 ? 1 : 0)) & 1`。
//! 掩码上的位就是 x 的取值，按 x 写回等值比较（连续三个以上写成区间）；x 是 `y - K` 的单写局部时写 y 的值（`c == '"'`、`light != Light.Rear`）。
//! 只有范围检查能证明 x 落在掩码宽度以内才动：同一个式子里的，或者先于这里的提前退出 / 外层条件。范围已知时掩码取反更短就写取反那边。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap as CoreExprMap,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::expression_inlining_pass::ExpressionInliningPass;
use super::flow_equivalence::StructuralEquality;
use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_componentwise_vector_pass::{Census, StructuredComponentwiseVectorPass};
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_unused_assign_pass::StructuredUnusedAssignPass;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredBitTestPass : IStructuredResugaringPass`。
pub struct StructuredBitTestPass;

impl Default for StructuredBitTestPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredBitTestPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredBitTestPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if !StructuredExpressionWalk::all(&body)
            .iter()
            .any(|node| Self::is_shift(node))
        {
            return body;
        }
        let written_parameters = if StructuredExpressionWalk::all(&body)
            .iter()
            .any(|node| matches!(node.kind, SemanticExpressionKind::Parameter { .. }))
        {
            Self::written_parameters(&body)
        } else {
            HashSet::new()
        };
        let walker = Walker::new(
            StructuredComponentwiseVectorPass::count(&body),
            written_parameters,
            Self::is_boolean(&context.semantic.return_type),
        );
        let rewritten = walker.block(&body, &Facts::empty());
        if !walker.changed.get() {
            return body;
        }
        // x 的读少了：`x = c - K` 没人读了就删，只剩范围检查一处读就代进去（交给后面的区间测试写回）。
        ExpressionInliningPass::new().rewrite(
            StructuredUnusedAssignPass::new().rewrite(Box::new(rewritten), context),
            context,
        )
    }
}

fn boolean_type(evidence: &khymics_core::evidence::EvidenceSet) -> TypeConstraint {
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
    evidence: khymics_core::evidence::EvidenceSet,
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
    value: i64,
    ty: TypeConstraint,
    evidence: &khymics_core::evidence::EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Constant {
            value: ConstValue::I64(value),
            written_to_register: false,
        },
        ty,
        evidence.clone(),
    ))
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

fn make_block(
    items: Vec<StructuredStatement>,
    evidence: khymics_core::evidence::EvidenceSet,
) -> StructuredStatement {
    StructuredStatement::Block {
        statements: Arc::from(items),
        evidence,
    }
}

impl StructuredBitTestPass {
    fn is_shift(node: &SemanticExpression) -> bool {
        (matches!(&node.kind, SemanticExpressionKind::Binary { operator, left, .. }
            if operator.as_ref() == "<<" && SemanticConstants::try_int64(left) == Some(1)))
            || matches!(&node.kind, SemanticExpressionKind::Binary { operator, left, .. }
                if matches!(operator.as_ref(), ">>u" | ">>") && matches!(left.kind, SemanticExpressionKind::Constant { .. }))
    }

    fn is_boolean(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Boolean")
    }

    fn written_parameters(body: &StructuredStatement) -> HashSet<i32> {
        let mut written: HashSet<i32> = HashSet::new();
        Self::visit_written(body, &mut written);
        written
    }

    fn visit_written(statement: &StructuredStatement, written: &mut HashSet<i32>) {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => {
                if let SemanticStatementKind::Assign { target, .. } = &semantic.kind
                    && let SemanticExpressionKind::Parameter { index, .. } = &target.kind
                {
                    written.insert(*index);
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    Self::visit_written(item, written);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::visit_written(then, written);
                if let Some(otherwise) = otherwise {
                    Self::visit_written(otherwise, written);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => {
                Self::visit_written(body, written);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        Self::visit_written(body, written);
                    }
                }
                Self::visit_written(default, written);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::visit_written(body, written);
                Self::visit_written(handler, written);
            }
            _ => {}
        }
    }
}

/// <summary>已知的上界：单写局部的 id → 它（按无符号）不超过多少。</summary>
#[derive(Clone)]
struct Facts {
    bounds: std::collections::HashMap<i32, u64>,
}

impl Facts {
    fn empty() -> Self {
        Self {
            bounds: std::collections::HashMap::new(),
        }
    }

    fn with(&self, local: i32, bound: u64) -> Self {
        match self.bounds.get(&local) {
            Some(known) if *known <= bound => self.clone(),
            _ => {
                let mut bounds = self.bounds.clone();
                bounds.insert(local, bound);
                Self { bounds }
            }
        }
    }
}

#[derive(Clone)]
struct BitTest {
    value: Arc<SemanticExpression>,
    mask: u64,
    member: bool,
    width: i32,
    bare: bool,
    above: Option<u64>,
}

/// C# `Walker`（private sealed class，构造参数 census/writtenParameters/returnsBoolean）。
struct Walker {
    census: Census,
    written_parameters: HashSet<i32>,
    returns_boolean: bool,
    changed: Cell<bool>,
}

impl Walker {
    fn new(census: Census, written_parameters: HashSet<i32>, returns_boolean: bool) -> Self {
        Self {
            census,
            written_parameters,
            returns_boolean,
            changed: Cell::new(false),
        }
    }

    fn block(&self, block: &StructuredStatement, facts: &Facts) -> StructuredStatement {
        let mut facts = facts.clone();
        let items = block_items(block);
        let output: Vec<StructuredStatement> = items
            .iter()
            .map(|item| self.statement(item, &mut facts))
            .collect();
        make_block(output, block.evidence().clone())
    }

    fn statement(&self, statement: &StructuredStatement, facts: &mut Facts) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => {
                if self.returns_boolean
                    && let SemanticStatementKind::Return {
                        value: Some(returned),
                    } = &semantic.kind
                    && let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &returned.kind
                    && name.as_ref() == "abi.return_cast"
                    && arguments.len() == 1
                    && Self::test(&Arc::new(arguments[0].clone())).is_some()
                    && let Some(test) = Self::lowered(self, &Arc::new(arguments[0].clone()), facts)
                {
                    self.changed.set(true);
                    let mut updated = semantic.clone();
                    if let SemanticStatementKind::Return { value: slot, .. } = &mut updated.kind {
                        *slot = Some(test);
                    }
                    return StructuredStatement::Semantic {
                        statement: updated,
                        evidence: evidence.clone(),
                    };
                }
                let known = facts.clone();
                StructuredStatement::Semantic {
                    statement: CoreExprMap::map_statement(semantic, &|node: Arc<
                        SemanticExpression,
                    >| {
                        self.node(&node, &known)
                    }),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Block { .. } => self.block(statement, facts),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let new_condition = self.condition(condition, facts);
                let new_then = self.block(then, &Self::assume(self, condition, true, facts));
                let new_else = otherwise
                    .as_ref()
                    .map(|other| self.block(other, &Self::assume(self, condition, false, facts)));
                if Self::exits_block(then)
                    && new_else
                        .as_ref()
                        .is_none_or(|other| !Self::exits_block(other))
                {
                    *facts = Self::assume(self, condition, false, facts);
                } else if let Some(other) = &new_else
                    && Self::exits_block(other)
                    && !Self::exits_block(then)
                {
                    *facts = Self::assume(self, condition, true, facts);
                }
                StructuredStatement::If {
                    condition: new_condition,
                    then: Box::new(new_then),
                    otherwise: new_else.map(Box::new),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: self.condition(condition, facts),
                body: Box::new(self.block(body, &Self::assume(self, condition, true, facts))),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body, facts)),
                condition: self.condition(condition, facts),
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
                initializer: initializer.clone(),
                extra_initializers: extra_initializers.clone(),
                condition: self.condition(condition, facts),
                iterator: iterator.clone(),
                extra_iterators: extra_iterators.clone(),
                body: Box::new(self.block(body, &Self::assume(self, condition, true, facts))),
                evidence: evidence.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(self.block(body, facts)),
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
                body: Box::new(self.block(body, facts)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let known = facts.clone();
                StructuredStatement::Switch {
                    selector: selector.clone(),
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
                                    body: Box::new(self.block(body, &known)),
                                    evidence: case_evidence.clone(),
                                    includes_default: *includes_default,
                                },
                                other => other.clone(),
                            })
                            .collect::<Vec<_>>(),
                    ),
                    default: Box::new(self.block(default, &known)),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Label { .. } => {
                *facts = Facts::empty();
                statement.clone()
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
            } => StructuredStatement::Try {
                body: Box::new(self.block(body, facts)),
                handler: Box::new(self.block(handler, &Facts::empty())),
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
                            .map(|clause: &CatchClause| CatchClause {
                                body: Box::new(self.block(&clause.body, &Facts::empty())),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(self.block(fin, &Facts::empty()))),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }

    fn condition(
        &self,
        condition: &Arc<SemanticExpression>,
        facts: &Facts,
    ) -> Arc<SemanticExpression> {
        // 条件里裸的 `(M >> x) & 1` 就是真假。
        if Self::test(condition).is_some()
            && let Some(test) = Self::lowered(self, condition, facts)
        {
            return self.done(test);
        }
        CoreExprMap::map(condition.clone(), &|node: Arc<SemanticExpression>| {
            self.node(&node, facts)
        })
    }

    fn done(&self, result: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        self.changed.set(true);
        result
    }

    fn node(&self, node: &Arc<SemanticExpression>, facts: &Facts) -> Arc<SemanticExpression> {
        match &node.kind {
            // `(uint)x > N || 不在掩码里`：超范围也不在掩码里，范围检查是多余的。
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" => {
                if let Some((above, limit)) = Self::bound(left, false)
                    && let Some(test_hit) = Self::test(right)
                    && !test_hit.member
                    && StructuralEquality::equal_expression(&above, &test_hit.value)
                    && let Some(outside) = self.chain(&test_hit, limit, node, false)
                {
                    return self.done(outside);
                }
                match Self::lowered(self, right, &Self::assume(self, left, false, facts)) {
                    Some(lowered) => {
                        let lowered = self.done(lowered);
                        let mut rebuilt = (**node).clone();
                        if let SemanticExpressionKind::Binary { right: r, .. } = &mut rebuilt.kind {
                            *r = lowered;
                        }
                        Arc::new(rebuilt)
                    }
                    None => node.clone(),
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" => {
                if let Some((within, limit2)) = Self::bound(left, true)
                    && let Some(test2) = Self::test(right)
                    && test2.member
                    && StructuralEquality::equal_expression(&within, &test2.value)
                    && let Some(inside) = self.chain(&test2, limit2, node, false)
                {
                    return self.done(inside);
                }
                match Self::lowered(self, right, &Self::assume(self, left, true, facts)) {
                    Some(lowered) => {
                        let lowered = self.done(lowered);
                        let mut rebuilt = (**node).clone();
                        if let SemanticExpressionKind::Binary { right: r, .. } = &mut rebuilt.kind {
                            *r = lowered;
                        }
                        Arc::new(rebuilt)
                    }
                    None => node.clone(),
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                let (condition, yes, no) = (
                    arguments[0].clone(),
                    arguments[1].clone(),
                    arguments[2].clone(),
                );
                let when_yes = Self::lowered(
                    self,
                    &Arc::new(yes.clone()),
                    &Self::assume(self, &Arc::new(condition.clone()), true, facts),
                );
                let when_no = Self::lowered(
                    self,
                    &Arc::new(no.clone()),
                    &Self::assume(self, &Arc::new(condition.clone()), false, facts),
                );
                if when_yes.is_none() && when_no.is_none() {
                    return node.clone();
                }
                let mut rebuilt = (**node).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = Arc::from(vec![
                        condition.clone(),
                        when_yes.map(|value| (*value).clone()).unwrap_or(yes),
                        when_no.map(|value| (*value).clone()).unwrap_or(no),
                    ]);
                }
                self.done(Arc::new(rebuilt))
            }
            _ => {
                if let Some(hit) = Self::test(node)
                    && !hit.bare
                    && let Some(direct) = Self::lowered(self, node, facts)
                {
                    self.done(direct)
                } else {
                    node.clone()
                }
            }
        }
    }

    /// <summary>位测试在已知范围下写成等值比较；不是位测试、范围不够为 null。</summary>
    fn lowered(
        &self,
        node: &Arc<SemanticExpression>,
        facts: &Facts,
    ) -> Option<Arc<SemanticExpression>> {
        let test = Self::test(node)?;
        if let Some(above) = test.above {
            // ((M >> x) | ((uint)x > N)) & 1：范围内查掩码，超出范围按无符号比较（负数同样超出范围！）。
            let unsigned_op = match &test.value.ty {
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                } => ">",
                TypeConstraint::Integer {
                    is_character: true, ..
                } => ">",
                _ => ">u",
            };
            let mut inner_test = test.clone();
            inner_test.above = None;
            let member = self.chain(&inner_test, above, node, false)?;
            return Some(binary_expr(
                "||",
                Self::compare(unsigned_op, test.value.clone(), above, node),
                member,
                boolean_type(&node.evidence),
                node.evidence.clone(),
            ));
        }
        if let Some(local) = local_id(&test.value)
            && self.census.writes.get(&local).copied().unwrap_or(0) == 1
            && let Some(bound) = facts.bounds.get(&local).copied()
        {
            return self.chain(&test, bound, node, true);
        }
        None
    }

    fn compare(
        test: &str,
        value: Arc<SemanticExpression>,
        constant: u64,
        at: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        // C# `unchecked((long)constant)`：按补码落为 i64。
        binary_expr(
            test,
            value.clone(),
            constant_expr(constant as i64, value.ty.clone(), &at.evidence),
            boolean_type(&at.evidence),
            at.evidence.clone(),
        )
    }

    /// <summary>按 x 的取值写：取值落在 [0, bound] 内的那些位；<paramref name="restricted"/>（范围已知）时掩码取反更短就写取反那边。</summary>
    fn chain(
        &self,
        test: &BitTest,
        bound: u64,
        at: &Arc<SemanticExpression>,
        restricted: bool,
    ) -> Option<Arc<SemanticExpression>> {
        if bound >= test.width as u64 {
            return None;
        }
        let domain = if bound == 63 {
            u64::MAX
        } else {
            (1u64 << ((bound as i32) + 1)) - 1
        };
        let mut bits = test.mask & domain;
        let complement = !test.mask & domain;
        if bits == 0 || complement == 0 {
            return None;
        }
        let (value, offset) = self.based(&test.value);
        let mut member = test.member;
        if restricted && Self::terms(complement) < Self::terms(bits) {
            bits = complement;
            member = !member;
        }
        let mut chain: Option<Arc<SemanticExpression>> = None;
        for (first, last) in Self::runs(bits) {
            let lo = first.checked_add(offset)?;
            let hi = last.checked_add(offset)?;
            if matches!(
                value.ty,
                TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    ..
                }
            ) && (lo < i32::MIN as i64 || hi > i32::MAX as i64)
            {
                return None;
            }
            let mut term = Self::term(&value, lo, hi, member, at);
            if last - first == 1 {
                chain = Some(Self::join(
                    chain,
                    Self::term(&value, lo, lo, member, at),
                    member,
                    at,
                ));
                term = Self::term(&value, hi, hi, member, at);
            }
            chain = Some(Self::join(chain, term, member, at));
        }
        chain
    }

    fn join(
        chain: Option<Arc<SemanticExpression>>,
        term: Arc<SemanticExpression>,
        member: bool,
        at: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        match chain {
            None => term,
            Some(chain) => binary_expr(
                if member { "||" } else { "&&" },
                chain,
                term,
                boolean_type(&at.evidence),
                at.evidence.clone(),
            ),
        }
    }

    fn term(
        value: &Arc<SemanticExpression>,
        first: i64,
        last: i64,
        member: bool,
        at: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        fn test_expr(
            test: &str,
            value: &Arc<SemanticExpression>,
            constant: i64,
            at: &SemanticExpression,
        ) -> Arc<SemanticExpression> {
            binary_expr(
                test,
                value.clone(),
                constant_expr(constant, value.ty.clone(), &at.evidence),
                boolean_type(&at.evidence),
                at.evidence.clone(),
            )
        }
        if first == last {
            test_expr(if member { "==" } else { "!=" }, value, first, at)
        } else {
            binary_expr(
                if member { "&&" } else { "||" },
                test_expr(if member { ">=" } else { "<" }, value, first, at),
                test_expr(if member { "<=" } else { ">" }, value, last, at),
                boolean_type(&at.evidence),
                at.evidence.clone(),
            )
        }
    }

    /// <summary>连续的位：一段算一项（两个连续的值写两项，三个以上写区间），只用来比两边谁短。</summary>
    fn terms(bits: u64) -> i64 {
        Self::runs(bits)
            .iter()
            .map(|(first, last)| if last - first == 1 { 2 } else { 1 })
            .sum()
    }

    fn runs(mut bits: u64) -> Vec<(i64, i64)> {
        let mut output = Vec::new();
        while bits != 0 {
            let first = bits.trailing_zeros() as i64;
            let length = (!(bits >> (first as u32))).trailing_zeros() as i64;
            output.push((first, first + length - 1));
            bits = if length + first >= 64 {
                0
            } else {
                bits & !(((1u64 << (length as u32)) - 1) << (first as u32))
            };
        }
        output
    }

    /// <summary>x 是 <c>y - K</c> 的单写局部、y 读几遍都一样：比较 y（取值加回 K）。</summary>
    fn based(&self, x: &Arc<SemanticExpression>) -> (Arc<SemanticExpression>, i64) {
        if let Some(id) = local_id(x)
            && self.census.writes.get(&id).copied().unwrap_or(0) == 1
            && let Some(defined) = self.census.values.get(&id)
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &defined.kind
            && matches!(operator.as_ref(), "-" | "+")
            && let Some(mut amount) = SemanticConstants::try_int64(right)
        {
            let root = Self::unconverted(left);
            if self.is_stable(&root) {
                // w 寄存器上的加减按 32 位回绕：`mov w9, #-0xfe81; add w10, w8, w9`，常数读出来是 0xFFFF017F，当 64 位加回去就成了 `letter != -4294902143L`（恒真）。
                let narrow = matches!(defined.ty, TypeConstraint::Integer { width, .. } if width <= 32)
                    || matches!(root.ty, TypeConstraint::Integer { width, .. } if width <= 32)
                    || matches!(defined.ty, TypeConstraint::Enum { .. });
                if (amount < i32::MIN as i64 || amount > i32::MAX as i64) && narrow {
                    amount = amount as i32 as i64;
                }
                let offset = if operator.as_ref() == "-" {
                    amount
                } else {
                    -amount
                };
                return (root, offset);
            }
        }
        (x.clone(), 0)
    }

    fn is_stable(&self, expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                self.census.writes.get(id).copied().unwrap_or(0) <= 1
            }
            SemanticExpressionKind::Parameter { index, .. } => {
                !self.written_parameters.contains(index)
            }
            _ => false,
        }
    }

    fn assume(&self, condition: &Arc<SemanticExpression>, outcome: bool, facts: &Facts) -> Facts {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                return self.assume(operand, !outcome, facts);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" && outcome => {
                let inner = self.assume(left, true, facts);
                return self.assume(right, true, &inner);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" && !outcome => {
                let inner = self.assume(left, false, facts);
                return self.assume(right, false, &inner);
            }
            _ => {}
        }
        if let Some((value, bound)) = Self::bound(condition, outcome)
            && let Some(local) = local_id(&value)
            && self.census.writes.get(&local).copied().unwrap_or(0) == 1
        {
            return facts.with(local, bound);
        }
        facts.clone()
    }

    /// <summary>这个无符号比较得 <paramref name="whenTrue"/> 时 x 的上界。有符号的比较不算（负数按位测试会绕回去）。</summary>
    fn bound(
        condition: &Arc<SemanticExpression>,
        when_true: bool,
    ) -> Option<(Arc<SemanticExpression>, u64)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(
            operator.as_ref(),
            "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
        ) {
            return None;
        }
        let signed = SemanticConstants::try_int64(right)?;
        if !Self::is_unsigned_compare(operator, left, right) {
            return None;
        }
        let constant = match &right.ty {
            TypeConstraint::Integer { width: 32, .. } => (signed as u32) as u64,
            _ => signed as u64,
        };
        let first_is_less = operator.as_ref().starts_with('<');
        let has_equal = operator.contains('=');
        let bound = match (first_is_less, has_equal) {
            (true, false) => (when_true && constant > 0).then(|| constant - 1),
            (true, true) => when_true.then_some(constant),
            (false, false) => (!when_true).then_some(constant),
            (false, true) => (!when_true && constant > 0).then(|| constant - 1),
        }?;
        Some((Self::unconverted(left), bound))
    }

    fn is_unsigned_compare(
        operator: &str,
        left: &SemanticExpression,
        right: &SemanticExpression,
    ) -> bool {
        operator.ends_with('u')
            || matches!(
                left.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            )
            || matches!(
                left.ty,
                TypeConstraint::Integer {
                    is_character: true,
                    ..
                }
            )
            || (matches!(
                right.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            ) && !matches!(
                left.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Signed,
                    ..
                }
            ))
    }

    /// <summary>认位测试的几种写法。Bare：没有比较的 <c>(M &gt;&gt; x) &amp; 1</c>，要在真假位置上才算。</summary>
    fn test(node: &SemanticExpression) -> Option<BitTest> {
        match &node.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Self::test(operand).map(|mut negated| {
                    negated.member = !negated.member;
                    negated.bare = false;
                    negated
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "!=")
                && SemanticConstants::try_int64(right) == Some(0) =>
            {
                Self::masked(left).map(|mut masked| {
                    masked.member = operator.as_ref() == "!=";
                    masked.bare = false;
                    masked
                })
            }
            _ => Self::masked(&Arc::new(node.clone())),
        }
    }

    /// <summary><c>1L &lt;&lt; x &amp; M</c> 或 <c>(M &gt;&gt; x) &amp; 1</c>（中间可以有整数转换）。</summary>
    fn masked(node: &Arc<SemanticExpression>) -> Option<BitTest> {
        let unconverted = Self::unconverted(node);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &unconverted.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        let (left, right) = (left.clone(), right.clone());
        if let Some(right_constant) = SemanticConstants::try_int64(&right) {
            return Self::pair(&left, right_constant);
        }
        SemanticConstants::try_int64(&left)
            .and_then(|left_constant| Self::pair(&right, left_constant))
    }

    fn pair(shifted: &Arc<SemanticExpression>, constant: i64) -> Option<BitTest> {
        let current = Self::unconverted(shifted);
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<"
                && SemanticConstants::try_int64(left) == Some(1)
                && Self::is_subject(right) =>
            {
                Some(BitTest {
                    value: Self::unconverted(right),
                    mask: constant as u64,
                    member: true,
                    width: Self::width_of(&current, constant),
                    bare: false,
                    above: None,
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), ">>u" | ">>")
                && constant == 1
                && SemanticConstants::try_int64(left).is_some()
                && Self::is_subject(right) =>
            {
                let bits = SemanticConstants::try_int64(left).unwrap();
                let width = Self::width_of(&current, bits);
                Some(BitTest {
                    value: Self::unconverted(right),
                    mask: Self::mask_bits(operator, bits, width),
                    member: true,
                    width,
                    bare: true,
                    above: None,
                })
            }
            // InstCombine 把范围检查并进来：((M >> x) | (x > N ? 1 : 0)) & 1。
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "|" && constant == 1 => {
                Self::merged(left, right).or_else(|| Self::merged(right, left))
            }
            _ => None,
        }
    }

    fn merged(
        shifted: &Arc<SemanticExpression>,
        range: &Arc<SemanticExpression>,
    ) -> Option<BitTest> {
        let current = Self::unconverted(shifted);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), ">>u" | ">>") {
            return None;
        }
        let bits = SemanticConstants::try_int64(left)?;
        if !Self::is_subject(right) {
            return None;
        }
        let (value, bound) = Self::bound(&Self::unconverted(range), false)?;
        if !StructuralEquality::equal_expression(&value, &Self::unconverted(right)) {
            return None;
        }
        let width = Self::width_of(&current, bits);
        Some(BitTest {
            value,
            mask: Self::mask_bits(operator, bits, width),
            member: true,
            width,
            bare: true,
            above: Some(bound),
        })
    }

    fn mask_bits(operator: &str, bits: i64, width: i32) -> u64 {
        if width == 32 && operator == ">>u" {
            (bits as u32) as u64
        } else {
            bits as u64
        }
    }

    fn width_of(shift: &SemanticExpression, constant: i64) -> i32 {
        if matches!(shift.ty, TypeConstraint::Integer { width: 64, .. })
            || constant > u32::MAX as i64
            || constant < i32::MIN as i64
        {
            64
        } else {
            32
        }
    }

    /// <summary>x 能读第二遍：局部、形参，或它们的整数转换。</summary>
    fn is_subject(amount: &Arc<SemanticExpression>) -> bool {
        matches!(
            Self::unconverted(amount).kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        )
    }

    fn unconverted(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if !matches!(
                operator.as_ref(),
                "cast"
                    | "truncate"
                    | "int_convert"
                    | "uint_convert"
                    | "sign_extend"
                    | "zero_extend"
            ) {
                break;
            }
            current = operand.clone();
        }
        current
    }

    fn exits_block(block: &StructuredStatement) -> bool {
        let items = block_items(block);
        match items.last() {
            Some(StructuredStatement::Break { .. })
            | Some(StructuredStatement::Continue { .. })
            | Some(StructuredStatement::Goto { .. }) => true,
            Some(StructuredStatement::Semantic { statement, .. }) => matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            _ => false,
        }
    }
}
