//! Port of `Khymics.Decompiler/Structuring/StructuredEnumLocalTypingPass.cs`
//! (379 lines): 值是枚举、局部却按寄存器定成整数的写回枚举。
//!
//! 整数局部每次出现都在下面这些位置上、流进的枚举位置都是同一个枚举 E（有 metadata
//! 枚举表时以它为准）时定成 E：
//! - 定义（整颗赋值的目标）：值是整数常数、布尔值、零值 / 占位、本身就是 E 的值、
//!   同组的另一个局部；
//! - 流进 E 的位置：E 返回（含 `abi.return_cast`）、E 类型目标的整颗赋值、E 形参、
//!   到 E 的转换；
//! - 与整数常数的 `==` / `!=`（常数一并定成 E）；整颗赋给同组的另一个局部。
//!
//! 别的出现（运算、下标、整数形参、switch、lambda 里……）都不认。最大不动点：先全收，
//! 不满足的逐组剔除；互相赋值的局部一组定，一组里流进的枚举必须只有一个且至少有一处。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticLocalRenumbering, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{
    IEnumMemberNamer, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredEnumLocalTypingPass : IStructuredResugaringPass`。
pub struct StructuredEnumLocalTypingPass;

impl Default for StructuredEnumLocalTypingPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredEnumLocalTypingPass {
    pub fn new() -> Self {
        Self
    }

    /// 枚举类型：`Enum` 约束（有枚举表时须经它确认，约束上的标记错过：Nullable`1）
    /// 或枚举表认得的值类型。
    fn enum_of(
        ty: Option<&TypeConstraint>,
        enums: Option<&dyn IEnumMemberNamer>,
    ) -> Option<TypeConstraint> {
        match ty {
            Some(enum_ty @ TypeConstraint::Enum { ty: key, .. })
                if enums.is_none_or(|enums| enums.is_enum(key)) =>
            {
                Some(enum_ty.clone())
            }
            Some(TypeConstraint::ManagedValue { ty: key, evidence })
                if enums.is_some_and(|enums| enums.is_enum(key)) =>
            {
                Some(TypeConstraint::Enum {
                    ty: key.clone(),
                    underlying: Box::new(TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    }),
                    evidence: evidence.clone(),
                })
            }
            _ => None,
        }
    }

    fn apply(
        body: &StructuredStatement,
        typed: &HashMap<i32, TypeConstraint>,
    ) -> StructuredStatement {
        StructuredExpressionMap::map_block(
            body,
            &|expression: Arc<SemanticExpression>| {
                match &expression.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        if let Some(ty) = typed.get(id) {
                            let mut rewritten = (*expression).clone();
                            rewritten.ty = ty.clone();
                            return Arc::new(rewritten);
                        }
                        expression
                    }
                    SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } if matches!(operator.as_ref(), "==" | "!=") => {
                        // Left: Local(Enum) typed, Right: Constant —— 常数一并定成 E。
                        if let SemanticExpressionKind::Local { id, .. } = &left.kind
                            && typed.contains_key(id)
                            && let TypeConstraint::Enum { .. } = &left.ty
                            && matches!(right.kind, SemanticExpressionKind::Constant { .. })
                        {
                            let enum_ty = left.ty.clone();
                            let mut rewritten = (*expression).clone();
                            if let SemanticExpressionKind::Binary {
                                right: rewritten_right,
                                ..
                            } = &mut rewritten.kind
                            {
                                let mut constant = (**rewritten_right).clone();
                                constant.ty = enum_ty;
                                *rewritten_right = Arc::new(constant);
                            }
                            return Arc::new(rewritten);
                        }
                        if let SemanticExpressionKind::Local { id, .. } = &right.kind
                            && typed.contains_key(id)
                            && let TypeConstraint::Enum { .. } = &right.ty
                            && matches!(left.kind, SemanticExpressionKind::Constant { .. })
                        {
                            let enum_ty = right.ty.clone();
                            let mut rewritten = (*expression).clone();
                            if let SemanticExpressionKind::Binary {
                                left: rewritten_left,
                                ..
                            } = &mut rewritten.kind
                            {
                                let mut constant = (**rewritten_left).clone();
                                constant.ty = enum_ty;
                                *rewritten_left = Arc::new(constant);
                            }
                            return Arc::new(rewritten);
                        }
                        expression
                    }
                    _ => expression,
                }
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        )
    }
}

impl IStructuredResugaringPass for StructuredEnumLocalTypingPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let enums = context.enums.as_deref();
        let returned =
            StructuredEnumLocalTypingPass::enum_of(Some(&context.semantic.return_type), enums);
        let counts = StructuredExpressionWalk::count_locals(&body);
        // 按 id 分组：组内每次出现都须是宽度 > 1 的非 char 整数、且 id 在本段内。
        let mut groups: HashMap<i32, Vec<TypeConstraint>> = HashMap::new();
        for node in StructuredExpressionWalk::all(&body) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                groups.entry(*id).or_default().push(node.ty.clone());
            }
        }
        let mut candidates: HashSet<i32> = groups
            .into_iter()
            .filter(|(key, types)| {
                *key < SemanticLocalRenumbering::NESTED_BASE
                    && types.iter().all(|ty| {
                        matches!(ty, TypeConstraint::Integer { width, is_character: false, .. } if *width > 1)
                    })
            })
            .map(|(key, _)| key)
            .collect();
        let mut typed: HashMap<i32, TypeConstraint> = HashMap::new();
        while !candidates.is_empty() {
            let mut checker = Checker {
                candidates: candidates.clone(),
                returned: returned.clone(),
                enums,
                links: HashMap::new(),
                accounted: HashMap::new(),
                sinks: HashMap::new(),
                defined: HashSet::new(),
                rejected: HashSet::new(),
            };
            checker.block(&body);
            typed = HashMap::new();
            let mut rejected: HashSet<i32> = HashSet::new();
            for group in checker.groups() {
                let sinks: Vec<TypeConstraint> = group
                    .iter()
                    .flat_map(|id| {
                        checker
                            .sinks
                            .get(id)
                            .cloned()
                            .unwrap_or_default()
                            .into_iter()
                    })
                    .collect();
                let distinct_not_one =
                    sinks.is_empty() || sinks.iter().any(|sink| sink != &sinks[0]);
                if distinct_not_one
                    || group.iter().any(|id| {
                        checker.rejected.contains(id)
                            || !checker.defined.contains(id)
                            || checker.accounted.get(id).copied().unwrap_or(0)
                                != counts.get(id).copied().unwrap_or(0)
                    })
                {
                    rejected.extend(group.iter().copied());
                    continue;
                }

                for id in &group {
                    typed.insert(*id, sinks[0].clone());
                }
            }

            if rejected.is_empty() {
                break;
            }

            candidates.retain(|id| !rejected.contains(id));
            typed = HashMap::new();
        }

        if typed.is_empty() {
            body
        } else {
            Box::new(StructuredEnumLocalTypingPass::apply(&body, &typed))
        }
    }
}

/// 数候选局部的出现：认得的位置计入 `Accounted`，流进的枚举记进 `Sinks`，同组关系记成边；
/// 定义的值不认得的记为拒绝。别的出现不计数——与总数对不上就整组剔除。
struct Checker<'a> {
    candidates: HashSet<i32>,
    returned: Option<TypeConstraint>,
    enums: Option<&'a dyn IEnumMemberNamer>,
    links: HashMap<i32, Vec<i32>>,
    accounted: HashMap<i32, i32>,
    sinks: HashMap<i32, Vec<TypeConstraint>>,
    defined: HashSet<i32>,
    rejected: HashSet<i32>,
}

impl Checker<'_> {
    /// 互相赋值连起来的候选局部（连通分量）。
    fn groups(&self) -> Vec<Vec<i32>> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut output: Vec<Vec<i32>> = Vec::new();
        for id in self.candidates.iter() {
            if !seen.insert(*id) {
                continue;
            }
            let mut group: Vec<i32> = Vec::new();
            let mut pending: Vec<i32> = vec![*id];
            while let Some(current) = pending.pop() {
                group.push(current);
                if let Some(nexts) = self.links.get(&current) {
                    for next in nexts {
                        if seen.insert(*next) {
                            pending.push(*next);
                        }
                    }
                }
            }
            output.push(group);
        }
        output
    }

    fn block(&mut self, block: &StructuredStatement) {
        let StructuredStatement::Block { statements, .. } = block else {
            return;
        };
        for statement in statements.iter() {
            self.statement(statement);
        }
    }

    fn statement(&mut self, statement: &StructuredStatement) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                self.semantic(statement);
            }
            StructuredStatement::Block { .. } => {
                self.block(statement);
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                self.scan(Some(condition));
                self.block(then);
                if let Some(otherwise) = otherwise {
                    self.block(otherwise);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                self.scan(Some(condition));
                self.block(body);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                self.block(body);
                self.scan(Some(condition));
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                self.semantic(initializer);
                self.scan(Some(condition));
                self.semantic(iterator);
                self.block(body);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                self.scan(Some(selector));
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        self.block(body);
                    }
                }
                self.block(default);
            }
            StructuredStatement::Try { body, handler, .. } => {
                self.block(body);
                self.block(handler);
            }
            StructuredStatement::ForEach { body, .. } => {
                self.block(body);
            }
            StructuredStatement::Using { body, .. } => {
                self.block(body);
            }
            _ => {}
        }
    }

    fn semantic(&mut self, statement: &SemanticStatement) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if self.candidates.contains(id)) =>
            {
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    unreachable!()
                };
                let id = *id;
                self.count(id);
                self.defined.insert(id);
                self.definition(id, value);
            }
            SemanticStatementKind::Assign { target, value } if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if self.candidates.contains(id)) =>
            {
                let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind else {
                    unreachable!()
                };
                let source_id = *source_id;
                for child in CoreWalk::children(target) {
                    self.scan(Some(&child));
                }
                if let Some(sink) =
                    StructuredEnumLocalTypingPass::enum_of(Some(&target.ty), self.enums)
                {
                    self.count(source_id);
                    self.sink(source_id, sink);
                }
            }
            SemanticStatementKind::Return { value: Some(value) } if self.returned.is_some() => {
                let peeled = Self::peel(value);
                if let SemanticExpressionKind::Local { id, .. } = &peeled.kind
                    && self.candidates.contains(id)
                {
                    let id = *id;
                    let returned = self.returned.clone().unwrap();
                    self.count(id);
                    self.sink(id, returned);
                } else {
                    for root in CoreWalk::roots(statement) {
                        self.scan(Some(&root));
                    }
                }
            }
            _ => {
                for root in CoreWalk::roots(statement) {
                    self.scan(Some(&root));
                }
            }
        }
    }

    /// 定义的值：整数常数、布尔值、零值 / 占位、本身就是枚举的值、同组的局部；别的拒绝。
    fn definition(&mut self, id: i32, value: &SemanticExpression) {
        let peeled = Self::peel(value);
        match &peeled.kind {
            SemanticExpressionKind::Constant {
                value: const_value, ..
            } if !matches!(
                const_value,
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Str(_) | ConstValue::Null
            ) =>
            {
                return;
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized") =>
            {
                return;
            }
            // 两臂都是整数常数的选择（csel 两个立即数）：选出来的是其中一个常数，发射时两臂各按枚举写。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect")
                && arguments.len() == 3
                && matches!(&arguments[1].kind, SemanticExpressionKind::Constant { value, .. } if !matches!(value, ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Str(_) | ConstValue::Null | ConstValue::Bool(_)))
                && matches!(&arguments[2].kind, SemanticExpressionKind::Constant { value, .. } if !matches!(value, ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Str(_) | ConstValue::Null | ConstValue::Bool(_))) =>
            {
                let condition = arguments[0].clone();
                self.scan(Some(&condition));
                return;
            }
            SemanticExpressionKind::Local { id: other_id, .. }
                if self.candidates.contains(other_id) =>
            {
                let other_id = *other_id;
                self.count(other_id);
                self.link(id, other_id);
                return;
            }
            _ => {}
        }

        if let Some(source) = StructuredEnumLocalTypingPass::enum_of(Some(&peeled.ty), self.enums) {
            self.sink(id, source);
            self.scan(Some(peeled));
            return;
        }

        if Self::is_boolean(peeled) {
            self.scan(Some(peeled));
            return;
        }

        self.rejected.insert(id);
        self.scan(Some(value));
    }

    /// 值位置：往里找候选局部认得的出现（到枚举的转换、枚举形参、与常数的相等比较）。
    fn scan(&mut self, expression: Option<&SemanticExpression>) {
        let Some(expression) = expression else {
            return;
        };
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "cast"
                    && matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if self.candidates.contains(id)) =>
            {
                if let Some(sink) =
                    StructuredEnumLocalTypingPass::enum_of(Some(&expression.ty), self.enums)
                    && let SemanticExpressionKind::Local { id, .. } = &operand.kind
                {
                    let id = *id;
                    self.count(id);
                    self.sink(id, sink);
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "!=")
                && matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if self.candidates.contains(id))
                && matches!(&right.kind, SemanticExpressionKind::Constant { value, .. } if !matches!(value, ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Str(_) | ConstValue::Null)) =>
            {
                if let SemanticExpressionKind::Local { id, .. } = &left.kind {
                    let id = *id;
                    self.count(id);
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "!=")
                && matches!(&left.kind, SemanticExpressionKind::Constant { value, .. } if !matches!(value, ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Str(_) | ConstValue::Null))
                && matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if self.candidates.contains(id)) =>
            {
                if let SemanticExpressionKind::Local { id, .. } = &right.kind {
                    let id = *id;
                    self.count(id);
                }
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                structure_return,
                ..
            } => {
                self.scan(receiver.as_deref());
                for (index, argument) in arguments.iter().enumerate() {
                    let sink = if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                        && self.candidates.contains(id)
                        && !parameter_types.is_empty()
                        && index < parameter_types.len()
                    {
                        StructuredEnumLocalTypingPass::enum_of(
                            Some(&parameter_types[index]),
                            self.enums,
                        )
                    } else {
                        None
                    };
                    if let Some(sink) = sink
                        && let SemanticExpressionKind::Local { id, .. } = &argument.kind
                    {
                        let id = *id;
                        self.count(id);
                        self.sink(id, sink);
                    } else {
                        self.scan(Some(argument));
                    }
                }
                self.scan(structure_return.as_deref());
            }
            SemanticExpressionKind::Lambda { .. } => {}
            _ => {
                for child in CoreWalk::children(expression) {
                    self.scan(Some(&child));
                }
            }
        }
    }

    fn count(&mut self, id: i32) {
        *self.accounted.entry(id).or_insert(0) += 1;
    }

    fn sink(&mut self, id: i32, ty: TypeConstraint) {
        self.sinks.entry(id).or_default().push(ty);
    }

    fn link(&mut self, left: i32, right: i32) {
        for (from, to) in [(left, right), (right, left)] {
            self.links.entry(from).or_default().push(to);
        }
    }

    /// 返回位上的 `abi.return_cast` 与宽度转换不改变是哪个值。
    fn peel(expression: &SemanticExpression) -> &SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
                Self::peel(&arguments[0])
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "zero_extend" | "sign_extend" | "truncate" | "int_convert" | "uint_convert"
                ) =>
            {
                Self::peel(operand)
            }
            _ => expression,
        }
    }

    fn is_boolean(expression: &SemanticExpression) -> bool {
        matches!(&expression.ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"))
            || matches!(&expression.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!")
    }
}
