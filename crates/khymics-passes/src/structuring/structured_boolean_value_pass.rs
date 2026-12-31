//! Port of `Khymics.Decompiler/Structuring/StructuredBooleanValuePass.cs` (568 lines):
//! 只看真假的 0 / 1 值写回 bool。clang 跨 φ 传 i1 时寄存器只保证第 0 位，测试也只看第 0 位：
//! 源码 `bool valid = true; … valid &= layer == ground; return hasSurface && valid;`
//! 反编译成 `int num2 = 1; … num2 = (int)(num2 & (int)((… == …) ? 1 : 0)); … return (num & 1) != 0;`。
//!
//! 布尔值：类型是 bool；比较、`!`、`&&`、`||`；两侧都是布尔值的 `& | ^`；两臂都是布尔值的选择；
//! 0 / 1 常数与零值占位；认定为布尔的局部；外面套的宽度转换不改变它（截断、零扩展、符号扩展都保留第 0 位与非零性）。
//! 只看真假的位置：`(E & 1) != 0` / `== 0` 与 `E != 0` / `== 0` 里的 E（E 是布尔值时它们就是 E / !E）；
//! if / while / for 的条件；`!`、`&&`、`||` 的操作数与选择的条件；只看真假的布尔运算的操作数；bool 形参、
//! bool 返回、bool 目标的赋值；另一个布尔局部的整颗赋值。
//!
//! 整数局部每次定义都是布尔值、每次出现都在只看真假的位置上时定成 bool（最大不动点：先全收，不满足的逐个剔除，
//! 别处的出现——下标、运算、整数形参、foreach / using / catch 声明、lambda 里——都算不满足）。定成 bool 之后它被观察到的
//! 只有真假，与原来的第 0 位 / 非零测试处处相同。最后把 `(E & 1) != 0` 写回 E、`== 0` 写回 !E，
//! 只看真假的位置上的 0 / 1 写成 false / true、布尔运算定成 bool。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap as CoreMap,
    SemanticExpressionWalk as CoreWalk, SemanticLocalRenumbering, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

const EXTENSIONS: [&str; 6] = [
    "zero_extend",
    "sign_extend",
    "cast",
    "int_convert",
    "uint_convert",
    "truncate",
];

fn is_bool_type(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::Integer { width: 1, .. })
        || matches!(
            ty,
            TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean"
        )
}

fn bool_of(expression: &SemanticExpression) -> TypeConstraint {
    TypeConstraint::Integer {
        width: 1,
        signedness: Signedness::Unsigned,
        evidence: expression.evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

/// C# `IsRegisterType`：能当候选的局部类型：整数（非 char）、Conflict / Unknown、指针。
fn is_register_type(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::Integer {
            is_character: false,
            ..
        }
    ) || matches!(
        ty,
        TypeConstraint::Conflict { .. }
            | TypeConstraint::Unknown { .. }
            | TypeConstraint::NativePointer { .. }
    )
}

fn is_comparison(operation: &str) -> bool {
    matches!(
        operation,
        "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"
    )
}

fn is_bit(expression: &SemanticExpression, bit: i64) -> bool {
    if let SemanticExpressionKind::Constant {
        value: ConstValue::Bool(truth),
        ..
    } = &expression.kind
    {
        return (if *truth { 1 } else { 0 }) == bit;
    }
    SemanticConstants::try_int64(expression) == Some(bit)
}

/// 布尔值（见类注释）；`flags` 是当前认定为布尔的局部。
fn is_boolean(expression: &SemanticExpression, flags: &HashSet<i32>) -> bool {
    if is_bool_type(&expression.ty) {
        return true;
    }
    match &expression.kind {
        SemanticExpressionKind::Constant { .. } => is_bit(expression, 0) || is_bit(expression, 1),
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default" => true,
        SemanticExpressionKind::Local { id, .. } => flags.contains(id),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if is_comparison(operator) => true,
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "&" | "|" | "^") => {
            is_boolean(left, flags) && is_boolean(right, flags)
        }
        SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!" => true,
        SemanticExpressionKind::Unary { operator, operand }
            if EXTENSIONS.contains(&operator.as_ref()) =>
        {
            is_boolean(operand, flags)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
            is_boolean(&arguments[0], flags)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
            is_boolean(&arguments[1], flags) && is_boolean(&arguments[2], flags)
        }
        _ => false,
    }
}

/// 剥掉布尔值外面的宽度转换与 bool 返回位上的 `abi.return_cast`。
/// 里面不是布尔值的不剥：`(bool)obj` 的 cast 是拆箱，剥掉就成了拿 object 当条件。
fn strip_extensions(
    mut expression: Arc<SemanticExpression>,
    flags: &HashSet<i32>,
) -> Arc<SemanticExpression> {
    loop {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if EXTENSIONS.contains(&operator.as_ref()) && is_boolean(operand, flags) =>
            {
                expression = operand.clone();
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast"
                && arguments.len() == 1
                && is_boolean(&arguments[0], flags) =>
            {
                expression = Arc::new(arguments[0].clone());
            }
            _ => return expression,
        }
    }
}

fn is_bool_parameter(parameter_types: &[TypeConstraint], index: usize) -> bool {
    !parameter_types.is_empty()
        && index < parameter_types.len()
        && is_bool_type(&parameter_types[index])
}

/// `(E & 1) != 0` / `== 0`、`E != 0` / `== 0`（两侧可以套宽度转换），E 是布尔值。
/// `negated` 为真表示 `== 0`，即 !E。返回 `(tested, negated)`。
fn is_truth_test(
    expression: &SemanticExpression,
    flags: &HashSet<i32>,
) -> Option<(Arc<SemanticExpression>, bool)> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "==" | "!=") {
        return None;
    }

    let other: Arc<SemanticExpression>;
    if is_bit(&strip_extensions(right.clone(), flags), 0)
        && !matches!(right.ty, TypeConstraint::Float { .. })
    {
        other = strip_extensions(left.clone(), flags);
    } else if is_bit(&strip_extensions(left.clone(), flags), 0)
        && !matches!(left.ty, TypeConstraint::Float { .. })
    {
        other = strip_extensions(right.clone(), flags);
    } else {
        return None;
    }

    let tested: Arc<SemanticExpression>;
    if let SemanticExpressionKind::Binary {
        operator: mask_op,
        left: mask_left,
        right: mask_right,
    } = &other.kind
        && mask_op.as_ref() == "&"
        && ((is_bit(&strip_extensions(mask_right.clone(), flags), 1)
            && is_boolean(mask_left, flags))
            || (is_bit(&strip_extensions(mask_left.clone(), flags), 1)
                && is_boolean(mask_right, flags)))
    {
        tested = if is_bit(&strip_extensions(mask_right.clone(), flags), 1) {
            mask_left.clone()
        } else {
            mask_right.clone()
        };
    } else if is_boolean(&other, flags) && !matches!(other.ty, TypeConstraint::Float { .. }) {
        tested = other.clone();
    } else {
        return None;
    }

    Some((tested, operator.as_ref() == "=="))
}

/// 数候选局部的出现：定义（整颗赋值的目标）与只看真假的位置上的读算「满足」，
/// 定义的值不是布尔值的记为拒绝。别的出现不计数——与 `CountLocals` 的总数对不上就剔除。
struct Checker {
    flags: HashSet<i32>,
    returns_bool: bool,
    accounted: HashMap<i32, i32>,
    defined: HashSet<i32>,
    rejected: HashSet<i32>,
}

impl Checker {
    fn new(flags: HashSet<i32>, returns_bool: bool) -> Self {
        Self {
            flags,
            returns_bool,
            accounted: HashMap::new(),
            defined: HashSet::new(),
            rejected: HashSet::new(),
        }
    }

    fn count(&mut self, id: i32) {
        *self.accounted.entry(id).or_insert(0) += 1;
    }

    fn block(&mut self, block: &StructuredStatement) {
        let StructuredStatement::Block { statements, .. } = block else {
            self.statement(block);
            return;
        };
        for statement in statements.iter() {
            self.statement(statement);
        }
    }

    fn statement(&mut self, statement: &StructuredStatement) {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => self.semantic(semantic),
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                self.truth(condition);
                self.block(then);
                if let Some(otherwise) = otherwise {
                    self.block(otherwise);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                self.truth(condition);
                self.block(body);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                self.block(body);
                self.truth(condition);
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                self.semantic(initializer);
                self.truth(condition);
                self.semantic(iterator);
                self.block(body);
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                self.scan(collection);
                self.block(body);
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                self.scan(initializer);
                self.block(body);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                self.scan(selector);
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
            _ => {}
        }
    }

    fn semantic(&mut self, statement: &SemanticStatement) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if self.flags.contains(id)) =>
            {
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    unreachable!()
                };
                let id = *id;
                self.count(id);
                self.defined.insert(id);
                if !is_boolean(value, &self.flags) {
                    self.rejected.insert(id);
                }
                self.truth(value);
            }
            SemanticStatementKind::Assign { target, value } => {
                for child in CoreWalk::children(target) {
                    self.scan(&child);
                }
                if is_bool_type(&target.ty) {
                    self.truth(value);
                } else {
                    self.scan(value);
                }
            }
            SemanticStatementKind::Return { value: Some(value) } if self.returns_bool => {
                self.truth(value);
            }
            _ => {
                for root in CoreWalk::roots(statement) {
                    self.scan(&root);
                }
            }
        }
    }

    /// 值位置：本身不算只看真假，只往里找嵌着的只看真假的位置。
    fn scan(&mut self, expression: &Arc<SemanticExpression>) {
        if let Some((tested, _)) = is_truth_test(expression, &self.flags) {
            self.truth(&tested);
            return;
        }

        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                self.truth(operand);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||") => {
                self.truth(left);
                self.truth(right);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let condition = Arc::new(arguments[0].clone());
                let when_true = Arc::new(arguments[1].clone());
                let when_false = Arc::new(arguments[2].clone());
                self.truth(&condition);
                self.scan(&when_true);
                self.scan(&when_false);
            }
            SemanticExpressionKind::Call {
                receiver,
                structure_return,
                arguments,
                parameter_types,
                ..
            } => {
                if let Some(part) = receiver {
                    self.scan(part);
                }
                if let Some(part) = structure_return {
                    self.scan(part);
                }
                for (index, argument) in arguments.iter().enumerate() {
                    let argument = Arc::new(argument.clone());
                    if is_bool_parameter(parameter_types, index) {
                        self.truth(&argument);
                    } else {
                        self.scan(&argument);
                    }
                }
            }
            SemanticExpressionKind::Lambda { .. } => {}
            _ => {
                for child in CoreWalk::children(expression) {
                    self.scan(&child);
                }
            }
        }
    }

    /// 只看真假的位置。
    fn truth(&mut self, expression: &Arc<SemanticExpression>) {
        if !is_boolean(expression, &self.flags) {
            self.scan(expression);
            return;
        }

        let stripped = strip_extensions(expression.clone(), &self.flags);
        match &stripped.kind {
            SemanticExpressionKind::Local { id, .. } if self.flags.contains(id) => {
                let id = *id;
                self.count(id);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&" | "|" | "^" | "&&" | "||")
                && is_boolean(left, &self.flags)
                && is_boolean(right, &self.flags) =>
            {
                let left = left.clone();
                let right = right.clone();
                self.truth(&left);
                self.truth(&right);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let parts: Vec<Arc<SemanticExpression>> =
                    arguments.iter().map(|a| Arc::new(a.clone())).collect();
                self.truth(&parts[0]);
                self.truth(&parts[1]);
                self.truth(&parts[2]);
            }
            _ => {
                self.scan(&stripped);
            }
        }
    }
}

/// 认定的局部定成 bool；只看真假的位置上的值写成布尔写法；`(E & 1) != 0` 写回 E。
struct Rewriter {
    flags: HashSet<i32>,
    returns_bool: bool,
}

impl Rewriter {
    fn block(&self, block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        StructuredStatement::Block {
            statements: Arc::from(
                statements
                    .iter()
                    .map(|statement| self.statement(statement))
                    .collect::<Vec<_>>(),
            ),
            evidence: evidence.clone(),
        }
    }

    fn statement(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: self.semantic(semantic),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: self.truth(self.map(condition.clone())),
                then: Box::new(self.block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: self.truth(self.map(condition.clone())),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body)),
                condition: self.truth(self.map(condition.clone())),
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
                initializer: self.semantic(initializer),
                condition: self.truth(self.map(condition.clone())),
                iterator: self.semantic(iterator),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: self.map(collection.clone()),
                body: Box::new(self.block(body)),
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
                initializer: self.map(initializer.clone()),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: self.map(selector.clone()),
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
                                    body: Box::new(self.block(body)),
                                    evidence: evidence.clone(),
                                    includes_default: *includes_default,
                                }
                            } else {
                                item.clone()
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.block(default)),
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
                body: Box::new(self.block(body)),
                handler: Box::new(self.block(handler)),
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

    fn semantic(&self, statement: &SemanticStatement) -> SemanticStatement {
        let mapped = CoreMap::map_statement(statement, &|expression| self.node(expression));
        match &mapped.kind {
            SemanticStatementKind::Assign { target, value } if is_bool_type(&target.ty) => {
                let value = self.truth(value.clone());
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value,
                    },
                    evidence: mapped.evidence.clone(),
                }
            }
            SemanticStatementKind::Return { value: Some(value) } if self.returns_bool => {
                let value = self.truth(value.clone());
                SemanticStatement {
                    kind: SemanticStatementKind::Return { value: Some(value) },
                    evidence: mapped.evidence.clone(),
                }
            }
            _ => mapped,
        }
    }

    fn map(&self, expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        CoreMap::map(expression, &|node| self.node(node))
    }

    /// 只看真假的位置上的符号位：有符号整数的 `x >>u (W - 1)`（8/16 位带外层 `& 1` 以清零提升高位，
    /// 32/64 位有无 `& 1` 均可）只可能是 0 / 1，就是 `x < 0`；`~x >>u (W - 1)` 是 `x >= 0`。
    /// 操作数是无符号数时不认（那是测最高位）。
    fn sign_bit(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let mut has_mask1 = false;
        let mut candidate = expression.clone();
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &candidate.kind
            && operator.as_ref() == "&"
        {
            if SemanticConstants::try_int64(right) == Some(1) {
                candidate = left.clone();
                has_mask1 = true;
            } else if SemanticConstants::try_int64(left) == Some(1) {
                candidate = right.clone();
                has_mask1 = true;
            }
        }

        let SemanticExpressionKind::Binary {
            operator,
            left: shifted,
            right: amount,
        } = &candidate.kind
        else {
            return None;
        };
        if operator.as_ref() != ">>u" {
            return None;
        }
        let bits = SemanticConstants::try_int64(amount)?;
        let shifted = shifted.clone();

        let inverted = matches!(
            &shifted.kind,
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "~"
        );
        let operand: Arc<SemanticExpression> = if inverted {
            if let SemanticExpressionKind::Unary { operand, .. } = &shifted.kind {
                operand.clone()
            } else {
                unreachable!()
            }
        } else {
            shifted.clone()
        };
        let TypeConstraint::Integer {
            width, signedness, ..
        } = &operand.ty
        else {
            return None;
        };
        let width = *width;
        if *signedness == Signedness::Unsigned
            || bits != i64::from(width) - 1
            || !matches!(width, 8 | 16 | 32 | 64)
            || ((width == 8 || width == 16) && !has_mask1)
        {
            return None;
        }

        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if inverted { ">=" } else { "<" }),
                left: operand.clone(),
                right: Arc::new(SemanticExpression::constant(
                    if width <= 32 {
                        ConstValue::I32(0)
                    } else {
                        ConstValue::I64(0)
                    },
                    operand.ty.clone(),
                    expression.evidence.clone(),
                )),
            },
            ty: bool_of(expression),
            evidence: expression.evidence.clone(),
        }))
    }

    /// 自底向上：局部换类型，`(E & 1) != 0` 写回 E，逻辑运算与 bool 形参上的值写成布尔写法。
    fn node(&self, expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && self.flags.contains(id)
        {
            let mut replaced = (*expression).clone();
            replaced.ty = bool_of(&expression);
            return Arc::new(replaced);
        }

        if let Some((tested, negated)) = is_truth_test(&expression, &self.flags) {
            let value = self.truth(tested);
            return if negated {
                StructuredStatementFactory::negate(&value)
            } else {
                value
            };
        }

        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: self.truth(operand.clone()),
                    },
                    ty: bool_of(&expression),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||") => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: self.truth(left.clone()),
                    right: self.truth(right.clone()),
                },
                ty: bool_of(&expression),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let mut replaced = (*expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                    &mut replaced.kind
                {
                    let mut next: Vec<SemanticExpression> = arguments.to_vec();
                    let condition = Arc::new(arguments[0].clone());
                    next[0] = (*self.truth(condition)).clone();
                    *arguments = Arc::from(next);
                }
                Arc::new(replaced)
            }
            SemanticExpressionKind::Call {
                parameter_types, ..
            } if !parameter_types.is_empty() => {
                let SemanticExpressionKind::Call { arguments, .. } = &expression.kind else {
                    unreachable!()
                };
                let next: Vec<SemanticExpression> = arguments
                    .iter()
                    .enumerate()
                    .map(|(index, argument)| {
                        if is_bool_parameter(parameter_types, index) {
                            let argument = Arc::new(argument.clone());
                            (*self.truth(argument)).clone()
                        } else {
                            argument.clone()
                        }
                    })
                    .collect();
                let mut replaced = (*expression).clone();
                if let SemanticExpressionKind::Call { arguments, .. } = &mut replaced.kind {
                    *arguments = Arc::from(next);
                }
                Arc::new(replaced)
            }
            _ => expression,
        }
    }

    /// 只看真假的位置上的布尔值写成 bool：去掉宽度转换，0 / 1 写成 false / true，布尔运算与选择定成 bool。
    fn truth(&self, expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let Some(sign) = Self::sign_bit(&strip_extensions(expression.clone(), &self.flags)) {
            return sign;
        }

        // bool 返回位上的值还包着一层 ABI 返回转换。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "abi.return_cast"
            && arguments.len() == 1
            && let Some(returned_sign) = Self::sign_bit(&strip_extensions(
                Arc::new(arguments[0].clone()),
                &self.flags,
            ))
        {
            let mut replaced = (*expression).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut replaced.kind {
                let mut next: Vec<SemanticExpression> = arguments.to_vec();
                next[0] = (*returned_sign).clone();
                *arguments = Arc::from(next);
            }
            return Arc::new(replaced);
        }

        if !is_boolean(&expression, &self.flags) {
            return expression;
        }

        let value = strip_extensions(expression, &self.flags);
        match &value.kind {
            SemanticExpressionKind::Constant { .. } => Arc::new(SemanticExpression::constant(
                ConstValue::Bool(is_bit(&value, 1)),
                bool_of(&value),
                value.evidence.clone(),
            )),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default" => {
                Arc::new(SemanticExpression::constant(
                    ConstValue::Bool(is_bit(&value, 1)),
                    bool_of(&value),
                    value.evidence.clone(),
                ))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&"
                && is_bit(&strip_extensions(right.clone(), &self.flags), 1) =>
            {
                self.truth(left.clone())
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&"
                && is_bit(&strip_extensions(left.clone(), &self.flags), 1) =>
            {
                self.truth(right.clone())
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&" | "|" | "^") => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: self.truth(left.clone()),
                    right: self.truth(right.clone()),
                },
                ty: bool_of(&value),
                evidence: value.evidence.clone(),
            }),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let parts: Vec<Arc<SemanticExpression>> =
                    arguments.iter().map(|a| Arc::new(a.clone())).collect();
                let mut replaced = (*value).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                    &mut replaced.kind
                {
                    *arguments = Arc::from(vec![
                        (*self.truth(parts[0].clone())).clone(),
                        (*self.truth(parts[1].clone())).clone(),
                        (*self.truth(parts[2].clone())).clone(),
                    ]);
                }
                replaced.ty = bool_of(&value);
                Arc::new(replaced)
            }
            _ if is_bool_type(&value.ty) => value,
            _ => {
                let mut replaced = (*value).clone();
                replaced.ty = bool_of(&value);
                Arc::new(replaced)
            }
        }
    }
}

/// C# `StructuredBooleanValuePass : IStructuredResugaringPass`。
pub struct StructuredBooleanValuePass;

impl Default for StructuredBooleanValuePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredBooleanValuePass {
    pub fn new() -> Self {
        Self
    }

    fn flags(body: &StructuredStatement, returns_bool: bool) -> HashSet<i32> {
        let counts = StructuredExpressionWalk::count_locals(body);
        let mut by_id: HashMap<i32, Vec<TypeConstraint>> = HashMap::new();
        for node in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                by_id.entry(*id).or_default().push(node.ty.clone());
            }
        }
        let mut candidates: HashSet<i32> = by_id
            .iter()
            .filter(|(id, types)| {
                **id < SemanticLocalRenumbering::NESTED_BASE
                    && types.iter().all(is_register_type)
                    && types.iter().any(|ty| !is_bool_type(ty))
            })
            .map(|(id, _)| *id)
            .collect();
        while !candidates.is_empty() {
            let mut checker = Checker::new(candidates.clone(), returns_bool);
            checker.block(body);
            let rejected: Vec<i32> = candidates
                .iter()
                .copied()
                .filter(|id| {
                    !checker.defined.contains(id)
                        || checker.rejected.contains(id)
                        || checker.accounted.get(id).copied().unwrap_or(0)
                            != counts.get(id).copied().unwrap_or(0)
                })
                .collect();
            if rejected.is_empty() {
                break;
            }
            for id in rejected {
                candidates.remove(&id);
            }
        }
        candidates
    }
}

impl IStructuredResugaringPass for StructuredBooleanValuePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let returns_bool = is_bool_type(&context.semantic.return_type);
        let flags = Self::flags(&body, returns_bool);
        Box::new(
            Rewriter {
                flags,
                returns_bool,
            }
            .block(&body),
        )
    }
}
