//! Port of `Khymics.Decompiler/Semantics/FloatContextConstantTyping.cs`.
//!
//! 浮点位置上的裸整数常量是位串，不是数值。clang 在 AArch64 上把浮点字面量放进 FP 寄存器只有按位搬运一条路，
//! 数值转换一定是 `scvtf` / `ucvtf`，在 IR 里是 `float_convert` 一元运算，不会是裸常量。
//! 浮点位置：赋值目标、调用 / 构造的形参、数组初始化器的元素、方法返回、浮点运算与比较的另一侧、
//! 以及这些位置上 select 的两臂。位宽一致才换，值按 IEEE 重解释。位串局部（整数类型、每次定义都是整数常量、
//! 每次读都落在同一宽度的浮点位置上）一并定成同宽浮点。32 位位置上的 double 常量值在 float 里原样放得下才换。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};

use super::access_path_folding::AccessPathFolding;
use super::hfa_value_packing::HfaValuePacking;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::AbiLayoutClassifier;

/// C# `record FloatContextConstantTypingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct FloatContextConstantTypingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct FloatContextConstantTyping;

impl FloatContextConstantTyping {
    pub fn apply(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> FloatContextConstantTypingResult {
        let bit_locals = Self::bit_pattern_locals(&method, abi);
        let mut folded = bit_locals.len() as i32;
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let retyped_statement = Self::retyped(statement, &bit_locals);
                let count = Cell::new(0i32);
                let rewritten =
                    Self::rewrite_statement(&retyped_statement, &method.return_type, abi, &count);
                folded += count.get();
                if rewritten != *statement {
                    let builder = statements.get_or_insert_with(|| block.statements.to_vec());
                    builder[index] = rewritten;
                }
            }
            blocks.push(match statements {
                Some(statements) => SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
                None => block.clone(),
            });
        }
        if folded == 0 {
            FloatContextConstantTypingResult { method, folded: 0 }
        } else {
            FloatContextConstantTypingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                folded,
            }
        }
    }

    /// 把位串局部的每次出现（定义与读）定成同宽浮点。
    fn retyped(statement: &SemanticStatement, bit_locals: &HashMap<i32, i32>) -> SemanticStatement {
        if bit_locals.is_empty() {
            return statement.clone();
        }
        SemanticExpressionMap::map_statement(statement, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(width) = bit_locals.get(id)
            {
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: TypeConstraint::Float {
                        width: *width,
                        evidence: expression.evidence.clone(),
                    },
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        })
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        return_type: &TypeConstraint,
        abi: Option<&dyn AbiLayoutClassifier>,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        let count = Cell::new(0i32);
        let mut rewritten = SemanticExpressionMap::map_statement(statement, &|expression| {
            Self::expression(expression, abi, &count)
        });
        match &rewritten.kind {
            SemanticStatementKind::Assign { target, value }
                if Self::float_width(&target.ty).is_some() =>
            {
                let width = Self::float_width(&target.ty).unwrap_or(0);
                if let Some(new_value) = Self::in_context(value, &target.ty, width, &count) {
                    rewritten = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: new_value,
                        },
                        evidence: rewritten.evidence.clone(),
                    };
                }
            }
            SemanticStatementKind::Return {
                value: Some(returned),
            } if Self::float_width(return_type).is_some() => {
                let width = Self::float_width(return_type).unwrap_or(0);
                if let Some(new_value) = Self::in_context(returned, return_type, width, &count) {
                    rewritten = SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(new_value),
                        },
                        evidence: rewritten.evidence.clone(),
                    };
                }
            }
            _ => {}
        }
        folded.set(folded.get() + count.get());
        rewritten
    }

    fn expression(
        expression: Arc<SemanticExpression>,
        abi: Option<&dyn AbiLayoutClassifier>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } if !parameter_types.is_empty() => {
                match Self::arguments(arguments, parameter_types, folded) {
                    Some(new_arguments) => {
                        let mut kind = expression.kind.clone();
                        if let SemanticExpressionKind::Call {
                            arguments: args, ..
                        } = &mut kind
                        {
                            *args = new_arguments;
                        }
                        Arc::new(SemanticExpression {
                            kind,
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        })
                    }
                    None => expression,
                }
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } if !parameter_types.is_empty() => {
                match Self::arguments(arguments, parameter_types, folded) {
                    Some(new_arguments) => {
                        let mut kind = expression.kind.clone();
                        if let SemanticExpressionKind::NewObject {
                            arguments: args, ..
                        } = &mut kind
                        {
                            *args = new_arguments;
                        }
                        Arc::new(SemanticExpression {
                            kind,
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        })
                    }
                    None => expression,
                }
            }
            SemanticExpressionKind::NewObject { .. } => {
                match Self::homogeneous_parameters(&expression, abi) {
                    Some(lanes) => match &expression.kind {
                        SemanticExpressionKind::NewObject { arguments, .. } => {
                            match Self::arguments(arguments, &lanes, folded) {
                                Some(new_arguments) => {
                                    let mut kind = expression.kind.clone();
                                    if let SemanticExpressionKind::NewObject {
                                        arguments: args,
                                        ..
                                    } = &mut kind
                                    {
                                        *args = new_arguments;
                                    }
                                    Arc::new(SemanticExpression {
                                        kind,
                                        ty: expression.ty.clone(),
                                        evidence: expression.evidence.clone(),
                                    })
                                }
                                None => expression.clone(),
                            }
                        }
                        _ => expression.clone(),
                    },
                    None => expression.clone(),
                }
            }
            SemanticExpressionKind::NewArray {
                element_type,
                elements,
                ..
            } if expression.has_initializer()
                && Self::float_width_of_key(element_type).is_some() =>
            {
                let width = Self::float_width_of_key(element_type).unwrap_or(0);
                let element_ty = TypeConstraint::Float {
                    width,
                    evidence: expression.evidence.clone(),
                };
                let params: Vec<TypeConstraint> = vec![element_ty; elements.len()];
                match Self::arguments(elements, &params, folded) {
                    Some(new_elements) => {
                        let mut kind = expression.kind.clone();
                        if let SemanticExpressionKind::NewArray { elements: els, .. } = &mut kind {
                            *els = new_elements;
                        }
                        Arc::new(SemanticExpression {
                            kind,
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        })
                    }
                    None => expression,
                }
            }
            SemanticExpressionKind::Binary { .. } => {
                if let Some(scaled) = Self::lane_scalar(&expression, abi, folded) {
                    return scaled;
                }
                if matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if Self::is_float_operation(operator, &expression.ty))
                {
                    return Self::operands(&expression, folded);
                }
                expression
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::is_select(name, arguments.len())
                && arguments.len() == 3
                && (Self::float_width(&expression.ty).is_some()
                    || Self::float_width(&arguments[1].ty).is_some()
                    || Self::float_width(&arguments[2].ty).is_some()) =>
            {
                let target = if Self::float_width(&expression.ty).is_some() {
                    expression.ty.clone()
                } else if Self::float_width(&arguments[1].ty).is_some() {
                    arguments[1].ty.clone()
                } else {
                    arguments[2].ty.clone()
                };
                let width = Self::float_width(&target).unwrap_or(0);
                Self::in_context(&expression, &target, width, folded).unwrap_or(expression)
            }
            _ => expression,
        }
    }

    /// 一侧已是浮点的运算 / 比较：另一侧的裸整数常量就是同宽浮点的位串。
    fn operands(binary: &Arc<SemanticExpression>, folded: &Cell<i32>) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return binary.clone();
        };
        let mut left_width = Self::float_width(&left.ty);
        let mut right_width = Self::float_width(&right.ty);
        // 常量自带的浮点类型（d 寄存器清零定成的 double）不说明运算的宽度：另一侧不是常量、是浮点时由它定。
        if matches!(&left.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(&right.kind, SemanticExpressionKind::Constant { .. })
            && right_width.is_some()
        {
            left_width = None;
        } else if matches!(&right.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(&left.kind, SemanticExpressionKind::Constant { .. })
            && left_width.is_some()
        {
            right_width = None;
        }

        if left_width.is_none() && right_width.is_none() {
            if !matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
                || Self::float_width(&binary.ty).is_none()
            {
                return binary.clone();
            }
            let width = Self::float_width(&binary.ty).unwrap_or(0);
            let new_left = Self::in_context(left, &binary.ty, width, folded);
            let new_right = Self::in_context(right, &binary.ty, width, folded);
            if new_left.is_none() && new_right.is_none() {
                return binary.clone();
            }
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: new_left.unwrap_or_else(|| left.clone()),
                    right: new_right.unwrap_or_else(|| right.clone()),
                },
                ty: binary.ty.clone(),
                evidence: binary.evidence.clone(),
            });
        }

        if let (Some(from_left), None) = (left_width, right_width)
            && let Some(retyped_right) = Self::in_context(right, &left.ty, from_left, folded)
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: left.clone(),
                    right: retyped_right,
                },
                ty: binary.ty.clone(),
                evidence: binary.evidence.clone(),
            });
        }
        if let (None, Some(from_right)) = (left_width, right_width)
            && let Some(retyped_left) = Self::in_context(left, &right.ty, from_right, folded)
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: retyped_left,
                    right: right.clone(),
                },
                ty: binary.ty.clone(),
                evidence: binary.evidence.clone(),
            });
        }
        binary.clone()
    }

    /// HFA 值与标量的逐 lane 乘除：标量常量是 HFA 元素类型的值。
    fn lane_scalar(
        binary: &Arc<SemanticExpression>,
        abi: Option<&dyn AbiLayoutClassifier>,
        folded: &Cell<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "*f" | "/f") {
            return None;
        }
        let (aggregate, scalar, scalar_on_right) = match (&left.kind, &right.kind) {
            (SemanticExpressionKind::Constant { .. }, SemanticExpressionKind::Constant { .. }) => {
                return None;
            }
            (_, SemanticExpressionKind::Constant { .. })
                if HfaValuePacking::homogeneous_count(&left.ty, abi) > 1 =>
            {
                (left.clone(), right.clone(), true)
            }
            (SemanticExpressionKind::Constant { .. }, _)
                if HfaValuePacking::homogeneous_count(&right.ty, abi) > 1 =>
            {
                (right.clone(), left.clone(), false)
            }
            _ => return None,
        };
        let element = HfaValuePacking::element_type(&aggregate.ty, abi, &scalar.evidence);
        let width = Self::float_width(&element)?;
        let typed = Self::in_context(&scalar, &element, width, folded)?;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: if scalar_on_right {
                    left.clone()
                } else {
                    typed.clone()
                },
                right: if scalar_on_right {
                    typed
                } else {
                    right.clone()
                },
            },
            ty: binary.ty.clone(),
            evidence: binary.evidence.clone(),
        }))
    }

    fn arguments(
        arguments: &[SemanticExpression],
        parameters: &[TypeConstraint],
        folded: &Cell<i32>,
    ) -> Option<Arc<[SemanticExpression]>> {
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            if index >= parameters.len() {
                break;
            }
            let Some(width) = Self::float_width(&parameters[index]) else {
                continue;
            };
            let Some(value) = Self::in_context(
                &Arc::new(argument.clone()),
                &parameters[index],
                width,
                folded,
            ) else {
                continue;
            };
            let builder = builder.get_or_insert_with(|| arguments.to_vec());
            builder[index] = (*value).clone();
        }
        builder.map(Arc::from)
    }

    /// 浮点位置上的值：裸整数常量换成同一位串的浮点常量；select 两臂各自按这个位置换，select 本身随之定成浮点。
    fn in_context(
        value: &Arc<SemanticExpression>,
        target: &TypeConstraint,
        width: i32,
        folded: &Cell<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        match &value.kind {
            SemanticExpressionKind::Constant { value: raw, .. }
                if matches!(
                    &value.ty,
                    TypeConstraint::Integer {
                        is_character: false,
                        ..
                    }
                ) =>
            {
                let integer_ty = match &value.ty {
                    TypeConstraint::Integer { width: w, .. } => TypeConstraint::Integer {
                        width: *w,
                        signedness: match &value.ty {
                            TypeConstraint::Integer { signedness, .. } => *signedness,
                            _ => unreachable!(),
                        },
                        evidence: value.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    _ => unreachable!(),
                };
                let _ = raw;
                let bits = Self::bits(value, &integer_ty, width)?;
                folded.set(folded.get() + 1);
                let const_value = if width == 32 {
                    ConstValue::F32(f32::from_bits(bits as u32))
                } else {
                    ConstValue::F64(f64::from_bits(bits))
                };
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: const_value,
                        written_to_register: false,
                    },
                    ty: target.clone(),
                    evidence: value.evidence.clone(),
                }))
            }
            SemanticExpressionKind::Constant { .. } if width == 32 => {
                let single = Self::exact_single(value)?;
                folded.set(folded.get() + 1);
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::F32(single),
                        written_to_register: false,
                    },
                    ty: target.clone(),
                    evidence: value.evidence.clone(),
                }))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::is_select(name, arguments.len()) => {
                let when_true =
                    Self::in_context(&Arc::new(arguments[1].clone()), target, width, folded);
                let when_false =
                    Self::in_context(&Arc::new(arguments[2].clone()), target, width, folded);
                if when_true.is_none() && when_false.is_none() {
                    return None;
                }
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut kind
                {
                    let mut new_args = args.to_vec();
                    new_args[1] = when_true
                        .map(|v| (*v).clone())
                        .unwrap_or_else(|| args[1].clone());
                    new_args[2] = when_false
                        .map(|v| (*v).clone())
                        .unwrap_or_else(|| args[2].clone());
                    *args = Arc::from(new_args);
                }
                Some(Arc::new(SemanticExpression {
                    kind,
                    ty: if Self::float_width(&value.ty).is_some() {
                        value.ty.clone()
                    } else {
                        target.clone()
                    },
                    evidence: value.evidence.clone(),
                }))
            }
            _ => None,
        }
    }

    /// 整数常量在 `width` 位浮点位置上的位串：32 / 64 位常量（32 位位串也可以装在零扩展的 64 位常量里），或任何宽度的 0。
    fn bits(constant: &SemanticExpression, integer: &TypeConstraint, width: i32) -> Option<u64> {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return None;
        };
        if !matches!(
            value,
            ConstValue::I8(_)
                | ConstValue::U8(_)
                | ConstValue::I16(_)
                | ConstValue::U16(_)
                | ConstValue::I32(_)
                | ConstValue::U32(_)
                | ConstValue::I64(_)
                | ConstValue::U64(_)
        ) {
            return None;
        }
        let signed = SemanticConstants::try_int64_value(value)?;
        let raw = signed as u64;
        let TypeConstraint::Integer {
            width: integer_width,
            ..
        } = integer
        else {
            return None;
        };
        if raw == 0 {
            return (*integer_width >= 8).then_some(0);
        }
        match (width, *integer_width) {
            (32, 32) if raw <= u32::MAX as u64 || (signed >= i32::MIN as i64 && signed < 0) => {
                Some(raw & u32::MAX as u64)
            }
            (32, 64) if raw <= u32::MAX as u64 => Some(raw),
            (64, 64) => Some(raw),
            _ => None,
        }
    }

    /// double 常量（值是 double，或 64 位浮点类型上的位串）在 float 里原样放得下时的 float 值。
    fn exact_single(constant: &SemanticExpression) -> Option<f32> {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return None;
        };
        let wide: f64 = match value {
            ConstValue::F64(v) => *v,
            ConstValue::I64(_) | ConstValue::U64(_) => {
                // 64 位浮点类型上的位串（或更宽类型上的 0）。
                let TypeConstraint::Float { width, .. } = &constant.ty else {
                    return None;
                };
                let bits = SemanticConstants::try_int64_value(value)?;
                if *width >= 64 && (*width == 64 || bits == 0) {
                    f64::from_bits(bits as u64)
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        let single = wide as f32;
        (single as f64 == wide).then_some(single)
    }

    fn is_select(name: &str, argument_count: usize) -> bool {
        matches!(name, "ssa.select" | "cselect") && argument_count == 3
    }

    /// 浮点算术与比较：降层写成 `+f` / `compare.f`，条件码折叠之后是 `==` / `<` 等。
    fn is_float_operation(operator: &str, result_type: &TypeConstraint) -> bool {
        matches!(
            operator,
            "+f" | "-f" | "*f" | "/f" | "compare.f" | "==" | "!=" | "<" | "<=" | ">" | ">="
        ) || (matches!(operator, "+" | "-" | "*" | "/") && Self::float_width(result_type).is_some())
    }

    /// 浮点类型的位宽：`float` 32、`double` 64；不是浮点返回 null。
    fn float_width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Float { width: 32 | 64, .. } => match ty {
                TypeConstraint::Float { width, .. } => Some(*width),
                _ => unreachable!(),
            },
            TypeConstraint::ManagedValue { ty: key, .. } => Self::float_width_of_key(key),
            _ => None,
        }
    }

    fn float_width_of_key(key: &khymics_core::model::TypeKey) -> Option<i32> {
        if key.namespace.as_ref() == "System" && key.generic_arguments.is_empty() {
            match key.name.as_ref() {
                "Single" => Some(32),
                "Double" => Some(64),
                _ => None,
            }
        } else {
            None
        }
    }

    /// 位串局部：整数类型、每次定义都是整数常量、每次读都落在同一宽度的浮点位置上。
    fn bit_pattern_locals(
        method: &SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> HashMap<i32, i32> {
        let mut widths: HashMap<i32, i32> = HashMap::new();
        let mut rejected: HashSet<i32> = HashSet::new();
        let mut definitions: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        let target_id = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        if Self::is_integer_local(target)
                            && matches!(&value.kind, SemanticExpressionKind::Constant { .. })
                            && matches!(
                                &value.ty,
                                TypeConstraint::Integer {
                                    is_character: false,
                                    ..
                                }
                            )
                        {
                            definitions
                                .entry(target_id)
                                .or_default()
                                .push(value.clone());
                        } else {
                            rejected.insert(target_id);
                        }
                        Self::uses(
                            value,
                            Self::float_width(&target.ty),
                            &mut widths,
                            &mut rejected,
                            abi,
                        );
                    }
                    SemanticStatementKind::Assign { target, value } => {
                        Self::uses(target, None, &mut widths, &mut rejected, abi);
                        Self::uses(
                            value,
                            Self::float_width(&target.ty),
                            &mut widths,
                            &mut rejected,
                            abi,
                        );
                    }
                    SemanticStatementKind::Return {
                        value: Some(returned),
                    } => {
                        Self::uses(
                            returned,
                            Self::float_width(&method.return_type),
                            &mut widths,
                            &mut rejected,
                            abi,
                        );
                    }
                    _ => {
                        for root in SemanticExpressionWalk::roots(statement) {
                            Self::uses(&root, None, &mut widths, &mut rejected, abi);
                        }
                    }
                }
            }
        }

        widths
            .into_iter()
            .filter(|(id, width)| {
                !rejected.contains(id)
                    && definitions.get(id).is_some_and(|constants| {
                        constants.iter().all(|constant| {
                            matches!(&constant.ty, TypeConstraint::Integer { .. })
                                && Self::bits(constant, &constant.ty, *width).is_some()
                        })
                    })
            })
            .collect()
    }

    fn is_integer_local(local: &Arc<SemanticExpression>) -> bool {
        matches!(
            &local.ty,
            TypeConstraint::Integer {
                width: 32 | 64,
                is_character: false,
                ..
            }
        )
    }

    /// 记下表达式里每次读整数局部时所处的位置。
    fn uses(
        expression: &Arc<SemanticExpression>,
        context: Option<i32>,
        widths: &mut HashMap<i32, i32>,
        rejected: &mut HashSet<i32>,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } if Self::is_integer_local(expression) => {
                match (context, widths.get(id)) {
                    (Some(width), None) => {
                        widths.insert(*id, width);
                    }
                    (Some(width), Some(seen)) if *seen == width => {}
                    _ => {
                        rejected.insert(*id);
                    }
                }
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                structure_return,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::uses(receiver, None, widths, rejected, abi);
                }
                if let Some(structure_return) = structure_return {
                    Self::uses(structure_return, None, widths, rejected, abi);
                }
                Self::argument_uses(arguments, parameter_types, widths, rejected, abi);
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => {
                let parameters: Vec<TypeConstraint> = if parameter_types.is_empty() {
                    Self::homogeneous_parameters(expression, abi).unwrap_or_default()
                } else {
                    parameter_types.to_vec()
                };
                Self::argument_uses(arguments, &parameters, widths, rejected, abi);
            }
            SemanticExpressionKind::NewArray {
                element_type,
                length,
                extra_lengths,
                elements,
                ..
            } if expression.has_initializer()
                && Self::float_width_of_key(element_type).is_some() =>
            {
                let element_width = Self::float_width_of_key(element_type);
                Self::uses(length, None, widths, rejected, abi);
                for extra in extra_lengths.iter() {
                    Self::uses(&Arc::new(extra.clone()), None, widths, rejected, abi);
                }
                for element in elements.iter() {
                    Self::uses(
                        &Arc::new(element.clone()),
                        element_width,
                        widths,
                        rejected,
                        abi,
                    );
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if Self::is_float_operation(operator, &expression.ty) => {
                let operation = if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") {
                    Self::float_width(&expression.ty)
                } else {
                    None
                };
                Self::uses(
                    left,
                    Self::float_width(&right.ty).or(operation),
                    widths,
                    rejected,
                    abi,
                );
                Self::uses(
                    right,
                    Self::float_width(&left.ty).or(operation),
                    widths,
                    rejected,
                    abi,
                );
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::is_select(name, arguments.len()) => {
                Self::uses(&Arc::new(arguments[0].clone()), None, widths, rejected, abi);
                let arm_context = context.or_else(|| Self::float_width(&expression.ty));
                Self::uses(
                    &Arc::new(arguments[1].clone()),
                    arm_context,
                    widths,
                    rejected,
                    abi,
                );
                Self::uses(
                    &Arc::new(arguments[2].clone()),
                    arm_context,
                    widths,
                    rejected,
                    abi,
                );
            }
            _ => {
                for child in SemanticExpressionWalk::children(expression) {
                    Self::uses(&child, None, widths, rejected, abi);
                }
            }
        }
    }

    fn argument_uses(
        arguments: &[SemanticExpression],
        parameters: &[TypeConstraint],
        widths: &mut HashMap<i32, i32>,
        rejected: &mut HashSet<i32>,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) {
        for (index, argument) in arguments.iter().enumerate() {
            let context = if parameters.is_empty() || index >= parameters.len() {
                None
            } else {
                Self::float_width(&parameters[index])
            };
            Self::uses(&Arc::new(argument.clone()), context, widths, rejected, abi);
        }
    }

    /// HFA 的按分量构造：每个分量都是元素类型的浮点。
    fn homogeneous_parameters(
        created: &Arc<SemanticExpression>,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Option<Vec<TypeConstraint>> {
        let SemanticExpressionKind::NewObject {
            arguments, members, ..
        } = &created.kind
        else {
            return None;
        };
        if members.is_empty()
            && arguments.len() > 1
            && HfaValuePacking::homogeneous_count(&created.ty, abi) == arguments.len() as i32
        {
            let element = HfaValuePacking::element_type(&created.ty, abi, &created.evidence);
            Some(vec![element; arguments.len()])
        } else {
            None
        }
    }
}
