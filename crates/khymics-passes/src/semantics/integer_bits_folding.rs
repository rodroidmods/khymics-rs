//! Port of `Khymics.Decompiler/Semantics/IntegerBitsFolding.cs`.
//!
//! 按位算出来的空操作掩码。LLVM InstCombine 按「已知为 0 的位」和「用得到的位」增删掩码、合并移位，
//! 留下的 `(int)(b & -65281L | c << 8)`（`bfi`，b 是 byte）、`(x & 0xFFFFFFFFFFFFFFL) << 8`、
//! `(uint)(x & ~(1L << 32))` 源码里都没有那个掩码。掩码清掉的每一位，要么操作数上本来就是 0，要么后面用不到，掩码就可以去掉。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticMethod,
    Signedness, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;

const MAXIMUM_DEPTH: i32 = 12;

pub struct IntegerBitsFolding;

impl IntegerBitsFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        SemanticExpressionMap::map_method(&method, &|expression| {
            Self::rewrite_with(&expression, Some(&definitions))
        })
    }

    pub fn rewrite(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        Self::rewrite_with(expression, None)
    }

    /// `definitions`：只赋值一次的局部 → 那次赋的值；只用它的类型判已知为 0 的高位。
    pub fn rewrite_with(
        expression: &Arc<SemanticExpression>,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Arc<SemanticExpression> {
        let matches = match &expression.kind {
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "&" | "|" | "<<" | ">>u")
            }
            SemanticExpressionKind::Unary { operator, .. } => {
                matches!(
                    operator.as_ref(),
                    "cast" | "truncate" | "int_convert" | "uint_convert"
                )
            }
            _ => false,
        };
        if matches {
            Folder { definitions }.simplify(expression, Self::root_demand(&expression.ty), 0)
        } else {
            expression.clone()
        }
    }

    fn root_demand(ty: &TypeConstraint) -> u64 {
        match Self::width(ty) {
            Some(width) if width >= 8 => Self::low(width),
            _ => u64::MAX,
        }
    }

    fn shift_amount(expression: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::Binary { right, .. } = &expression.kind else {
            return None;
        };
        SemanticConstants::try_int64(right)
            .filter(|amount| *amount > 0 && *amount < 64)
            .map(|amount| amount as i32)
    }

    /// bfi 的插入段：起始位、寄存器宽度、宽度是否由结果类型定下、段上的位。
    fn inserted_field(expression: &SemanticExpression) -> Option<(i32, i32, bool, u64)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.bfi" || arguments.len() != 4 {
            return None;
        }
        let lsb = SemanticConstants::try_int64(&arguments[2])?;
        let bits = SemanticConstants::try_int64(&arguments[3])?;
        if lsb < 0 || bits < 1 || lsb + bits > 64 {
            return None;
        }
        let register = if lsb + bits > 32 {
            64
        } else if matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. }) {
            64
        } else {
            32
        };
        let known = lsb + bits > 32
            || matches!(
                &expression.ty,
                TypeConstraint::Integer { width: 32 | 64, .. }
            );
        Some((
            lsb as i32,
            register,
            known,
            Self::low(bits as i32) << lsb as u32,
        ))
    }

    fn low(bits: i32) -> u64 {
        if bits >= 64 {
            u64::MAX
        } else if bits <= 0 {
            0
        } else {
            (1u64 << bits) - 1
        }
    }

    /// 值是几位的整数；不是普通整数（枚举、结构体、引用）为空。
    fn width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } => Some(*width),
            TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" => {
                match ty.name.as_ref() {
                    "Byte" | "SByte" => Some(8),
                    "Int16" | "UInt16" | "Char" => Some(16),
                    "Int32" | "UInt32" => Some(32),
                    "Int64" | "UInt64" => Some(64),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn is_unsigned_narrow(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer {
                width,
                signedness: Signedness::Unsigned,
                ..
            } if *width >= 8 && *width < 64 => Some(*width),
            TypeConstraint::Integer {
                width,
                is_character: true,
                ..
            } if *width >= 8 && *width < 64 => Some(*width),
            TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" => {
                match ty.name.as_ref() {
                    "Byte" => Some(8),
                    "UInt16" | "Char" => Some(16),
                    "UInt32" => Some(32),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

/// 一次化简：带着只赋值一次的局部的定义（可以为空）。
struct Folder<'a> {
    definitions: Option<&'a IndexMap<i32, Arc<SemanticExpression>>>,
}

impl Folder<'_> {
    fn simplify(
        &self,
        expression: &Arc<SemanticExpression>,
        demanded: u64,
        depth: i32,
    ) -> Arc<SemanticExpression> {
        if depth > MAXIMUM_DEPTH {
            return expression.clone();
        }
        match &expression.kind {
            SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "&" => {
                self.simplify_mask(expression, demanded, depth)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "|" | "^") => {
                let left_s = self.simplify(left, demanded, depth + 1);
                let right_s = self.simplify(right, demanded, depth + 1);
                if demanded & !self.known_zero(&right_s, 0) == 0
                    && let Some(left_width) = IntegerBitsFolding::width(&left_s.ty)
                    && (left_width >= IntegerBitsFolding::width(&expression.ty).unwrap_or(64)
                        || demanded & !IntegerBitsFolding::low(left_width) == 0)
                {
                    return left_s;
                }
                if demanded & !self.known_zero(&left_s, 0) == 0
                    && let Some(right_width) = IntegerBitsFolding::width(&right_s.ty)
                    && (right_width >= IntegerBitsFolding::width(&expression.ty).unwrap_or(64)
                        || demanded & !IntegerBitsFolding::low(right_width) == 0)
                {
                    return right_s;
                }
                if Arc::ptr_eq(&left_s, left) && Arc::ptr_eq(&right_s, right) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: left_s,
                            right: right_s,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Binary { operator, left, .. }
                if operator.as_ref() == "<<"
                    && IntegerBitsFolding::shift_amount(expression).is_some() =>
            {
                let amount = IntegerBitsFolding::shift_amount(expression).unwrap_or(0);
                let left_s = self.simplify(left, demanded >> amount as u32, depth + 1);
                // 窄操作数的左移在 C# 里按它自己的宽度算，移出去的位就没了：操作数要和这一层一样宽。
                let unchanged = Arc::ptr_eq(&left_s, left)
                    || (IntegerBitsFolding::width(&left_s.ty).unwrap_or(0)
                        < IntegerBitsFolding::width(&expression.ty).unwrap_or(0)
                        && IntegerBitsFolding::width(&left.ty).unwrap_or(0)
                            >= IntegerBitsFolding::width(&expression.ty).unwrap_or(0));
                if unchanged {
                    expression.clone()
                } else {
                    Self::with_left(expression, left_s)
                }
            }
            SemanticExpressionKind::Binary { operator, left, .. }
                if operator.as_ref() == ">>u"
                    && IntegerBitsFolding::shift_amount(expression).is_some() =>
            {
                let amount = IntegerBitsFolding::shift_amount(expression).unwrap_or(0);
                let left_s = self.simplify(left, demanded << amount as u32, depth + 1);
                self.unshifted(&left_s, expression, amount, demanded)
                    .unwrap_or_else(|| {
                        if Arc::ptr_eq(&left_s, left) {
                            expression.clone()
                        } else {
                            Self::with_left(expression, left_s)
                        }
                    })
            }
            // 算术右移用不到被符号位填上的高 k 位时，和逻辑右移一样只要 x 的第 k 位往上。
            SemanticExpressionKind::Binary { operator, left, .. }
                if operator.as_ref() == ">>"
                    && IntegerBitsFolding::shift_amount(expression).is_some()
                    && IntegerBitsFolding::width(&expression.ty).is_some_and(|w| {
                        let amount = IntegerBitsFolding::shift_amount(expression).unwrap_or(0);
                        amount < w && demanded & !IntegerBitsFolding::low(w - amount) == 0
                    }) =>
            {
                let amount = IntegerBitsFolding::shift_amount(expression).unwrap_or(0);
                let left_s = self.simplify(left, demanded << amount as u32, depth + 1);
                self.unshifted(&left_s, expression, amount, demanded)
                    .unwrap_or_else(|| {
                        if Arc::ptr_eq(&left_s, left) {
                            expression.clone()
                        } else {
                            Self::with_left(expression, left_s)
                        }
                    })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.bfi"
                && arguments.len() == 4
                && IntegerBitsFolding::inserted_field(expression).is_some_and(
                    |(_, register, _, _)| demanded & !IntegerBitsFolding::low(register) == 0,
                ) =>
            {
                let (lsb, register, _, field) =
                    IntegerBitsFolding::inserted_field(expression).unwrap_or((0, 0, false, 0));
                let (destination, source) = (arguments[0].clone(), arguments[1].clone());
                if demanded & field == 0
                    && IntegerBitsFolding::width(&destination.ty)
                        .is_none_or(|destination_width| destination_width <= register)
                {
                    return self.simplify(&Arc::new(destination), demanded, depth + 1);
                }
                if demanded & !field == 0
                    && IntegerBitsFolding::width(&source.ty)
                        .is_some_and(|source_width| source_width <= register)
                {
                    let value = self.simplify(&Arc::new(source), demanded >> lsb as u32, depth + 1);
                    if lsb == 0 {
                        return value;
                    }
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from("<<"),
                            left: value,
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(lsb as i64),
                                    written_to_register: false,
                                },
                                ty: TypeConstraint::Integer {
                                    width: 32,
                                    signedness: Signedness::Signed,
                                    evidence: expression.evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence: expression.evidence.clone(),
                            }),
                        },
                        ty: TypeConstraint::Integer {
                            width: register,
                            signedness: Signedness::Signed,
                            evidence: expression.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: expression.evidence.clone(),
                    });
                }
                expression.clone()
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast" | "truncate" | "int_convert" | "uint_convert"
                ) && IntegerBitsFolding::width(&expression.ty).is_some_and(|w| w >= 8)
                    && self.width_of(operand, 0).is_some() =>
            {
                let width = IntegerBitsFolding::width(&expression.ty).unwrap_or(0);
                let mask = demanded & IntegerBitsFolding::low(width);
                if mask & !self.known_zero(operand, 0) == 0
                    && matches!(&expression.ty, TypeConstraint::Integer { .. })
                    && self.is_pure(operand, 0)
                {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(0),
                            written_to_register: false,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
                let operand_s = self.simplify(operand, mask, depth + 1);
                if Arc::ptr_eq(&operand_s, operand) {
                    return expression.clone();
                }
                // 窄转换里的操作数已收成同宽同号值：无需再套 cast。
                if IntegerBitsFolding::width(&operand_s.ty) == Some(width)
                    && let (
                        TypeConstraint::Integer {
                            signedness: op_signedness,
                            is_character: op_char,
                            ..
                        },
                        TypeConstraint::Integer {
                            signedness: tgt_signedness,
                            is_character: tgt_char,
                            ..
                        },
                    ) = (&operand_s.ty, &expression.ty)
                    && op_signedness == tgt_signedness
                    && op_char == tgt_char
                {
                    return operand_s;
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: operand_s,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Local { id, .. }
                if demanded != u64::MAX
                    && self.definitions.and_then(|d| d.get(id)).is_some_and(|def| {
                        Self::is_bitwise_pack_definition(def) && self.is_pure(def, 0)
                    }) =>
            {
                let definition = self
                    .definitions
                    .and_then(|d| d.get(id))
                    .cloned()
                    .unwrap_or_else(|| expression.clone());
                if demanded & !self.known_zero(&definition, 0) == 0
                    && matches!(&expression.ty, TypeConstraint::Integer { .. })
                {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(0),
                            written_to_register: false,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
                let simplified = self.simplify(&definition, demanded, depth + 1);
                if !Self::is_bitwise_pack_definition(&simplified) {
                    simplified
                } else {
                    expression.clone()
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                let yes = self.simplify(&Arc::new(arguments[1].clone()), demanded, depth + 1);
                let no = self.simplify(&Arc::new(arguments[2].clone()), demanded, depth + 1);
                // C# 用引用相等判未变；Rust 里子表达式每次都是新建 Arc，按结构相等判。
                if *yes == arguments[1] && *no == arguments[2] {
                    expression.clone()
                } else {
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: args, ..
                    } = &mut kind
                    {
                        let mut new_args = args.to_vec();
                        new_args[1] = (*yes).clone();
                        new_args[2] = (*no).clone();
                        *args = Arc::from(new_args);
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            _ => expression.clone(),
        }
    }

    fn simplify_mask(
        &self,
        masked: &Arc<SemanticExpression>,
        demanded: u64,
        depth: i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary { left, right, .. } = &masked.kind else {
            return masked.clone();
        };
        let (value, constant, value_on_left) =
            if let Some(right_bits) = SemanticConstants::try_int64(right) {
                (Some(left.clone()), right_bits, true)
            } else if let Some(left_bits) = SemanticConstants::try_int64(left) {
                (Some(right.clone()), left_bits, false)
            } else {
                (None, 0, false)
            };
        let Some(value) = value else {
            let left_s = self.simplify(left, demanded, depth + 1);
            let right_s = self.simplify(right, demanded, depth + 1);
            if Arc::ptr_eq(&left_s, left) && Arc::ptr_eq(&right_s, right) {
                return masked.clone();
            }
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("&"),
                    left: left_s,
                    right: right_s,
                },
                ty: masked.ty.clone(),
                evidence: masked.evidence.clone(),
            });
        };

        let bits = constant as u64;
        let inner = self.simplify(&value, demanded & bits, depth + 1);
        let cleared = !bits;
        if cleared & demanded & !self.known_zero(&inner, 0) == 0
            && IntegerBitsFolding::width(&inner.ty).is_some_and(|width| {
                width >= 8
                    && (width >= IntegerBitsFolding::width(&masked.ty).unwrap_or(64)
                        || demanded & !IntegerBitsFolding::low(width) == 0
                        || cleared & !self.known_zero(&inner, 0) == 0)
            })
        {
            return inner;
        }
        if Arc::ptr_eq(&inner, &value) {
            return masked.clone();
        }
        let mut kind = masked.kind.clone();
        if let SemanticExpressionKind::Binary { left, right, .. } = &mut kind {
            if value_on_left {
                *left = inner;
            } else {
                *right = inner;
            }
        }
        Arc::new(SemanticExpression {
            kind,
            ty: masked.ty.clone(),
            evidence: masked.evidence.clone(),
        })
    }

    fn with_left(
        expression: &Arc<SemanticExpression>,
        left: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let mut kind = expression.kind.clone();
        if let SemanticExpressionKind::Binary { left: l, .. } = &mut kind {
            *l = left;
        }
        Arc::new(SemanticExpression {
            kind,
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    /// 64 位寄存器视图上已知为 0 的位。
    fn known_zero(&self, expression: &Arc<SemanticExpression>, depth: i32) -> u64 {
        if depth > MAXIMUM_DEPTH {
            return 0;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => SemanticConstants::try_int64(expression)
                .map(|c| !(c as u64))
                .unwrap_or(0),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&" => {
                self.known_zero(left, depth + 1) | self.known_zero(right, depth + 1)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "|" | "^") => {
                self.known_zero(left, depth + 1) & self.known_zero(right, depth + 1)
            }
            SemanticExpressionKind::Binary { operator, .. }
                if operator.as_ref() == "<<"
                    && IntegerBitsFolding::shift_amount(expression).is_some() =>
            {
                let amount = IntegerBitsFolding::shift_amount(expression).unwrap_or(0);
                let left = match &expression.kind {
                    SemanticExpressionKind::Binary { left, .. } => left.clone(),
                    _ => unreachable!(),
                };
                (self.known_zero(&left, depth + 1) << amount as u32)
                    | IntegerBitsFolding::low(amount)
            }
            SemanticExpressionKind::Binary { operator, .. }
                if operator.as_ref() == ">>u"
                    && IntegerBitsFolding::shift_amount(expression).is_some() =>
            {
                let amount = IntegerBitsFolding::shift_amount(expression).unwrap_or(0);
                let left = match &expression.kind {
                    SemanticExpressionKind::Binary { left, .. } => left.clone(),
                    _ => unreachable!(),
                };
                (self.known_zero(&left, depth + 1) >> amount as u32) | !(u64::MAX >> amount as u32)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                self.known_zero(&Arc::new(arguments[1].clone()), depth + 1)
                    & self.known_zero(&Arc::new(arguments[2].clone()), depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name: _, arguments, ..
            } if arguments.len() == 4
                && IntegerBitsFolding::inserted_field(expression).is_some() =>
            {
                let (lsb, register, known, field) =
                    IntegerBitsFolding::inserted_field(expression).unwrap_or((0, 0, false, 0));
                (self.known_zero(&Arc::new(arguments[0].clone()), depth + 1) & !field)
                    | ((self.known_zero(&Arc::new(arguments[1].clone()), depth + 1) << lsb as u32)
                        & field)
                    | if known {
                        !IntegerBitsFolding::low(register)
                    } else {
                        0
                    }
            }
            SemanticExpressionKind::Local { id, .. }
                if self.definitions.and_then(|d| d.get(id)).is_some() =>
            {
                let definition = self
                    .definitions
                    .and_then(|d| d.get(id))
                    .cloned()
                    .unwrap_or_else(|| expression.clone());
                let mut zero = IntegerBitsFolding::is_unsigned_narrow(&expression.ty)
                    .map(|w| !IntegerBitsFolding::low(w))
                    .unwrap_or(0);
                if let Some(defined_width) = IntegerBitsFolding::is_unsigned_narrow(&definition.ty)
                {
                    zero |= !IntegerBitsFolding::low(defined_width);
                }
                let definition_is_bitwise = match &definition.kind {
                    SemanticExpressionKind::Binary { operator, .. } => {
                        matches!(operator.as_ref(), "&" | "|" | "^" | "<<" | ">>u")
                    }
                    SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Unary { .. } => true,
                    _ => false,
                };
                if definition_is_bitwise {
                    zero |= self.known_zero(&definition, depth + 1);
                }
                zero
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast" | "zero_extend" | "uint_convert" | "truncate" | "int_convert"
                ) =>
            {
                let mut zero = IntegerBitsFolding::is_unsigned_narrow(&expression.ty)
                    .map(|w| !IntegerBitsFolding::low(w))
                    .unwrap_or(0);
                let to_width = IntegerBitsFolding::width(&expression.ty);
                let from_width = IntegerBitsFolding::width(&operand.ty);
                if let (Some(to_w), Some(from_w)) = (to_width, from_width)
                    && to_w <= from_w
                {
                    zero |= self.known_zero(operand, depth + 1) & IntegerBitsFolding::low(to_w);
                } else if matches!(operator.as_ref(), "zero_extend" | "uint_convert")
                    || (operator.as_ref() == "cast"
                        && IntegerBitsFolding::is_unsigned_narrow(&operand.ty).is_some())
                {
                    zero |= self.known_zero(operand, depth + 1);
                }
                zero
            }
            SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Unary { .. } => {
                IntegerBitsFolding::is_unsigned_narrow(&expression.ty)
                    .map(|w| !IntegerBitsFolding::low(w))
                    .unwrap_or(0)
            }
            _ => 0,
        }
    }

    fn unshifted(
        &self,
        left: &Arc<SemanticExpression>,
        shift: &Arc<SemanticExpression>,
        amount: i32,
        demanded: u64,
    ) -> Option<Arc<SemanticExpression>> {
        let current = self.peel_for_unshift(left);
        let SemanticExpressionKind::Binary {
            operator,
            left: pair_left,
            ..
        } = &current.kind
        else {
            return None;
        };
        if operator.as_ref() != "<<" || IntegerBitsFolding::shift_amount(&current) != Some(amount) {
            return None;
        }
        let width = self.width_of(shift, 0)?;
        if self.width_of(&current, 0) != Some(width)
            || amount >= width
            || demanded & !IntegerBitsFolding::low(width - amount) != 0
        {
            return None;
        }
        let mut inner = pair_left.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &inner.kind {
            if !matches!(
                operator.as_ref(),
                "cast" | "zero_extend" | "uint_convert" | "int_convert"
            ) {
                break;
            }
            let Some(u_width) = self.width_of(operand, 0) else {
                break;
            };
            if u_width > width || demanded & !IntegerBitsFolding::low(u_width) != 0 {
                break;
            }
            inner = operand.clone();
        }
        self.width_of(&inner, 0)
            .filter(|inner_width| *inner_width <= width)
            .map(|_| inner)
    }

    fn width_of(&self, expression: &Arc<SemanticExpression>, depth: i32) -> Option<i32> {
        if depth > 6 {
            return None;
        }
        if let Some(direct) = IntegerBitsFolding::width(&expression.ty) {
            return Some(direct);
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => self
                .definitions
                .and_then(|d| d.get(id))
                .and_then(|def| self.width_of(def, depth + 1)),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), ">>" | ">>u" | "<<" | "&" | "|" | "^") => self
                .width_of(left, depth + 1)
                .or_else(|| self.width_of(right, depth + 1)),
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast"
                        | "zero_extend"
                        | "sign_extend"
                        | "int_convert"
                        | "uint_convert"
                        | "truncate"
                ) =>
            {
                self.width_of(operand, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "arm64.bfi" =>
            {
                IntegerBitsFolding::inserted_field(expression).map(|(_, register, _, _)| register)
            }
            _ => None,
        }
    }

    fn peel_for_unshift(&self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _step in 0..6 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(def) = self.definitions.and_then(|d| d.get(id)).cloned()
                && self.is_pure(&def, 0)
            {
                current = def;
                continue;
            }
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && matches!(
                    operator.as_ref(),
                    "cast" | "zero_extend" | "sign_extend" | "int_convert" | "uint_convert"
                )
                && IntegerBitsFolding::width(&current.ty) == IntegerBitsFolding::width(&operand.ty)
                && IntegerBitsFolding::width(&current.ty).is_some()
            {
                current = operand.clone();
                continue;
            }
            break;
        }
        current
    }

    fn is_bitwise_pack_definition(expression: &Arc<SemanticExpression>) -> bool {
        let mut current = expression.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if !matches!(
                operator.as_ref(),
                "cast"
                    | "zero_extend"
                    | "sign_extend"
                    | "int_convert"
                    | "uint_convert"
                    | "truncate"
            ) {
                break;
            }
            current = operand.clone();
        }
        match &current.kind {
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "&" | "|" | "^" | "<<" | ">>u" | ">>")
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref() == "arm64.bfi",
            _ => false,
        }
    }

    fn is_pure(&self, expression: &Arc<SemanticExpression>, depth: i32) -> bool {
        if depth > MAXIMUM_DEPTH {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Unary { operand, .. } => self.is_pure(operand, depth + 1),
            SemanticExpressionKind::Binary { left, right, .. } => {
                self.is_pure(left, depth + 1) && self.is_pure(right, depth + 1)
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                receiver.as_ref().is_none_or(|r| self.is_pure(r, depth + 1))
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                method,
                display_name,
                ..
            } if arguments.is_empty()
                && matches!(
                    method
                        .as_ref()
                        .map(|m| m.name.as_ref())
                        .unwrap_or(display_name.as_ref()),
                    "get_Length" | "get_Count"
                ) =>
            {
                receiver.as_ref().is_none_or(|r| self.is_pure(r, depth + 1))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "load.register_lane" | "load.compound_part" | "arm64.bfi"
            ) =>
            {
                arguments
                    .iter()
                    .all(|arg| self.is_pure(&Arc::new(arg.clone()), depth + 1))
            }
            _ => false,
        }
    }
}
