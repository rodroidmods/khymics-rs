//! Port of `Khymics.Decompiler/Semantics/Analyst/AddressForm.cs`.
//!
//! 一个地址的线性形：Σ 系数 × 原子 + 常数。
//! 原子是不再往下拆的值：局部、形参、字段读、调用结果，以及入口 `sp`（`FRAME_ATOM`）。
//! 只沿纯地址运算（加减、左移常数、乘常数、符号扩展）展开定义；读内存、调用、φ 都停下当原子。
//! 两个地址的线性形逐项相等，就是同一个地址——这是 AArch64 地址运算本身的代数，不认任何访问形状。
//!
//! NOTE(port): `FramePointerAddressFolding.TryFrameOffset` 已由 F2 文件落地，
//! `try_frame_offset` 直接委托权威实现；`SemanticConstants.TryInt64` 在本文件仍以
//! 本地等价实现承担；`atom_key` 的兜底走 `Debug` 转储（`SemanticDump` 已落地，
//! lead 接线时替换；结构确定，只影响非平凡原子键的拼法）。

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_core::model::safe_numerics;

use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_constants::SemanticConstants;

/// 单赋值局部定义表：局部号 → 定义式。C# `SemanticDefinitions.Collect` 的产物
/// 在 Wave 0 落地前由调用方传入等价表。
pub type DefinitionMap = IndexMap<i32, Arc<SemanticExpression>>;

fn try_int64(expression: &SemanticExpression) -> Option<i64> {
    super::semantic_constants::SemanticConstants::try_int64(expression)
}

/// F2 约定签名 `FramePointerAddressFolding.try_frame_offset(expr, definitions) -> Option<i64>`
/// 已由 `frame_pointer_address_folding.rs` 落地（lead 接线，2026-12-13）；
/// 此处直接委托权威实现（C# `TryFrameOffset`，含 OriginScope 精确位移）。
fn try_frame_offset(
    expression: &Arc<SemanticExpression>,
    definitions: &DefinitionMap,
) -> Option<i64> {
    super::frame_pointer_address_folding::FramePointerAddressFolding::try_frame_offset(
        expression,
        definitions,
    )
}

/// 一个地址的线性形：Σ 系数 × 原子 + 常数。
#[derive(Clone, Debug)]
pub struct AddressForm {
    /// 原子键 → 系数（有序、系数为 0 的项不出现）。对应 C# `ImmutableSortedDictionary`。
    pub terms: std::sync::Arc<BTreeMap<String, i64>>,
    pub constant: i64,
    /// 原子键 → 它代表的 IR 值（取第一次见到的那颗）。
    pub atoms: Arc<BTreeMap<String, Arc<SemanticExpression>>>,
}

impl AddressForm {
    pub const FRAME_ATOM: &'static str = "SP0";

    /// 递归深度的保险（不是语义上的截断）。以前是 24：FGS 体里每开一块 alloca 是两层减法（`p - n - n`），六七个类型形参的方法
    /// 地址链就超过 24 层，算到一半停在中间某个局部上，认不出那是栈地址。单赋值局部的定义不成环，按局部记忆化之后链有多长都只展开一次。
    const MAX_DEPTH: i32 = 512;

    fn new(
        terms: BTreeMap<String, i64>,
        constant: i64,
        atoms: BTreeMap<String, Arc<SemanticExpression>>,
    ) -> Self {
        Self {
            terms: Arc::new(terms),
            constant,
            atoms: Arc::new(atoms),
        }
    }

    pub fn zero() -> Self {
        Self::new(BTreeMap::new(), 0, BTreeMap::new())
    }

    pub fn const_value(value: i64) -> Self {
        Self::new(BTreeMap::new(), value, BTreeMap::new())
    }

    pub fn atom(key: impl Into<String>, value: Arc<SemanticExpression>) -> Self {
        let key = key.into();
        let mut terms = BTreeMap::new();
        terms.insert(key.clone(), 1i64);
        let mut atoms = BTreeMap::new();
        atoms.insert(key, value);
        Self::new(terms, 0, atoms)
    }

    pub fn is_frame(&self) -> bool {
        self.terms.len() == 1 && self.terms.get(Self::FRAME_ATOM).copied() == Some(1)
    }

    pub fn is_constant(&self) -> bool {
        self.terms.is_empty()
    }

    /// 只有一个系数为 1 的原子（基址）加常数位移。
    pub fn try_single_base(&self) -> Option<(String, Arc<SemanticExpression>, i64)> {
        if self.terms.len() != 1 {
            return None;
        }
        let (key, scale) = self.terms.iter().next()?;
        if *scale != 1 {
            return None;
        }
        let value = self.atoms.get(key)?.clone();
        Some((key.clone(), value, self.constant))
    }

    pub fn plus(&self, other: &AddressForm) -> AddressForm {
        let mut terms: BTreeMap<String, i64> = (*self.terms).clone();
        let mut atoms: BTreeMap<String, Arc<SemanticExpression>> = (*self.atoms).clone();
        for (key, scale) in other.terms.iter() {
            let next = terms.get(key).copied().unwrap_or(0).wrapping_add(*scale);
            if next == 0 {
                terms.remove(key);
            } else {
                terms.insert(key.clone(), next);
            }
            if !atoms.contains_key(key) {
                if let Some(value) = other.atoms.get(key) {
                    atoms.insert(key.clone(), value.clone());
                }
            }
        }
        AddressForm::new(terms, self.constant.wrapping_add(other.constant), atoms)
    }

    pub fn times(&self, factor: i64) -> AddressForm {
        if factor == 0 {
            return AddressForm::zero();
        }
        let mut terms: BTreeMap<String, i64> = BTreeMap::new();
        for (key, scale) in self.terms.iter() {
            // C# `unchecked(Terms[key] * factor)`：系数 0 的项在 C# 里保留（Times 不剔零）。
            terms.insert(key.clone(), scale.wrapping_mul(factor));
        }
        AddressForm::new(
            terms,
            self.constant.wrapping_mul(factor),
            (*self.atoms).clone(),
        )
    }

    pub fn minus(&self, other: &AddressForm) -> AddressForm {
        self.plus(&other.times(-1))
    }

    pub fn offset(&self, delta: i64) -> AddressForm {
        AddressForm::new(
            (*self.terms).clone(),
            self.constant.wrapping_add(delta),
            (*self.atoms).clone(),
        )
    }

    pub fn same_as(&self, other: &AddressForm) -> bool {
        self.constant == other.constant
            && self.terms.len() == other.terms.len()
            && self
                .terms
                .iter()
                .all(|(key, scale)| other.terms.get(key) == Some(scale))
    }

    /// 两个地址的差是常数时给出差（this − other）。
    pub fn try_distance(&self, other: &AddressForm) -> Option<i64> {
        let difference = self.minus(other);
        if difference.is_constant() {
            Some(difference.constant)
        } else {
            None
        }
    }

    /// 把一颗表达式化成线性形。`definitions` 是单赋值局部的定义。
    pub fn of(expression: &Arc<SemanticExpression>, definitions: &DefinitionMap) -> AddressForm {
        let pointer_size = if khymics_frontend::disasm::call_abi::is_arm32() {
            4
        } else {
            8
        };
        Self::of_with_pointer_size(expression, definitions, pointer_size)
    }

    pub fn of_with_pointer_size(
        expression: &Arc<SemanticExpression>,
        definitions: &DefinitionMap,
        pointer_size: i32,
    ) -> AddressForm {
        let mut expanded: IndexMap<i32, AddressForm> = IndexMap::new();
        Self::of_core(
            expression,
            definitions,
            &mut HashSet::new(),
            &mut expanded,
            0,
            pointer_size,
        )
    }

    /// 同上，调用方自带按局部记的记忆表：在同一张定义表上问很多个地址时，每条定义链只展开一次。
    pub fn of_with_memo(
        expression: &Arc<SemanticExpression>,
        definitions: &DefinitionMap,
        expanded: &mut IndexMap<i32, AddressForm>,
    ) -> AddressForm {
        let pointer_size = if khymics_frontend::disasm::call_abi::is_arm32() {
            4
        } else {
            8
        };
        Self::of_with_memo_with_pointer_size(expression, definitions, expanded, pointer_size)
    }

    pub fn of_with_memo_with_pointer_size(
        expression: &Arc<SemanticExpression>,
        definitions: &DefinitionMap,
        expanded: &mut IndexMap<i32, AddressForm>,
        pointer_size: i32,
    ) -> AddressForm {
        Self::of_core(
            expression,
            definitions,
            &mut HashSet::new(),
            expanded,
            0,
            pointer_size,
        )
    }

    fn of_core(
        expression: &Arc<SemanticExpression>,
        definitions: &DefinitionMap,
        expanding: &mut HashSet<i32>,
        expanded: &mut IndexMap<i32, AddressForm>,
        depth: i32,
        pointer_size: i32,
    ) -> AddressForm {
        if depth > Self::MAX_DEPTH {
            return AddressForm::atom(Self::atom_key(expression), expression.clone());
        }

        if let Some(lost) = FramePointerAddressFolding::try_lost_stack_pointer(expression) {
            return AddressForm::atom(Self::FRAME_ATOM, expression.clone()).offset(lost);
        }

        if let Some(constant) = SemanticConstants::try_constant_int64(expression) {
            return AddressForm::const_value(constant);
        }

        if let Some(frame) = try_frame_offset(expression, definitions) {
            return AddressForm::atom(Self::FRAME_ATOM, expression.clone()).offset(frame);
        }

        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(form) = expanded.get(id) {
                    return form.clone();
                }
                if let Some(defined) = definitions.get(id)
                    && Self::is_address_arithmetic(defined, pointer_size)
                    && expanding.insert(*id)
                {
                    let defined = defined.clone();
                    let result =
                        Self::of_core(&defined, definitions, expanding, expanded, depth + 1, pointer_size);
                    expanding.remove(id);
                    expanded.insert(*id, result.clone());
                    return result;
                }
                AddressForm::atom(Self::atom_key(expression), expression.clone())
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" || operator.as_ref() == "add" => {
                let left_form = Self::of_core(left, definitions, expanding, expanded, depth + 1, pointer_size);
                let right_form = Self::of_core(right, definitions, expanding, expanded, depth + 1, pointer_size);
                left_form.plus(&right_form)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" || operator.as_ref() == "sub" => {
                let left_form = Self::of_core(left, definitions, expanding, expanded, depth + 1, pointer_size);
                let right_form = Self::of_core(right, definitions, expanding, expanded, depth + 1, pointer_size);
                left_form.minus(&right_form)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<" => match try_int64(right) {
                Some(amount) if (0..62).contains(&amount) => {
                    Self::of_core(left, definitions, expanding, expanded, depth + 1, pointer_size)
                        .times(1i64 << amount)
                }
                _ => AddressForm::atom(Self::atom_key(expression), expression.clone()),
            },
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*" => {
                if let Some(right_const) = try_int64(right) {
                    Self::of_core(left, definitions, expanding, expanded, depth + 1, pointer_size)
                        .times(right_const)
                } else if let Some(left_const) = try_int64(left) {
                    Self::of_core(right, definitions, expanding, expanded, depth + 1, pointer_size)
                        .times(left_const)
                } else {
                    AddressForm::atom(Self::atom_key(expression), expression.clone())
                }
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                Self::of_core(operand, definitions, expanding, expanded, depth + 1, pointer_size).times(-1)
            }
            // 下标进地址前的 sxtw / zero_extend / 不改值宽度的整/指针 cast：只剥离保值转换，绝不剥离 truncate 或浮点<->整数转换。
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "sign_extend" | "zero_extend")
                    && !matches!(operand.ty, TypeConstraint::Float { .. })
                    && matches!(
                        expression.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Unknown { .. }
                            | TypeConstraint::NativePointer { .. }
                    ) =>
            {
                Self::of_core(operand, definitions, expanding, expanded, depth + 1, pointer_size)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "cast"
                    && !matches!(operand.ty, TypeConstraint::Float { .. })
                    && matches!(
                        expression.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Unknown { .. }
                            | TypeConstraint::NativePointer { .. }
                            | TypeConstraint::ManagedReference { .. }
                            | TypeConstraint::ManagedByRef { .. }
                    )
                    && !Self::is_narrowing_cast(&operand.ty, &expression.ty, pointer_size) =>
            {
                Self::of_core(operand, definitions, expanding, expanded, depth + 1, pointer_size)
            }
            // 只化简访存后的基址寄存器。预变址和后变址的实际访存位置由各自的 load/store 保留。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if let Some((basis, delta)) = Self::try_writeback(name, arguments) =>
            {
                Self::of_core(&basis, definitions, expanding, expanded, depth + 1, pointer_size)
                    .offset(delta)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                let left_form = Self::of_core(
                    &Arc::new(arguments[0].clone()),
                    definitions,
                    expanding,
                    expanded,
                    depth + 1,
                    pointer_size,
                );
                let right_form = Self::of_core(
                    &Arc::new(arguments[1].clone()),
                    definitions,
                    expanding,
                    expanded,
                    depth + 1,
                    pointer_size,
                );
                left_form.plus(&right_form)
            }
            // sbfiz x, #k, #w（w ≥ 32）：x 的低 w 位符号扩展再左移 k，就是下标进地址前的 sxtw + lsl，与上面同一条约定。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.sbfiz" && arguments.len() == 3 => {
                let shift = try_int64(&arguments[1]);
                let bits = try_int64(&arguments[2]);
                match (shift, bits) {
                    (Some(shift), Some(bits)) if (0..62).contains(&shift) && bits >= 32 => {
                        Self::of_core(
                            &Arc::new(arguments[0].clone()),
                            definitions,
                            expanding,
                            expanded,
                            depth + 1,
                            pointer_size,
                        )
                        .times(1i64 << shift)
                    }
                    _ => AddressForm::atom(Self::atom_key(expression), expression.clone()),
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.subtract" | "arm64.sub") && arguments.len() == 2 => {
                let left_form = Self::of_core(
                    &Arc::new(arguments[0].clone()),
                    definitions,
                    expanding,
                    expanded,
                    depth + 1,
                    pointer_size,
                );
                let right_form = Self::of_core(
                    &Arc::new(arguments[1].clone()),
                    definitions,
                    expanding,
                    expanded,
                    depth + 1,
                    pointer_size,
                );
                left_form.minus(&right_form)
            }
            _ => AddressForm::atom(Self::atom_key(expression), expression.clone()),
        }
    }

    fn try_writeback(
        name: &str,
        arguments: &[SemanticExpression],
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        if !matches!(
            name,
            "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
        ) || arguments.len() != 2
        {
            return None;
        }
        let delta = SemanticConstants::try_constant_int64(&arguments[1])?;
        Some((Arc::new(arguments[0].clone()), delta))
    }

    fn is_narrowing_cast(from: &TypeConstraint, to: &TypeConstraint, pointer_size: i32) -> bool {
        let from_width = Self::width_of(from, pointer_size);
        let to_width = Self::width_of(to, pointer_size);
        from_width > 0 && to_width > 0 && to_width < from_width
    }

    fn width_of(ty: &TypeConstraint, pointer_size: i32) -> i32 {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => 1,
            TypeConstraint::Integer { width, .. } => (*width / 8).max(1),
            TypeConstraint::Float { width, .. } => width / 8,
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => (*width / 8).max(1),
                _ => 0,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => pointer_size,
            _ => 0,
        }
    }

    fn is_address_arithmetic(expression: &SemanticExpression, pointer_size: i32) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "+" | "add" | "-" | "sub" | "<<" | "*")
            }
            SemanticExpressionKind::Unary { operator, operand } => match operator.as_ref() {
                "-" | "sign_extend" | "zero_extend" => {
                    !matches!(operand.ty, TypeConstraint::Float { .. })
                }
                "cast" => {
                    !matches!(operand.ty, TypeConstraint::Float { .. })
                        && matches!(
                            expression.ty,
                            TypeConstraint::Integer { .. }
                                | TypeConstraint::Unknown { .. }
                                | TypeConstraint::NativePointer { .. }
                                | TypeConstraint::ManagedReference { .. }
                                | TypeConstraint::ManagedByRef { .. }
                        )
                        && !Self::is_narrowing_cast(&operand.ty, &expression.ty, pointer_size)
                }
                _ => false,
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub" | "arm64.sbfiz"
                ) || Self::try_writeback(name, arguments).is_some()
            }
            SemanticExpressionKind::Unknown { reason, .. } => reason.contains("sp#0"),
            _ => false,
        }
    }

    /// 原子的规范键：局部按编号、形参按下标、字段按字段键加接收者的键；别的退回去掉类型注记的转储。
    /// 同一颗值从两条路走到这里（题面里的 IR 与模型写的提案）得到同一个键。
    pub fn atom_key(expression: &SemanticExpression) -> String {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => format!("v{}", id),
            SemanticExpressionKind::Parameter { index: -1, .. } => "this".to_string(),
            SemanticExpressionKind::Parameter { index, .. } => format!("arg{}", index),
            SemanticExpressionKind::Field {
                key,
                is_static: true,
                ..
            } => {
                format!("{}::{}", key.declaring_type.full_name(), key.name)
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } => {
                format!(
                    "({}).{}::{}",
                    Self::atom_key(receiver),
                    key.declaring_type.full_name(),
                    key.name
                )
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let trailing = second
                    .as_ref()
                    .map(|trailing| Self::atom_key(trailing))
                    .unwrap_or_default();
                if second.is_some() {
                    format!(
                        "({})[{},{}]",
                        Self::atom_key(array),
                        Self::atom_key(index),
                        trailing
                    )
                } else {
                    format!("({})[{}]", Self::atom_key(array), Self::atom_key(index))
                }
            }
            SemanticExpressionKind::Constant { value, .. } => format!("#{:?}", value),
            // NOTE(port): C# 走 `SemanticDump.Expression`（未移植）；Debug 转储结构确定。
            _ => format!("{{{:?}}}", expression.kind),
        }
    }
}

impl std::fmt::Display for AddressForm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut text = String::new();
        for (key, scale) in self.terms.iter() {
            if !text.is_empty() {
                text.push_str(if *scale < 0 { " - " } else { " + " });
            } else if *scale < 0 {
                text.push('-');
            }
            let magnitude = safe_numerics::unsigned_abs(*scale);
            if magnitude != 1 {
                text.push_str(&magnitude.to_string());
                text.push('*');
            }
            text.push_str(key);
        }

        if self.constant != 0 || text.is_empty() {
            if !text.is_empty() {
                text.push_str(if self.constant < 0 { " - " } else { " + " });
                text.push_str("0x");
                text.push_str(&format!("{:X}", safe_numerics::unsigned_abs(self.constant)));
            } else {
                text.push_str(&safe_numerics::format_signed_hex(self.constant));
            }
        }

        write!(f, "{}", text)
    }
}
