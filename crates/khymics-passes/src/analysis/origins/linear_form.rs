//! Port of `Khymics.Decompiler/Analysis/Origins/LinearForm.cs`.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;

use khymics_core::ir::SsaValueId;
use khymics_core::model::safe_numerics;

/// 根：一颗 SSA 值的来历里不能再往前化简的那一头（设计见 docs/ORIGIN_ENGINE.md）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OriginRootKind {
    /// 入口时寄存器里的值（形参、隐藏实参、x8、lr、被调方保存的寄存器）。
    Entry,
    /// 入口 sp。`EntryStack + 常数` 是帧地址；再减去运行期的量是 alloca 区 / 挪过的出参区。
    EntryStack,
    /// 一次读出来的值。地址的线性形在访存点表里（`OriginFacts.Sites`）。
    Memory,
    /// 调用结果寄存器里的值。
    Call,
    /// 汇合。各路来源查 φ 的输入。
    Phi,
    /// 条件选择（csel）。两路来源查它的输入。
    Select,
    /// 低 32 位符号扩展 / 零扩展到 64 位的值：对被扩展的值不是线性的，自己当根，源可查。
    SignExtended,
    ZeroExtended,
    /// 线性形之外的运算（非常数乘、右移、位运算、截断、浮点、lane 拼接、不透明指令）的结果。定义运算可查。
    Computed,
    /// 没有值：被调用破坏的寄存器、没有定义也不是入口值的活入。
    Undefined,
}

/// 根的身份：种类 + 承载它的 SSA 值（扩展根是被扩展的那颗值）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OriginRoot {
    pub kind: OriginRootKind,
    pub value: SsaValueId,
}

impl OriginRoot {
    pub fn new(kind: OriginRootKind, value: SsaValueId) -> Self {
        Self { kind, value }
    }
}

impl Ord for OriginRoot {
    fn cmp(&self, other: &Self) -> Ordering {
        match self.value.0.cmp(&other.value.0) {
            Ordering::Equal => (self.kind as i32).cmp(&(other.kind as i32)),
            ordering => ordering,
        }
    }
}

impl PartialOrd for OriginRoot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for OriginRoot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            OriginRootKind::EntryStack => write!(f, "SP0"),
            OriginRootKind::SignExtended => write!(f, "sext({})", self.value),
            OriginRootKind::ZeroExtended => write!(f, "zext({})", self.value),
            kind => write!(f, "{:?}:{}", kind, self.value),
        }
    }
}

/// 线性形：`常数 + Σ 系数 × 根`，在 2^`Width` 的环里（指令是 64 位就模 2⁶⁴，w 寄存器运算模 2³²）。
/// 加、减、乘常数、左移常数在环里都是精确的；其余运算的结果自己成根。同一颗值无论从哪条指令序列算出来，线性形相同。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LinearForm {
    width: i32,
    /// 常数项，按 `Width` 截断后符号扩展到 64 位（位移常是负的）。
    constant: i64,
    terms: BTreeMap<OriginRoot, i64>,
}

impl LinearForm {
    fn new(width: i32, constant: i64, terms: BTreeMap<OriginRoot, i64>) -> Self {
        Self {
            width,
            constant: Self::wrap(constant, width),
            terms,
        }
    }

    pub fn width(&self) -> i32 {
        self.width
    }

    pub fn constant(&self) -> i64 {
        self.constant
    }

    pub fn terms(&self) -> &BTreeMap<OriginRoot, i64> {
        &self.terms
    }

    pub fn is_constant(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn const_value(value: i64, width: i32) -> Self {
        Self::new(width, value, BTreeMap::new())
    }

    pub fn root(root: OriginRoot, width: i32) -> Self {
        Self::new(width, 0, BTreeMap::from([(root, 1)]))
    }

    /// 只有一个根、系数是 1：`根 + 常数`。
    pub fn try_single_root(&self) -> Option<(OriginRoot, i64)> {
        if self.terms.len() != 1 {
            return None;
        }
        let (root, coefficient) = self.terms.iter().next().unwrap();
        if *coefficient == 1 {
            Some((*root, self.constant))
        } else {
            None
        }
    }

    pub fn plus(&self, other: &LinearForm) -> LinearForm {
        self.combine(other, 1)
    }

    pub fn minus(&self, other: &LinearForm) -> LinearForm {
        self.combine(other, -1)
    }

    pub fn offset(&self, delta: i64) -> LinearForm {
        LinearForm::new(
            self.width,
            self.constant.wrapping_add(delta),
            self.terms.clone(),
        )
    }

    pub fn times(&self, factor: i64) -> LinearForm {
        if factor == 0 {
            return Self::const_value(0, self.width);
        }

        let mut terms: BTreeMap<OriginRoot, i64> = BTreeMap::new();
        for (root, coefficient) in &self.terms {
            let scaled = Self::wrap(coefficient.wrapping_mul(factor), self.width);
            if scaled != 0 {
                terms.insert(*root, scaled);
            }
        }

        LinearForm::new(self.width, self.constant.wrapping_mul(factor), terms)
    }

    fn combine(&self, other: &LinearForm, sign: i64) -> LinearForm {
        let mut terms = self.terms.clone();
        for (root, coefficient) in &other.terms {
            let sum = Self::wrap(
                terms
                    .get(root)
                    .copied()
                    .unwrap_or(0)
                    .wrapping_add(sign.wrapping_mul(*coefficient)),
                self.width,
            );
            if sum == 0 {
                terms.remove(root);
            } else {
                terms.insert(*root, sum);
            }
        }

        LinearForm::new(
            self.width,
            self.constant
                .wrapping_add(sign.wrapping_mul(other.constant)),
            terms,
        )
    }

    /// 按宽度截断，再符号扩展回 64 位：系数和常数都按环里的代表元 [-2^(w-1), 2^(w-1)) 存。
    fn wrap(value: i64, width: i32) -> i64 {
        if width > 0 && width < 64 {
            value
                .wrapping_shl((64 - width) as u32)
                .wrapping_shr((64 - width) as u32)
        } else {
            value
        }
    }
}

impl fmt::Display for LinearForm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut text = String::new();
        for (root, coefficient) in &self.terms {
            if !text.is_empty() || *coefficient < 0 {
                text.push_str(if *coefficient < 0 { " - " } else { " + " });
            }

            let magnitude = safe_numerics::unsigned_abs(*coefficient);
            if magnitude != 1 {
                text.push_str(&format!("{}*", magnitude));
            }

            text.push_str(&root.to_string());
        }

        if self.constant != 0 || text.is_empty() {
            if !text.is_empty() {
                text.push_str(if self.constant < 0 { " - " } else { " + " });
                text.push_str(&format!(
                    "0x{:X}",
                    safe_numerics::unsigned_abs(self.constant)
                ));
            } else {
                text.push_str(&safe_numerics::format_signed_hex(self.constant));
            }
        }

        if self.width == 64 {
            write!(f, "{}", text)
        } else {
            write!(f, "({}):{}", text, self.width)
        }
    }
}
