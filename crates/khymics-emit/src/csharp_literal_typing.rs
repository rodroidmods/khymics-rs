//! Port of `Khymics.Decompiler/Emit/CSharpLiteralTyping.cs`.
//!
//! C# takes a `SemanticExpression.Constant` record and returns a
//! rewritten copy (or `null`); the stub contract here takes the whole
//! `SemanticExpression` and returns `Option<SemanticExpression>` — a
//! non-constant input (unreachable at the C# call sites) yields `None`.
//! `with` updates become clone-and-set on `kind`'s constant value / `ty`
//! / `evidence`.
//!
//! 把字面量改写成使用点要的那个类型。
//!
//! 寄存器里的立即数一律按 64 位取出来，于是 `i + 1` 会写成 `(int)(i + 1L)`：右边是
//! `long`，加出来的也是 `long`，赋回 `int` 局部又得补一次转换。源码里那三样
//! 东西都不存在。同一个 `1` 若照左边的类型写成 `int`，整条式子就回到
//! `i + 1`——既少了噪声，也不再需要那次转换。
//!
//! 只在值能原样表示时改写：`0x80000000` 写不成 `int`，那种保持原样，宁可留着
//! 转换也不改变值。
//!
//! Deviations (documented at the sites):
//! - `decimal`: `ConstValue` has no Decimal variant in Rust, so the C#
//!   `decimal` arm of `Converted` is unreachable; a `decimal`-named
//!   target therefore yields `None` here (the C# primitives surface has
//!   the same documented gap). `char` values ride in `ConstValue::Char`
//!   and are integer-class for `Truth`/`TryAsExactInt64` purposes only
//!   where C# says so — see each helper.
//! - `ConstantPoolFolding.TryRecoverFloat32/TryNiceFloat` and
//!   `SafeNumerics.TryAsExactInt64` are not exported from
//!   `khymics-passes` / `khymics-core`; the local mirrors below are
//!   copies of the established emit-layer mirrors (the same copies the
//!   expression/statement emitters carry), plus a faithful
//!   `TryRecoverFloat32` over `ConstValue`.
//! - Float `R`-format text: Rust `Display` is also shortest round-trip
//!   and never exponent form; inside `TryNiceFloat`'s 1e-8..1e7 magnitude
//!   gate the significant-digit counts agree with C#'s `"R"` text (the
//!   documented caveat the emitter mirrors already carry). No other
//!   float text is produced in this file: `Retype` only retypes values,
//!   spelling belongs to `CSharpExpressionPrimitives` (PORT_ROADMAP
//!   item 6).

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;
use khymics_passes::semantics::semantic_constants::SemanticConstants;
use khymics_passes::structuring::structuring_options::IEnumMemberNamer;

use super::csharp_coercion::CSharpCoercion;
use super::csharp_type_renderer::CSharpTypeRenderer;
use super::enum_member_namer::EnumMemberNamer;

pub struct CSharpLiteralTyping;

impl CSharpLiteralTyping {
    /// 按目标类型重写这个字面量；表示不了、或本来就是这个类型时返回 `null`。
    ///
    /// C# `Retype(SemanticExpression.Constant, TypeConstraint, IEnumMemberNamer?)`.
    pub fn retpe(
        e: &SemanticExpression,
        target: &TypeConstraint,
        enums: Option<&dyn IEnumMemberNamer>,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Constant { value, .. } = &e.kind else {
            return None;
        };
        let constant_ty = &e.ty;

        let to = CSharpTypeRenderer::render_name(target);
        if to == CSharpTypeRenderer::render_name(constant_ty)
            && !(to == "float" && !matches!(value, ConstValue::F32(_) | ConstValue::F64(_)))
            && !matches!(target, TypeConstraint::Enum { .. })
            && !is_named_enum(target, enums)
        {
            return None;
        }

        if to == "float"
            && !matches!(value, ConstValue::F32(_))
            && let Some(recovered) = try_recover_float32(value)
        {
            return Some(retype_constant(e, ConstValue::F32(recovered), target));
        }

        // 整数接到枚举形参/字段上：改写定型，发射器才能写成成员名而不是裸 80。
        if Self::is_enum_target(target, enums)
            && let Some(bits) = EnumMemberNamer::bits_const_value(value)
        {
            return Some(retype_constant(
                e,
                ConstValue::U64(bits),
                &as_enum(target, enums),
            ));
        }

        // 目标是 bool 时，整数字面量就是那个真值。il2cpp 的 bool 是 0/1 字节，一般的整数
        // 到 bool 要写成 `x != 0`，但字面量不必绕这一步——源码里写的是 `false`，
        // 而不是 `0 != 0`。
        if to == "bool" {
            return truth(value).map(|truth| retype_constant(e, ConstValue::Bool(truth), target));
        }

        if !CSharpCoercion::is_numeric_name(&to) {
            return None;
        }

        // il2cpp 的 bool 是 0 / 1 字节：bool 字面量写进数值目标就是 1 / 0（捕获进 lambda 的标志被定成 int 时，
        // 体里的 `flag = true` 以前写成 `flag = true ? 1 : 0`）。
        // 32 位枚举常量（如 ICF 合并的 `ValueTuple<PseudoStates, bool>..ctor` 遗留的 0xFFFFFFFFUL）落进 int 目标时，
        // 按 32 位补码还原符号值（-1），避免发射成不可访问的 `(int)(PseudoStates)(-1)`。
        let enum_constant_to_int = to == "int"
            && (enum_underlying_width_is_narrow(constant_ty)
                || (is_named_enum(constant_ty, enums)
                    && key_of(constant_ty).is_some_and(|k| {
                        enums
                            .and_then(|en| en.underlying(&k))
                            .is_none_or(|(width, _)| width <= 32)
                    })));
        let normalized: ConstValue = if let ConstValue::Bool(bit) = value {
            ConstValue::I64(if *bit { 1 } else { 0 })
        } else if enum_constant_to_int {
            // C# `&& EnumMemberNamer.Bits(value) is { } enumBits
            // && enumBits <= uint.MaxValue ? … : constant.Value` — a
            // non-integer constant keeps its value (Converted then
            // rejects it, exactly as in C#).
            match EnumMemberNamer::bits_const_value(value) {
                Some(enum_bits) if enum_bits <= u32::MAX as u64 => {
                    ConstValue::I64((enum_bits as u32 as i32) as i64)
                }
                _ => value.clone(),
            }
        } else {
            value.clone()
        };
        let converted = converted(&normalized, &to)?;
        Some(retype_constant(e, converted, target))
    }

    /// 已经由另一侧（或存储）定成 `long` 的上下文里的整数字面量：值放得进 `int` 时按 `int` 字面量写。
    /// C# 的常量隐式转换（ECMA-334 §10.2.11）会把它转成 long，值、运算的结果类型都不变：`long num = 0;`、
    /// `num + 1`、`num != 1`、`num += 12`，源码就是这么写的；`0L` / `12L` 只是立即数从 64 位寄存器里取出来的痕迹。
    /// 只用在上下文的类型确定是 long 的地方（不用在实参位：那里字面量的类型参与重载决议）。
    ///
    /// C# `InLongContext(SemanticExpression.Constant)`.
    pub fn in_long_context(e: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Constant { value, .. } = &e.kind else {
            return None;
        };
        let TypeConstraint::Integer {
            width,
            signedness,
            is_character,
            ..
        } = &e.ty
        else {
            return None;
        };
        // C# `Integer { Width: 64 or 32, IsCharacter: false }`.
        if *is_character {
            return None;
        }
        // C#: `Width: 64 or 32` and (`Width == 64 || Unsigned`);
        // equivalently: 64 (either signedness) or unsigned 32.
        if !(*width == 64 || (*width == 32 && *signedness == Signedness::Unsigned)) {
            return None;
        }
        // C#: `Value is not (null or bool or char or float or double or string)`
        if matches!(
            value,
            ConstValue::Null
                | ConstValue::Bool(_)
                | ConstValue::Char(_)
                | ConstValue::F32(_)
                | ConstValue::F64(_)
                | ConstValue::Str(_)
        ) {
            return None;
        }
        let value_i64 = SemanticConstants::try_int64(e)?;
        if value_i64 > i32::MAX as i64 {
            return None;
        }
        if value_i64 < 0
            && !(*width == 64
                && *signedness != Signedness::Unsigned
                && value_i64 >= i32::MIN as i64)
        {
            return None;
        }
        let int_ty = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: e.ty.evidence().clone(),
            is_character: false,
            is_zero_literal: false,
        };
        Some(retype_constant(
            e,
            ConstValue::I32(value_i64 as i32),
            &int_ty,
        ))
    }

    /// C# `internal static bool IsEnumTarget(TypeConstraint, IEnumMemberNamer?)`.
    ///
    /// This is the face the expression emitter's local `is_enum_target`
    /// mirror (csharp_expression_emitter.rs:840) re-points to.
    pub fn is_enum_target(target: &TypeConstraint, enums: Option<&dyn IEnumMemberNamer>) -> bool {
        matches!(target, TypeConstraint::Enum { .. }) || is_named_enum(target, enums)
    }
}

/// C# `constant with { Value = …, Type = target, Evidence = …Union(target.Evidence) }`.
fn retype_constant(
    constant: &SemanticExpression,
    value: ConstValue,
    target: &TypeConstraint,
) -> SemanticExpression {
    let evidence: EvidenceSet = constant.evidence.union(target.evidence());
    SemanticExpression::new(
        SemanticExpressionKind::Constant {
            value,
            written_to_register: false,
        },
        target.clone(),
        evidence,
    )
}

/// 整数字面量的真值；不是整数（也就是说不知道真值）时返回 `null`。
fn truth(value: &ConstValue) -> Option<bool> {
    match value {
        ConstValue::Bool(truth) => Some(*truth),
        ConstValue::U64(number) => Some(*number != 0),
        // C#: `byte or sbyte or short or ushort or int or uint or long` via
        // Convert.ToInt64. `char` is pointedly absent (it falls to `_`).
        ConstValue::U8(_)
        | ConstValue::I8(_)
        | ConstValue::I16(_)
        | ConstValue::U16(_)
        | ConstValue::I32(_)
        | ConstValue::U32(_)
        | ConstValue::I64(_) => SemanticConstants::try_int64_value(value).map(|n| n != 0),
        _ => None,
    }
}

/// 这个字面量在目标类型里的值。整数之间要求落在目标范围内，整数到浮点要求尾数放得下
/// ——转换必须是恒等的，否则改写就是在悄悄改值。
fn converted(value: &ConstValue, target: &str) -> Option<ConstValue> {
    // C#: `value is null || value is bool or string or char` — the bool arm
    // is unreachable here (Retype normalised bool above), and char is
    // excluded explicitly.
    if matches!(
        value,
        ConstValue::Null | ConstValue::Bool(_) | ConstValue::Str(_) | ConstValue::Char(_)
    ) {
        return None;
    }

    if let ConstValue::F32(_) | ConstValue::F64(_) = value {
        if target == "float"
            && let Some(recovered) = try_recover_float32(value)
        {
            return Some(ConstValue::F32(recovered));
        }
        let real = match value {
            ConstValue::F32(number) => *number as f64,
            ConstValue::F64(number) => *number,
            _ => unreachable!(),
        };
        if real.is_finite() && real == real.trunc() {
            return match target {
                "double" => Some(ConstValue::F64(real)),
                "float" if (real as f32) as f64 == real => Some(ConstValue::F32(real as f32)),
                "sbyte" if (i8::MIN as f64..=i8::MAX as f64).contains(&real) => {
                    Some(ConstValue::I8(real as i8))
                }
                "byte" if (0.0..=u8::MAX as f64).contains(&real) => {
                    Some(ConstValue::U8(real as u8))
                }
                "short" if (i16::MIN as f64..=i16::MAX as f64).contains(&real) => {
                    Some(ConstValue::I16(real as i16))
                }
                "ushort" if (0.0..=u16::MAX as f64).contains(&real) => {
                    Some(ConstValue::U16(real as u16))
                }
                "char" if (0.0..=u16::MAX as f64).contains(&real) => Some(ConstValue::Char(
                    char::from_u32(real as u32).unwrap_or('\0'),
                )),
                "int" if (i32::MIN as f64..=i32::MAX as f64).contains(&real) => {
                    Some(ConstValue::I32(real as i32))
                }
                "uint" if (0.0..=u32::MAX as f64).contains(&real) => {
                    Some(ConstValue::U32(real as u32))
                }
                // C# `long when real is >= -9223372036854775808.0 and < 9223372036854775808.0`
                "long" if real >= -9223372036854775808.0 && real < 9223372036854775808.0 => {
                    Some(ConstValue::I64(real as i64))
                }
                // C# `ulong when real is >= 0.0 and < 18446744073709551616.0`
                "ulong" if real >= 0.0 && real < 18446744073709551616.0 => {
                    Some(ConstValue::U64(real as u64))
                }
                _ => None,
            };
        }
        return match target {
            "double" => Some(ConstValue::F64(real)),
            "float" if (real as f32) as f64 == real => Some(ConstValue::F32(real as f32)),
            _ => None,
        };
    }

    // NOTE(port): C# `decimal` arm — ConstValue has no Decimal variant, so
    // it is unreachable here; a `decimal`-named target therefore yields
    // None (see module docs).

    // 无符号 64 位要单独走：它的高半在 long 里是负数，按 long 判范围会把 2^63 以上的
    // 值判成"放不下 ulong"。
    // (C# also takes `nuint` here; Rust folds nuint into the u64 value.)
    if let ConstValue::U64(unsigned) = value {
        return match target {
            "ulong" | "nuint" => Some(ConstValue::U64(*unsigned)),
            "long" | "nint" if *unsigned <= i64::MAX as u64 => {
                Some(ConstValue::I64(*unsigned as i64))
            }
            "decimal" => None, // C#: `(decimal)unsigned` — unreachable, see above.
            _ if *unsigned <= i64::MAX as u64 => signed(*unsigned as i64, target),
            _ => None,
        };
    }

    // C# `nint nativeSigned` → Signed(nativeSigned, target): in Rust a
    // native-signed value rides as I64, which the exact-int64 path below
    // covers identically (Signed's "long"/"nint" arm returns the value).

    if let Some(exact_signed) = try_as_exact_int64(value) {
        return signed(exact_signed, target);
    }

    None
}

fn signed(value: i64, target: &str) -> Option<ConstValue> {
    match target {
        "sbyte" if (i8::MIN as i64..=i8::MAX as i64).contains(&value) => {
            Some(ConstValue::I8(value as i8))
        }
        "byte" if (0..=u8::MAX as i64).contains(&value) => Some(ConstValue::U8(value as u8)),
        "short" if (i16::MIN as i64..=i16::MAX as i64).contains(&value) => {
            Some(ConstValue::I16(value as i16))
        }
        "ushort" if (0..=u16::MAX as i64).contains(&value) => Some(ConstValue::U16(value as u16)),
        "char" if (0..=u16::MAX as i64).contains(&value) => Some(ConstValue::Char(
            char::from_u32(value as u32).unwrap_or('\0'),
        )),
        "int" if (i32::MIN as i64..=i32::MAX as i64).contains(&value) => {
            Some(ConstValue::I32(value as i32))
        }
        "uint" if (0..=u32::MAX as i64).contains(&value) => Some(ConstValue::U32(value as u32)),
        "long" | "nint" => Some(ConstValue::I64(value)),
        "ulong" | "nuint" if value >= 0 => Some(ConstValue::U64(value as u64)),
        "decimal" => None, // C#: `(decimal)value` — unreachable, see module docs.
        // 2^24 / 2^53 以内的整数在浮点里是精确的；超出去写成字面量就已经不是原来的值了。
        "float" if (-(1i64 << 24)..=(1i64 << 24)).contains(&value) => {
            Some(ConstValue::F32(value as f32))
        }
        // 更大的整数赋给 float 字段时，更常见的是「位型就是这个浮点」：il2cpp 把
        // 0.15f 的 IEEE 位当成立即数搬进寄存器，再按 float 存。但 2 的精确幂（如 1 << 30 = 0x40000000 恰为 2f、
        // int.MinValue = 0x80000000 恰为 -0f）是整数位掩码/尺寸，绝不可劫持成浮点字面量！
        "float"
            if (i32::MIN as i64..=i32::MAX as i64).contains(&value)
                && ((value as u32) & ((value as u32).wrapping_sub(1))) != 0
                && let Some(bits) = try_nice_float(value as u32) =>
        {
            Some(ConstValue::F32(bits))
        }
        "double" if (-(1i64 << 53)..=(1i64 << 53)).contains(&value) => {
            Some(ConstValue::F64(value as f64))
        }
        _ => None,
    }
}

/// C# `constant.Type is TypeConstraint.Enum { Underlying.Width: <= 32 }`.
fn enum_underlying_width_is_narrow(constant_ty: &TypeConstraint) -> bool {
    matches!(
        constant_ty,
        TypeConstraint::Enum { underlying, .. }
            if matches!(underlying.as_ref(), TypeConstraint::Integer { width, .. } if *width <= 32)
    )
}

fn is_named_enum(target: &TypeConstraint, enums: Option<&dyn IEnumMemberNamer>) -> bool {
    key_of(target).is_some_and(|key| enums.is_some_and(|e| e.is_enum(&key)))
}

fn key_of(target: &TypeConstraint) -> Option<TypeKey> {
    match target {
        TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        _ => None,
    }
}

fn as_enum(target: &TypeConstraint, enums: Option<&dyn IEnumMemberNamer>) -> TypeConstraint {
    if matches!(target, TypeConstraint::Enum { .. }) {
        return target.clone();
    }
    let Some(key) = key_of(target) else {
        return target.clone();
    };
    let (width, signed) = enums.and_then(|e| e.underlying(&key)).unwrap_or((32, true));
    TypeConstraint::Enum {
        ty: key,
        underlying: Box::new(TypeConstraint::Integer {
            width,
            signedness: if signed {
                Signedness::Signed
            } else {
                Signedness::Unsigned
            },
            evidence: target.evidence().clone(),
            is_character: false,
            is_zero_literal: false,
        }),
        evidence: target.evidence().clone(),
    }
}

// ---------------------------------------------------------------------------
// Local mirrors: SafeNumerics.TryAsExactInt64, ConstantPoolFolding
// .TryRecoverFloat32 / .TryNiceFloat (same copies the emitter mirrors
// carry; khymics-passes exports none of them).
// ---------------------------------------------------------------------------

/// C# `SafeNumerics.TryAsExactInt64`: exact signed-64 conversion of any
/// CLR integer/char/bool; a `ulong` above `long.MaxValue` fails. (The
/// C# `nint`/`nuint` arms fold into the I64/U64 variants here.)
fn try_as_exact_int64(value: &ConstValue) -> Option<i64> {
    match value {
        ConstValue::I8(v) => Some(*v as i64),
        ConstValue::U8(v) => Some(*v as i64),
        ConstValue::I16(v) => Some(*v as i64),
        ConstValue::U16(v) => Some(*v as i64),
        ConstValue::I32(v) => Some(*v as i64),
        ConstValue::U32(v) => Some(*v as i64),
        ConstValue::I64(v) => Some(*v),
        ConstValue::U64(v) if *v <= i64::MAX as u64 => Some(*v as i64),
        ConstValue::Char(c) => Some(*c as i64),
        ConstValue::Bool(flag) => Some(if *flag { 1 } else { 0 }),
        _ => None,
    }
}

/// C# `ConstantPoolFolding.TryRecoverFloat32(object?)`: only a `double`
/// whose high 32 bits are zero and whose low 32 bits are a "nice" float32
/// recovers (the ARM64 `ldr s`-into-64-bit-register shape).
fn try_recover_float32(value: &ConstValue) -> Option<f32> {
    let ConstValue::F64(number) = value else {
        return None;
    };
    let bits = number.to_bits();
    if bits >> 32 == 0 {
        try_nice_float(bits as u32)
    } else {
        None
    }
}

/// C# `ConstantPoolFolding.TryNiceFloat(uint)`.
fn try_nice_float(bits: u32) -> Option<f32> {
    if bits == 0x7F80_0000 {
        return Some(f32::INFINITY);
    }
    if bits == 0xFF80_0000 {
        return Some(f32::NEG_INFINITY);
    }
    let exponent = (bits >> 23) & 0xFF;
    if exponent == 0 || exponent == 255 {
        return None;
    }
    let value = f32::from_bits(bits);
    if !value.is_finite() {
        return None;
    }
    if is_well_known_float_local(value) {
        return Some(value);
    }
    let magnitude = value.abs();
    if magnitude < 1e-8 || magnitude > 1e7 {
        return None;
    }
    // NOTE(float spelling, PORT_ROADMAP item 6): C# counts significant
    // digits of `value.ToString("R", InvariantCulture)`; Rust `Display`
    // is also shortest-round-trip (never exponent form), so inside this
    // magnitude gate the counts agree. The produced literal's spelling
    // itself belongs to CSharpExpressionPrimitives, not here.
    if significant_digits_local(&format!("{value}")) <= 6 {
        return Some(value);
    }
    if is_well_known_float_local(value) || is_simple_ratio_local(value) {
        Some(value)
    } else {
        None
    }
}

fn significant_digits_local(text: &str) -> usize {
    let mantissa = text
        .split(['E', 'e'])
        .next()
        .unwrap_or(text)
        .trim_start_matches(['-', '+'])
        .replace('.', "");
    mantissa.trim_matches('0').len()
}

fn bits_near_local(left: i32, right: i32, slack: i32) -> bool {
    let left = left as i64;
    let right = right as i64;
    let max = if right > i64::MAX - slack as i64 {
        i64::MAX
    } else {
        right + slack as i64
    };
    let min = if right < i64::MIN + slack as i64 {
        i64::MIN
    } else {
        right - slack as i64
    };
    left >= min && left <= max
}

fn is_well_known_float_local(value: f32) -> bool {
    let bits = value.to_bits() as i32;
    for known in well_known_floats_local() {
        if bits_near_local(bits, known.to_bits() as i32, 2)
            || bits_near_local(bits, (-known).to_bits() as i32, 2)
        {
            return true;
        }
    }
    false
}

fn is_simple_ratio_local(value: f32) -> bool {
    let bits = value.to_bits() as i32;
    let same = |candidate: f32| bits_near_local(bits, candidate.to_bits() as i32, 1);
    for denominator in 2..=360i32 {
        for numerator in 1..=16i32 {
            if same(numerator as f32 / denominator as f32)
                || same(-(numerator as f32) / denominator as f32)
            {
                return true;
            }
        }
    }
    for denominator in [512i32, 1000, 1024] {
        for numerator in 1..=16i32 {
            if same(numerator as f32 / denominator as f32)
                || same(-(numerator as f32) / denominator as f32)
            {
                return true;
            }
        }
    }
    false
}

fn well_known_floats_local() -> [f32; 18] {
    [
        std::f32::consts::PI,
        -std::f32::consts::PI,
        std::f32::consts::FRAC_PI_2,
        -std::f32::consts::FRAC_PI_2,
        std::f32::consts::PI * 1.5,
        -(std::f32::consts::PI * 1.5),
        std::f32::consts::PI * 2.0,
        -(std::f32::consts::PI * 2.0),
        std::f32::consts::PI / 180.0,
        180.0 / std::f32::consts::PI,
        2.0f32.sqrt() - 1.0,
        2.0f32.sqrt(),
        2.0f32.sqrt() / 2.0,
        4.0 * (2.0f32.sqrt() - 1.0) / 3.0,
        f32::MAX,
        1e-5,
        1e-6,
        1e-7,
    ]
}
