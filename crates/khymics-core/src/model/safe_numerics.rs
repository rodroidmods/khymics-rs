//! Port of `Khymics.Decompiler/Model/SafeNumerics.cs`.
//!
//! C# dispatches on the runtime type of a boxed `object?`. Rust has no boxed
//! primitive, so the same conversions are exposed through the [`SafeNumericValue`]
//! trait implemented for each CLR integer width (and `char` / `bool`).

/// Bit-preserving / exact conversions shared by [`try_as_bits_int64`],
/// [`try_as_exact_int64`] and [`try_as_bits_uint64`].
pub trait SafeNumericValue: Copy {
    fn as_bits_i64(self) -> Option<i64>;
    fn as_exact_i64(self) -> Option<i64>;
    fn as_bits_u64(self) -> Option<u64>;
}

macro_rules! impl_safe_numeric {
    ($ty:ty, $bits_i64:expr, $exact_i64:expr, $bits_u64:expr) => {
        impl SafeNumericValue for $ty {
            fn as_bits_i64(self) -> Option<i64> {
                Some(($bits_i64)(self))
            }

            fn as_exact_i64(self) -> Option<i64> {
                ($exact_i64)(self)
            }

            fn as_bits_u64(self) -> Option<u64> {
                Some(($bits_u64)(self))
            }
        }
    };
}

impl_safe_numeric!(i8, |v| v as i64, |v| Some(v as i64), |v| v as u64);
impl_safe_numeric!(u8, |v| v as i64, |v| Some(v as i64), |v| v as u64);
impl_safe_numeric!(i16, |v| v as i64, |v| Some(v as i64), |v| v as u64);
impl_safe_numeric!(u16, |v| v as i64, |v| Some(v as i64), |v| v as u64);
impl_safe_numeric!(i32, |v| v as i64, |v| Some(v as i64), |v| v as u64);
impl_safe_numeric!(u32, |v| v as i64, |v| Some(v as i64), |v| v as u64);
impl_safe_numeric!(i64, |v| v, |v| Some(v), |v| v as u64);
impl_safe_numeric!(u64, |v| v as i64, |v| i64::try_from(v).ok(), |v| v);
impl_safe_numeric!(
    char,
    |v| v as u32 as i64,
    |v| Some(v as u32 as i64),
    |v| v as u32 as u64
);
impl_safe_numeric!(
    bool,
    |v| if v { 1 } else { 0 },
    |v| Some(if v { 1 } else { 0 }),
    |v| if v { 1 } else { 0 }
);
impl_safe_numeric!(isize, |v| v as i64, |_v| None, |v| v as u64);
impl_safe_numeric!(usize, |v| v as i64, |_v| None, |v| v as u64);

/// `object?` may be null; C# returns `false` for null.
impl<T: SafeNumericValue> SafeNumericValue for Option<T> {
    fn as_bits_i64(self) -> Option<i64> {
        self.and_then(T::as_bits_i64)
    }

    fn as_exact_i64(self) -> Option<i64> {
        self.and_then(T::as_exact_i64)
    }

    fn as_bits_u64(self) -> Option<u64> {
        self.and_then(T::as_bits_u64)
    }
}

/// Safe unsigned absolute value for any `long`, including `i64::MIN`.
pub fn unsigned_abs(value: i64) -> u64 {
    value.unsigned_abs()
}

/// Formats a signed 64-bit integer as `0x…` or `-0x…`.
pub fn format_signed_hex(value: i64) -> String {
    let prefix = if value < 0 { "-0x" } else { "0x" };
    format!("{}{:X}", prefix, value.unsigned_abs())
}

/// Bit-preserving conversion to `i64` (a `ulong` above `long.MaxValue` is
/// reinterpreted instead of throwing).
pub fn try_as_bits_int64<T: SafeNumericValue>(raw: T) -> Option<i64> {
    raw.as_bits_i64()
}

/// Exact conversion to `i64`; a `ulong` above `long.MaxValue` yields `None`.
pub fn try_as_exact_int64<T: SafeNumericValue>(raw: T) -> Option<i64> {
    raw.as_exact_i64()
}

/// Bit-preserving conversion to `u64` (negatives are sign-extended).
pub fn try_as_bits_uint64<T: SafeNumericValue>(raw: T) -> Option<u64> {
    raw.as_bits_u64()
}

/// Strictly parses a non-negative ASCII decimal `i32` (rejects Unicode digits
/// and overflow; never panics).
pub fn try_parse_ascii_int32(span: &str) -> Option<i32> {
    if span.is_empty() {
        return None;
    }

    let mut value: i32 = 0;
    for byte in span.as_bytes() {
        if byte.wrapping_sub(b'0') > 9 {
            return None;
        }
        value = value.checked_mul(10)?.checked_add((*byte - b'0') as i32)?;
    }

    Some(value)
}

/// Checked 64-bit signed addition.
pub fn try_add_int64(left: i64, right: i64) -> Option<i64> {
    left.checked_add(right)
}

/// Checked 64-bit unsigned addition.
pub fn try_add_uint64(left: u64, right: u64) -> Option<u64> {
    left.checked_add(right)
}

/// Checked 64-bit unsigned multiplication.
pub fn try_mul_uint64(left: u64, right: u64) -> Option<u64> {
    left.checked_mul(right)
}

/// Checked 32-bit signed addition.
pub fn try_add_int32(left: i32, right: i32) -> Option<i32> {
    left.checked_add(right)
}

/// Checked 32-bit signed subtraction.
pub fn try_sub_int32(left: i32, right: i32) -> Option<i32> {
    left.checked_sub(right)
}
