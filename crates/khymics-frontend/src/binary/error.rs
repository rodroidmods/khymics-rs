//! Error type shared by the binary image layer.
//!
//! The C# sources throw `InvalidDataException`, `OverflowException` (from
//! `checked`) and `ArgumentOutOfRangeException`. Rust has no exceptions, so the
//! same conditions are reported through [`BinaryImageError`]. Only the
//! `InvalidData` message text is observable in exported reports (it is embedded
//! in the `EH_MALFORMED` diagnostic), so that variant keeps the C# string
//! verbatim. `Overflow` uses the zh-CN runtime message that the rest of these
//! sources were authored against.

use std::fmt;

/// Failure raised while parsing or reading a binary image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BinaryImageError {
    /// `System.IO.InvalidDataException`.
    InvalidData(String),
    /// `System.OverflowException` raised by a `checked` conversion or operation.
    Overflow,
    /// `System.ArgumentOutOfRangeException`.
    ArgumentOutOfRange(String),
    /// `System.IO.IOException` / `ArgumentException` from file access.
    Io(String),
}

impl BinaryImageError {
    pub fn invalid_data(message: impl Into<String>) -> Self {
        Self::InvalidData(message.into())
    }

    pub fn argument_out_of_range(message: impl Into<String>) -> Self {
        Self::ArgumentOutOfRange(message.into())
    }
}

impl fmt::Display for BinaryImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidData(message) => f.write_str(message),
            Self::Overflow => f.write_str("算术运算导致溢出。"),
            Self::ArgumentOutOfRange(message) => f.write_str(message),
            Self::Io(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for BinaryImageError {}

impl From<std::io::Error> for BinaryImageError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

/// `checked((int)value)` — `System.OverflowException` when the value does not
/// fit in a signed 32-bit integer.
pub fn checked_int(value: u64) -> Result<i32, BinaryImageError> {
    i32::try_from(value).map_err(|_| BinaryImageError::Overflow)
}

/// `checked((uint)value)`.
pub fn checked_uint(value: u64) -> Result<u32, BinaryImageError> {
    u32::try_from(value).map_err(|_| BinaryImageError::Overflow)
}

/// `checked((int)value)` for an `i64` source.
pub fn checked_int_from_i64(value: i64) -> Result<i32, BinaryImageError> {
    i32::try_from(value).map_err(|_| BinaryImageError::Overflow)
}

/// `checked(a + b)` on `ulong`.
pub fn checked_add_u64(left: u64, right: u64) -> Result<u64, BinaryImageError> {
    left.checked_add(right).ok_or(BinaryImageError::Overflow)
}

/// `checked(a * b)` on `ulong`.
pub fn checked_mul_u64(left: u64, right: u64) -> Result<u64, BinaryImageError> {
    left.checked_mul(right).ok_or(BinaryImageError::Overflow)
}
