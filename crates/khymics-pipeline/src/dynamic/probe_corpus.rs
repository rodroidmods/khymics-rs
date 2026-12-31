//! Port of `Khymics.Decompiler/Dynamic/ProbeCorpus.cs` (66 lines):
//! 生成确定性的零值、低值、边界值和高值探针。
//!
//! NOTE(port): assumed sibling shapes (`crate::dynamic::probe_models`):
//! - `ProbeCase { Z, L, B, H }` (closed enum; the C# `_ => throw
//!   ArgumentOutOfRangeException(nameof(probeCase))` default arm has no Rust
//!   analogue and the match is exhaustive here).
//! - `ProbeRegisterValue { pub name: String, pub value: u64 }` with a
//!   positional `new(name, value)` constructor in C# record order.
//!
//! C# `ArgumentOutOfRangeException` throws surface as `Err(String)` carrying
//! the .NET message text with the parameter name, mirroring the
//! `Err(String)` convention of the sibling pipeline ports.

use crate::dynamic::probe_models::{ProbeCase, ProbeRegisterValue};

/// C# `public static class ProbeCorpus`.
pub struct ProbeCorpus;

impl ProbeCorpus {
    /// C# `Scalar(ProbeCase probeCase, int ordinal, int width)`.
    ///
    /// Guard order matches C#: `ordinal < 0 || width is <= 0 or > 64` throws
    /// with `ordinal` named when `ordinal < 0`, else `width`.
    pub fn scalar(probe_case: ProbeCase, ordinal: i32, width: i32) -> Result<u64, String> {
        if ordinal < 0 || width <= 0 || width > 64 {
            let name = if ordinal < 0 { "ordinal" } else { "width" };
            return Err(format!(
                "Specified argument was out of the range of valid values. (Parameter '{name}')"
            ));
        }

        let mask = if width == 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        let sign = 1u64 << (width - 1);
        let value = match probe_case {
            ProbeCase::Z => 0,
            // C# `checked((ulong)ordinal + 1)`: ordinal is a non-negative
            // i32 here, so the addition cannot overflow u64.
            ProbeCase::L => ((ordinal as u64) + 1) & mask,
            ProbeCase::B => match ordinal % 4 {
                0 => 0,
                1 => sign - 1,
                2 => sign,
                _ => mask,
            },
            ProbeCase::H => (mask - ((ordinal as u64) % mask.min(31))) & mask,
        };
        Ok(value)
    }

    /// C# `SentinelBytes(ProbeCase probeCase, int size)`:
    /// `ArgumentOutOfRangeException.ThrowIfNegativeOrZero(size)` when
    /// `size <= 0`.
    pub fn sentinel_bytes(probe_case: ProbeCase, size: i32) -> Result<Vec<u8>, String> {
        if size <= 0 {
            return Err(
                "Specified argument was out of the range of valid values. (Parameter 'size')"
                    .to_string(),
            );
        }
        let mut bytes = vec![0u8; size as usize];
        for index in 0..size {
            bytes[index as usize] = match probe_case {
                ProbeCase::Z => 0,
                ProbeCase::L => ((index % 31) + 1) as u8,
                ProbeCase::B => match index % 4 {
                    0 => 0x00,
                    1 => 0x7f,
                    2 => 0x80,
                    _ => 0xff,
                },
                ProbeCase::H => (0xff - (index % 31)) as u8,
            };
        }
        Ok(bytes)
    }

    /// C# `Registers(ProbeCase probeCase, IEnumerable<string> names, int width)`:
    /// each name pairs with `Scalar(probeCase, index, width)` by position;
    /// validation therefore happens per element, exactly as in C# (an empty
    /// `names` never throws).
    pub fn registers(
        probe_case: ProbeCase,
        names: &[String],
        width: i32,
    ) -> Result<Vec<ProbeRegisterValue>, String> {
        let mut values = Vec::with_capacity(names.len());
        for (index, name) in names.iter().enumerate() {
            values.push(ProbeRegisterValue::new(
                name.clone(),
                Self::scalar(probe_case, index as i32, width)?,
            ));
        }
        Ok(values)
    }
}
