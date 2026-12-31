//! Port of `Khymics.Decompiler/Metadata/MetadataBlobReader.cs`.
//!
//! Default-value blob decoding, aligned with il2cpp `utils/MemoryRead.cpp` and
//! `vm-utils/BlobReader.cpp`. The C# returns boxed `object?`; Rust uses [`BlobValue`].

/// A decoded constant from a default-value blob.
#[derive(Clone, Debug, PartialEq)]
pub enum BlobValue {
    Bool(bool),
    Char(char),
    SByte(i8),
    Byte(u8),
    Int16(i16),
    UInt16(u16),
    Int32(i32),
    UInt32(u32),
    Int64(i64),
    UInt64(u64),
    Single(f32),
    Double(f64),
    String(String),
}

/// `MetadataBlobReader`.
pub struct MetadataBlobReader;

impl MetadataBlobReader {
    /// Compressed unsigned integer: 1/2/4/5 bytes, plus the `0xFE`/`0xFF` sentinels.
    pub fn try_read_compressed_uint32(span: &[u8], value: &mut u32, consumed: &mut i32) -> bool {
        *value = 0;
        *consumed = 0;
        let Some(&first) = span.first() else {
            return false;
        };

        if (first & 0x80) == 0 {
            *value = first as u32;
            *consumed = 1;
            return true;
        }

        if (first & 0xC0) == 0x80 {
            if span.len() < 2 {
                return false;
            }
            *value = (((first & !0x80) as u32) << 8) | span[1] as u32;
            *consumed = 2;
            return true;
        }

        if (first & 0xE0) == 0xC0 {
            if span.len() < 4 {
                return false;
            }
            *value = (((first & !0xC0) as u32) << 24)
                | ((span[1] as u32) << 16)
                | ((span[2] as u32) << 8)
                | span[3] as u32;
            *consumed = 4;
            return true;
        }

        if first == 0xF0 {
            if span.len() < 5 {
                return false;
            }
            *value = u32::from_le_bytes([span[1], span[2], span[3], span[4]]);
            *consumed = 5;
            return true;
        }

        if first == 0xFE {
            *value = u32::MAX - 1;
            *consumed = 1;
            return true;
        }

        if first == 0xFF {
            *value = u32::MAX;
            *consumed = 1;
            return true;
        }

        false
    }

    /// Compressed signed integer: read compressed unsigned, then zigzag.
    pub fn try_read_compressed_int32(span: &[u8], value: &mut i32, consumed: &mut i32) -> bool {
        *value = 0;
        let mut encoded = 0u32;
        if !Self::try_read_compressed_uint32(span, &mut encoded, consumed) {
            return false;
        }

        if encoded == u32::MAX {
            *value = i32::MIN;
            return true;
        }

        let negative = (encoded & 1) != 0;
        encoded >>= 1;
        *value = if negative {
            -((encoded as i32) + 1)
        } else {
            encoded as i32
        };
        true
    }

    /// Read one constant by `Il2CppTypeEnum` from a blob.
    pub fn read(span: &[u8], kind: i32, compressed_scalars: bool) -> Option<BlobValue> {
        if span.is_empty() {
            return None;
        }

        match kind {
            0x02 => Some(BlobValue::Bool(span[0] != 0)),
            0x03 if span.len() >= 2 => Some(BlobValue::Char(
                char::from_u32(Self::read16(span) as u32).unwrap_or('\u{FFFD}'),
            )),
            0x04 => Some(BlobValue::SByte(span[0] as i8)),
            0x05 => Some(BlobValue::Byte(span[0])),
            0x06 if span.len() >= 2 => Some(BlobValue::Int16(Self::read16(span) as i16)),
            0x07 if span.len() >= 2 => Some(BlobValue::UInt16(Self::read16(span))),
            0x08 => {
                if compressed_scalars {
                    let mut signed = 0;
                    let mut consumed = 0;
                    if Self::try_read_compressed_int32(span, &mut signed, &mut consumed) {
                        Some(BlobValue::Int32(signed))
                    } else {
                        None
                    }
                } else if span.len() >= 4 {
                    Some(BlobValue::Int32(Self::read32(span) as i32))
                } else {
                    None
                }
            }
            0x09 => {
                if compressed_scalars {
                    let mut unsigned = 0;
                    let mut consumed = 0;
                    if Self::try_read_compressed_uint32(span, &mut unsigned, &mut consumed) {
                        Some(BlobValue::UInt32(unsigned))
                    } else {
                        None
                    }
                } else if span.len() >= 4 {
                    Some(BlobValue::UInt32(Self::read32(span)))
                } else {
                    None
                }
            }
            0x0A if span.len() >= 8 => Some(BlobValue::Int64(Self::read64(span) as i64)),
            0x0B if span.len() >= 8 => Some(BlobValue::UInt64(Self::read64(span))),
            0x0C if span.len() >= 4 => Some(BlobValue::Single(f32::from_bits(Self::read32(span)))),
            0x0D if span.len() >= 8 => Some(BlobValue::Double(f64::from_bits(Self::read64(span)))),
            0x0E => Self::text(span, compressed_scalars),
            _ => None,
        }
    }

    fn read16(span: &[u8]) -> u16 {
        u16::from_le_bytes([span[0], span[1]])
    }

    fn read32(span: &[u8]) -> u32 {
        u32::from_le_bytes([span[0], span[1], span[2], span[3]])
    }

    fn read64(span: &[u8]) -> u64 {
        u64::from_le_bytes([
            span[0], span[1], span[2], span[3], span[4], span[5], span[6], span[7],
        ])
    }

    /// String: length (compressed on v29+, 4 bytes earlier) followed by non-NUL-terminated UTF-8.
    /// Length -1 is null.
    fn text(span: &[u8], compressed: bool) -> Option<BlobValue> {
        let (length, header) = if compressed {
            let mut length = 0;
            let mut header = 0;
            if !Self::try_read_compressed_int32(span, &mut length, &mut header) {
                return None;
            }
            (length, header as usize)
        } else {
            if span.len() < 4 {
                return None;
            }
            (Self::read32(span) as i32, 4usize)
        };

        if length < 0 {
            return None;
        }
        let length = length as usize;
        if length > span.len().saturating_sub(header) {
            return None;
        }

        Some(BlobValue::String(
            String::from_utf8_lossy(&span[header..header + length]).into_owned(),
        ))
    }
}
