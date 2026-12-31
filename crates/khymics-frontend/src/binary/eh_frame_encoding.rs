//! Port of `Khymics.Decompiler/Binary/EhFrameEncoding.cs`.
//!
//! DWARF pointer-encoding primitives shared by the CIE/FDE reader and the LSDA
//! reader.

use khymics_core::model::diagnostics::{DecompilerDiagnostic, DiagnosticSeverity};

use super::elf_image::ElfImage;
use super::error::BinaryImageError;

pub(crate) const OMIT_ENCODING: u8 = 0xFF;

pub(crate) fn read_encoded_address(
    data: &[u8],
    cursor: &mut usize,
    end: usize,
    encoding: u8,
    pointer_size: i32,
    field_address: u64,
    image: &ElfImage,
    function_start: Option<u64>,
    data_rel_base: Option<u64>,
) -> Result<u64, BinaryImageError> {
    if encoding == OMIT_ENCODING {
        return Err(BinaryImageError::invalid_data("遇到 DW_EH_PE_omit。"));
    }

    let format = encoding & 0x0F;
    let signed = matches!(format, 0x09 | 0x0A | 0x0B | 0x0C);
    let mut unsigned_value = 0u64;
    let mut signed_value = 0i64;
    if format == 0x01 {
        unsigned_value = read_uleb128(data, cursor, end, "DW_EH_PE_uleb128")?;
    } else if format == 0x09 {
        signed_value = read_sleb128(data, cursor, end, "DW_EH_PE_sleb128")?;
    } else {
        let width = encoded_width(format, pointer_size)?;
        let bytes = read_bytes(data, cursor, end, width, "DW_EH_PE value")?;
        if signed {
            signed_value = match width {
                2 => i64::from(i16::from_le_bytes([bytes[0], bytes[1]])),
                4 => i64::from(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
                8 => i64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]),
                _ => {
                    return Err(BinaryImageError::invalid_data(
                        "不支持的有符号 DW_EH_PE 宽度。",
                    ));
                }
            };
        } else {
            unsigned_value = match width {
                2 => u64::from(u16::from_le_bytes([bytes[0], bytes[1]])),
                4 => u64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
                8 => u64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]),
                _ => {
                    return Err(BinaryImageError::invalid_data(
                        "不支持的无符号 DW_EH_PE 宽度。",
                    ));
                }
            };
        }
    }

    // LSB DWARF EH spec (libgcc unwind-pe.h / LLVM libunwind): a raw encoded value of
    // 0 means NULL; do not add pcrel/datarel/funcrel bases and do not do an indirect
    // dereference! Otherwise an FDE LSDA field whose raw value is 0 would get
    // fieldAddress added and be mistaken for a valid LSDA in section-stripped ELF.
    let is_raw_zero = if signed {
        signed_value == 0
    } else {
        unsigned_value == 0
    };
    if is_raw_zero {
        return Ok(0);
    }

    let application = encoding & 0x70;
    let mut value;
    if application == 0 {
        if signed && signed_value < 0 {
            return Err(BinaryImageError::invalid_data("绝对 DW_EH_PE 地址为负数。"));
        }

        value = if signed {
            signed_value as u64
        } else {
            unsigned_value
        };
    } else if application == 0x10 {
        value = if signed {
            add_signed(field_address, signed_value)?
        } else {
            field_address
                .checked_add(unsigned_value)
                .ok_or(BinaryImageError::Overflow)?
        };
    } else if application == 0x20 || application == 0x30 || application == 0x40 {
        // textrel (0x20) / datarel (0x30) / funcrel (0x40): there must be an explicit
        // base for the corresponding segment; never guess when missing. Note the
        // datarel base inside .eh_frame is the GOT (never fall back to .eh_frame_hdr);
        // only .eh_frame_hdr passes dataRelBase explicitly.
        let rel_base = match application {
            0x20 => image.find_section(".text").map(|section| section.address),
            0x30 => data_rel_base
                .or_else(|| image.find_section(".got").map(|section| section.address))
                .or_else(|| {
                    image
                        .find_section(".got.plt")
                        .map(|section| section.address)
                }),
            _ => function_start,
        };
        let Some(base_address) = rel_base else {
            return Err(BinaryImageError::invalid_data(format!(
                "不支持的 DW_EH_PE 相对基址 0x{application:02X}。"
            )));
        };
        if base_address == 0 {
            return Err(BinaryImageError::invalid_data(format!(
                "不支持的 DW_EH_PE 相对基址 0x{application:02X}。"
            )));
        }

        value = if signed {
            add_signed(base_address, signed_value)?
        } else {
            base_address
                .checked_add(unsigned_value)
                .ok_or(BinaryImageError::Overflow)?
        };
    } else {
        return Err(BinaryImageError::invalid_data(format!(
            "不支持的 DW_EH_PE 相对基址 0x{application:02X}。"
        )));
    }

    if encoding & 0x80 != 0 {
        // AArch64 RELA binaries have zeroed GOT / .data.rel.ro slots on disk; the real
        // target lives in the relocation table. Try ReadRelocatedPointer first, then
        // fall back to ReadPointer.
        value = match image.try_get_relocation_target(value) {
            Some(relocated) => relocated,
            None => image
                .read_pointer(value)
                .map_err(|_| BinaryImageError::invalid_data("DW_EH_PE_indirect 目标不可读。"))?,
        };
    }

    Ok(value)
}

pub(crate) fn skip_encoded_value(
    data: &[u8],
    cursor: &mut usize,
    end: usize,
    encoding: u8,
    pointer_size: i32,
) -> Result<(), BinaryImageError> {
    if encoding == OMIT_ENCODING {
        return Ok(());
    }

    if encoding & 0x70 == 0x50 {
        return Err(BinaryImageError::invalid_data(
            "暂不支持 DW_EH_PE_aligned 的补齐规则。",
        ));
    }

    let format = encoding & 0x0F;
    if format == 0x01 {
        read_uleb128(data, cursor, end, "DW_EH_PE_uleb128")?;
        return Ok(());
    }

    if format == 0x09 {
        read_sleb128(data, cursor, end, "DW_EH_PE_sleb128")?;
        return Ok(());
    }

    read_bytes(
        data,
        cursor,
        end,
        encoded_width(format, pointer_size)?,
        "DW_EH_PE value",
    )?;
    Ok(())
}

pub(crate) fn encoded_width(format: u8, pointer_size: i32) -> Result<usize, BinaryImageError> {
    match format {
        0x00 => Ok(pointer_size as usize),
        0x02 | 0x0A => Ok(2),
        0x03 | 0x0B => Ok(4),
        0x04 | 0x0C => Ok(8),
        _ => Err(BinaryImageError::invalid_data(format!(
            "不支持的 DW_EH_PE 数据格式 0x{format:02X}。"
        ))),
    }
}

pub(crate) fn read_byte(
    data: &[u8],
    cursor: &mut usize,
    end: usize,
    context: &str,
) -> Result<u8, BinaryImageError> {
    if *cursor >= end || *cursor >= data.len() {
        return Err(BinaryImageError::invalid_data(format!(
            "{context} 被截断。"
        )));
    }

    let value = data[*cursor];
    *cursor += 1;
    Ok(value)
}

pub(crate) fn read_bytes<'a>(
    data: &'a [u8],
    cursor: &mut usize,
    end: usize,
    count: usize,
    context: &str,
) -> Result<&'a [u8], BinaryImageError> {
    if end > data.len() || *cursor > end || count > end - *cursor {
        return Err(BinaryImageError::invalid_data(format!(
            "{context} 被截断。"
        )));
    }

    let result = &data[*cursor..*cursor + count];
    *cursor += count;
    Ok(result)
}

pub(crate) fn read_ascii_cstring(
    data: &[u8],
    cursor: &mut usize,
    end: usize,
    context: &str,
) -> Result<String, BinaryImageError> {
    if *cursor > end || end > data.len() {
        return Err(BinaryImageError::invalid_data(format!(
            "{context} 的范围无效。"
        )));
    }

    let remaining = &data[*cursor..end];
    let Some(terminator) = remaining.iter().position(|&byte| byte == 0) else {
        return Err(BinaryImageError::invalid_data(format!(
            "{context} 没有 NUL 终止符。"
        )));
    };

    let text = &remaining[..terminator];
    if text.iter().any(|&byte| byte >= 0x80) {
        return Err(BinaryImageError::invalid_data(format!(
            "{context} 不是 ASCII。"
        )));
    }

    *cursor += terminator + 1;
    Ok(text.iter().map(|&byte| byte as char).collect())
}

pub(crate) fn read_uleb128(
    data: &[u8],
    cursor: &mut usize,
    end: usize,
    context: &str,
) -> Result<u64, BinaryImageError> {
    let mut value = 0u64;
    let mut shift = 0u32;
    while shift < 64 {
        let current = read_byte(data, cursor, end, context)?;
        let payload = u64::from(current & 0x7F);
        if shift == 63 && payload > 1 {
            return Err(BinaryImageError::invalid_data(format!(
                "{context} 溢出 64 位。"
            )));
        }

        value |= payload << shift;
        if current & 0x80 == 0 {
            return Ok(value);
        }

        shift += 7;
    }

    Err(BinaryImageError::invalid_data(format!(
        "{context} 超过 64 位。"
    )))
}

pub(crate) fn read_sleb128(
    data: &[u8],
    cursor: &mut usize,
    end: usize,
    context: &str,
) -> Result<i64, BinaryImageError> {
    let mut value = 0u64;
    let mut shift = 0u32;
    let mut current;
    loop {
        if shift >= 64 {
            return Err(BinaryImageError::invalid_data(format!(
                "{context} 超过 64 位。"
            )));
        }

        current = read_byte(data, cursor, end, context)?;
        let payload = u64::from(current & 0x7F);
        if shift == 63 && payload != 0 && payload != 0x7F {
            return Err(BinaryImageError::invalid_data(format!(
                "{context} 溢出 64 位。"
            )));
        }

        value |= payload << shift;
        shift += 7;
        if current & 0x80 == 0 {
            break;
        }
    }

    if shift < 64 && current & 0x40 != 0 {
        value |= u64::MAX << shift;
    }

    Ok(value as i64)
}

pub(crate) fn add_signed(basis: u64, delta: i64) -> Result<u64, BinaryImageError> {
    if delta >= 0 {
        return basis
            .checked_add(delta as u64)
            .ok_or(BinaryImageError::Overflow);
    }

    let magnitude = delta.unsigned_abs();
    if magnitude > basis {
        return Err(BinaryImageError::invalid_data(
            "DW_EH_PE_pcrel 结果小于零。",
        ));
    }

    Ok(basis - magnitude)
}

pub(crate) fn warn(
    diagnostics: &mut Vec<DecompilerDiagnostic>,
    code: &str,
    message: impl Into<String>,
    address: Option<u64>,
) {
    let mut diagnostic =
        DecompilerDiagnostic::new(code, DiagnosticSeverity::Warning, message.into());
    diagnostic.address = address;
    diagnostics.push(diagnostic);
}
