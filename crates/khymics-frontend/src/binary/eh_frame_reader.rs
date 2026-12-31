//! Port of `Khymics.Decompiler/Binary/EhFrameReader.cs`.

use std::collections::HashMap;

use khymics_core::model::diagnostics::DecompilerDiagnostic;

use super::eh_frame_cie_reader::parse_cie;
use super::eh_frame_encoding::{read_encoded_address, read_uleb128, warn};
use super::eh_frame_models::{EhFrameCie, EhFrameFde, EhFrameParseResult};
use super::elf_image::ElfImage;
use super::elf_models::ElfSectionType;
use super::error::BinaryImageError;

/// C# `EhFrameReader` static class (the reader half).
pub struct EhFrameReader;

impl EhFrameReader {
    pub fn parse(image: &ElfImage) -> Result<EhFrameParseResult, BinaryImageError> {
        let section = image.find_section(".eh_frame");
        let (section_address, data): (u64, &[u8]) = match section {
            Some(section)
                if section.section_type != ElfSectionType::NO_BITS && section.size > 0 =>
            {
                let data = image.read_section(section)?;
                (section.address, data)
            }
            _ => match try_locate_eh_frame_from_program_header(image) {
                Some((address, data)) => (address, data),
                None => return Ok(EhFrameParseResult::empty()),
            },
        };

        let mut diagnostics: Vec<DecompilerDiagnostic> = Vec::new();
        let mut cies: HashMap<usize, EhFrameCie> = HashMap::new();
        let mut fdes: Vec<EhFrameFde> = Vec::new();
        let mut position = 0usize;

        while position + 4 <= data.len() {
            let entry_start = position;
            let length = u32::from_le_bytes([
                data[position],
                data[position + 1],
                data[position + 2],
                data[position + 3],
            ]);
            position += 4;
            if length == 0 {
                break;
            }

            if length == u32::MAX {
                warn(
                    &mut diagnostics,
                    "EH_DWARF64",
                    ".eh_frame 出现 DWARF64 长度项；最小解析器不会猜测其布局。",
                    Some(section_address.wrapping_add(entry_start as u64)),
                );
                break;
            }

            if length > i32::MAX as u32 || length as usize > data.len() - position {
                warn(
                    &mut diagnostics,
                    "EH_TRUNCATED",
                    ".eh_frame 项长度越过节边界，后续项无法可靠定位。",
                    Some(section_address.wrapping_add(entry_start as u64)),
                );
                break;
            }

            let entry_end = position + length as usize;
            if entry_end - position < 4 {
                warn(
                    &mut diagnostics,
                    "EH_SHORT_ENTRY",
                    ".eh_frame 项短于 CIE/FDE 标识字段，已跳过。",
                    Some(section_address.wrapping_add(entry_start as u64)),
                );
                position = entry_end;
                continue;
            }

            let id_field = position;
            let cie_pointer = u32::from_le_bytes([
                data[id_field],
                data[id_field + 1],
                data[id_field + 2],
                data[id_field + 3],
            ]);
            let outcome = if cie_pointer == 0 {
                parse_cie(
                    data,
                    entry_start,
                    id_field + 4,
                    entry_end,
                    image.pointer_size(),
                    &mut diagnostics,
                    section_address,
                )
                .map(|cie| {
                    cies.insert(entry_start, cie);
                })
            } else {
                parse_fde(
                    data,
                    entry_start,
                    id_field,
                    cie_pointer,
                    entry_end,
                    section_address,
                    image,
                    &cies,
                    &mut fdes,
                    &mut diagnostics,
                )
            };

            match outcome {
                Ok(()) => {}
                Err(BinaryImageError::InvalidData(message)) => warn(
                    &mut diagnostics,
                    "EH_MALFORMED",
                    format!(".eh_frame 项无法确定：{message}"),
                    Some(section_address.wrapping_add(entry_start as u64)),
                ),
                Err(error @ BinaryImageError::Overflow) => warn(
                    &mut diagnostics,
                    "EH_MALFORMED",
                    format!(".eh_frame 项发生整数溢出：{error}"),
                    Some(section_address.wrapping_add(entry_start as u64)),
                ),
                Err(error) => return Err(error),
            }

            position = entry_end;
        }

        if position < data.len() && data[position..].iter().any(|&byte| byte != 0) {
            warn(
                &mut diagnostics,
                "EH_TRAILING_DATA",
                ".eh_frame 终止项之后仍有非零数据；未把它当作函数边界。",
                Some(section_address.wrapping_add(position as u64)),
            );
        }

        let mut cies: Vec<EhFrameCie> = cies.into_values().collect();
        cies.sort_by_key(|item| item.entry_offset);
        fdes.sort_by_key(|item| item.start_address);

        Ok(EhFrameParseResult::new(cies, fdes, diagnostics))
    }
}

/// Section-stripped fallback: read `eh_frame_ptr` from `PT_GNU_EH_FRAME`
/// (`.eh_frame_hdr`).
fn try_locate_eh_frame_from_program_header(image: &ElfImage) -> Option<(u64, &[u8])> {
    let hdr = image
        .eh_frame_header_segment
        .as_ref()
        .filter(|hdr| hdr.file_size >= 8)?;

    let header_length = std::cmp::min(hdr.file_size, 64) as i32;
    let header_bytes = image.read_file_bytes(hdr.file_offset, header_length).ok()?;
    if header_bytes[0] != 1 {
        return None;
    }

    let eh_frame_ptr_enc = header_bytes[1];
    let mut cursor = 4usize;
    let resolved_address = read_encoded_address(
        header_bytes,
        &mut cursor,
        header_bytes.len(),
        eh_frame_ptr_enc,
        image.pointer_size(),
        hdr.virtual_address.wrapping_add(4),
        image,
        None,
        Some(hdr.virtual_address),
    )
    .ok()?;

    let segment = image
        .load_segments
        .iter()
        .find(|segment| segment.contains_file_address(resolved_address))?;

    let remaining = segment.file_size - (resolved_address - segment.virtual_address);
    let available = std::cmp::min(remaining, i32::MAX as u64) as i32;
    let data = image.read_bytes(resolved_address, available).ok()?;
    Some((resolved_address, data))
}

#[allow(clippy::too_many_arguments)]
fn parse_fde(
    data: &[u8],
    entry_start: usize,
    id_field: usize,
    cie_pointer: u32,
    entry_end: usize,
    section_address: u64,
    image: &ElfImage,
    cies: &HashMap<usize, EhFrameCie>,
    fdes: &mut Vec<EhFrameFde>,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
) -> Result<(), BinaryImageError> {
    if cie_pointer as usize > id_field {
        return Err(BinaryImageError::invalid_data(
            "FDE 的 CIE 回指越过节起点。",
        ));
    }

    let cie_offset = id_field - cie_pointer as usize;
    let Some(cie) = cies.get(&cie_offset) else {
        warn(
            diagnostics,
            "EH_CIE_MISSING",
            format!("FDE 回指的 CIE 0x{cie_offset:X} 尚未确认，已跳过。"),
            Some(section_address.wrapping_add(entry_start as u64)),
        );
        return Ok(());
    };

    let Some(encoding) = cie.fde_pointer_encoding else {
        warn(
            diagnostics,
            "EH_FDE_ENCODING",
            "FDE 的指针编码未确认，已跳过该边界。",
            Some(section_address.wrapping_add(entry_start as u64)),
        );
        return Ok(());
    };

    let mut cursor = id_field + 4;
    let field_address = section_address.wrapping_add(cursor as u64);
    let start = read_encoded_address(
        data,
        &mut cursor,
        entry_end,
        encoding,
        image.pointer_size(),
        field_address,
        image,
        None,
        None,
    )?;

    let range_encoding = encoding & 0x0F;
    let range = read_encoded_address(
        data,
        &mut cursor,
        entry_end,
        range_encoding,
        image.pointer_size(),
        0,
        image,
        None,
        None,
    )?;

    let mut lsda: Option<u64> = None;
    if cie.augmentation.starts_with('z') {
        let augmentation_length =
            read_uleb128(data, &mut cursor, entry_end, "FDE augmentation length")?;
        if augmentation_length > (entry_end - cursor) as u64 {
            return Err(BinaryImageError::invalid_data(
                "FDE augmentation data 越界。",
            ));
        }

        let augmentation_end = cursor + augmentation_length as usize;

        // Only 'L' writes content in the FDE augmentation data ('P'/'R' appear only on
        // the CIE side), so with 'L' the first field is this function's LSDA pointer.
        if let Some(lsda_encoding) = cie.lsda_encoding {
            if cursor < augmentation_end {
                let lsda_field_address = section_address.wrapping_add(cursor as u64);
                let pointer = read_encoded_address(
                    data,
                    &mut cursor,
                    augmentation_end,
                    lsda_encoding,
                    image.pointer_size(),
                    lsda_field_address,
                    image,
                    None,
                    None,
                )?;
                if pointer != 0 {
                    lsda = Some(pointer);
                }
            }
        }
    }

    if range == 0 {
        return Ok(());
    }

    if range > u64::MAX - start {
        return Err(BinaryImageError::invalid_data("FDE 起点与范围相加溢出。"));
    }

    fdes.push(EhFrameFde::new(
        entry_start as u64,
        cie_offset as u64,
        start,
        range,
        lsda,
    ));
    Ok(())
}
