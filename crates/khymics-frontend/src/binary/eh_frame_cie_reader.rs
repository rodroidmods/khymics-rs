//! Port of `Khymics.Decompiler/Binary/EhFrameCieReader.cs`.

use khymics_core::model::diagnostics::DecompilerDiagnostic;

use super::eh_frame_encoding::{
    OMIT_ENCODING, read_ascii_cstring, read_byte, read_sleb128, read_uleb128, skip_encoded_value,
    warn,
};
use super::eh_frame_models::EhFrameCie;
use super::error::BinaryImageError;

pub(crate) fn parse_cie(
    data: &[u8],
    entry_start: usize,
    content_start: usize,
    entry_end: usize,
    pointer_size: i32,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
    section_address: u64,
) -> Result<EhFrameCie, BinaryImageError> {
    let mut cursor = content_start;
    let version = read_byte(data, &mut cursor, entry_end, "CIE version")?;
    let augmentation = read_ascii_cstring(data, &mut cursor, entry_end, "CIE augmentation")?;
    if version != 1 && version != 3 && version != 4 {
        warn(
            diagnostics,
            "EH_CIE_VERSION",
            format!("暂不支持 CIE version {version}；相关 FDE 不作为事实。"),
            Some(section_address.wrapping_add(entry_start as u64)),
        );
        return Ok(EhFrameCie::new(
            entry_start as u64,
            version,
            augmentation,
            None,
            None,
        ));
    }

    if version == 4 {
        // DWARF 4 §6.4.1: CIE v4 has address_size and segment_selector_size bytes after
        // the augmentation.
        read_byte(data, &mut cursor, entry_end, "CIE v4 address_size")?;
        read_byte(data, &mut cursor, entry_end, "CIE v4 segment_selector_size")?;
    }

    read_uleb128(data, &mut cursor, entry_end, "CIE code alignment")?;
    read_sleb128(data, &mut cursor, entry_end, "CIE data alignment")?;
    if version == 1 {
        read_byte(data, &mut cursor, entry_end, "CIE return register")?;
    } else {
        read_uleb128(data, &mut cursor, entry_end, "CIE return register")?;
    }

    let mut encoding: Option<u8> = Some(0);
    let mut lsda_encoding: Option<u8> = None;
    if !augmentation.is_empty() && !augmentation.starts_with('z') {
        warn(
            diagnostics,
            "EH_CIE_AUGMENTATION",
            format!("CIE augmentation“{augmentation}”不带 z，字段位置不能可靠确定。"),
            Some(section_address.wrapping_add(entry_start as u64)),
        );
        encoding = None;
    } else if augmentation.starts_with('z') {
        let augmentation_length =
            read_uleb128(data, &mut cursor, entry_end, "CIE augmentation length")?;
        if augmentation_length > (entry_end - cursor) as u64 {
            return Err(BinaryImageError::invalid_data(
                "CIE augmentation data 越界。",
            ));
        }

        let augmentation_end = cursor + augmentation_length as usize;
        let mut unknown_augmentation = false;
        for &code in augmentation.as_bytes().iter().skip(1) {
            match code {
                b'L' => {
                    lsda_encoding = Some(read_byte(
                        data,
                        &mut cursor,
                        augmentation_end,
                        "CIE LSDA encoding",
                    )?);
                }
                b'P' => {
                    let personality_encoding = read_byte(
                        data,
                        &mut cursor,
                        augmentation_end,
                        "CIE personality encoding",
                    )?;
                    skip_encoded_value(
                        data,
                        &mut cursor,
                        augmentation_end,
                        personality_encoding,
                        pointer_size,
                    )?;
                }
                b'R' => {
                    encoding = Some(read_byte(
                        data,
                        &mut cursor,
                        augmentation_end,
                        "CIE FDE encoding",
                    )?);
                }
                // AArch64 Pointer Authentication B-key ('B') and MTE ('G') flags carry
                // no extra payload bytes.
                b'S' | b'B' | b'G' => {}
                _ => {
                    warn(
                        diagnostics,
                        "EH_CIE_AUGMENTATION",
                        format!(
                            "未知 CIE augmentation 字符“{}”；相关 FDE 不作为事实。",
                            code as char
                        ),
                        Some(section_address.wrapping_add(entry_start as u64)),
                    );
                    encoding = None;
                    cursor = augmentation_end;
                    unknown_augmentation = true;
                }
            }

            if unknown_augmentation {
                break;
            }
        }

        if cursor > augmentation_end {
            return Err(BinaryImageError::invalid_data(
                "CIE augmentation data 读取越界。",
            ));
        }
    }

    if encoding == Some(OMIT_ENCODING) {
        warn(
            diagnostics,
            "EH_FDE_OMIT",
            "CIE 声明省略 FDE 指针编码，无法建立函数边界。",
            Some(section_address.wrapping_add(entry_start as u64)),
        );
        encoding = None;
    }

    if lsda_encoding == Some(OMIT_ENCODING) {
        lsda_encoding = None;
    }

    Ok(EhFrameCie::new(
        entry_start as u64,
        version,
        augmentation,
        encoding,
        lsda_encoding,
    ))
}
