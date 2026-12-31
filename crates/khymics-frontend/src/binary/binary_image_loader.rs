//! Port of the `BinaryImageLoader` static class from
//! `Khymics.Decompiler/Binary/IBinaryImage.cs`.
//!
//! Auto-detects and loads ELF, PE/COFF (Windows) or Mach-O/Fat (iOS/macOS)
//! binary images by file magic.

use std::path::Path;

use super::binary_image::BinaryImage;
use super::elf_image::ElfImage;
use super::error::BinaryImageError;
use super::macho_image::MachOImage;
use super::pe_image::PeImage;

pub struct BinaryImageLoader;

impl BinaryImageLoader {
    pub fn load(path: &Path) -> Result<Box<dyn BinaryImage>, BinaryImageError> {
        if path.as_os_str().is_empty() {
            return Err(BinaryImageError::argument_out_of_range(
                "路径不能为空。 (Parameter 'path')",
            ));
        }

        let bytes = std::fs::read(path)?;
        let full_path = std::fs::canonicalize(path)?;
        Self::parse(&bytes, &full_path.to_string_lossy())
    }

    pub fn parse(data: &[u8], source_name: &str) -> Result<Box<dyn BinaryImage>, BinaryImageError> {
        if data.len() >= 4 && &data[..4] == b"\x7FELF" {
            return Ok(Box::new(ElfImage::parse(data, source_name)?));
        }

        if data.len() >= 2 && data[0] == b'M' && data[1] == b'Z' {
            return Ok(Box::new(PeImage::parse(data, source_name)?));
        }

        if data.len() >= 4 {
            let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
            if matches!(
                magic,
                0xFEED_FACF | 0xFEED_FACE | 0xBEBA_FECA | 0xCAFE_BABE | 0xBFBA_FECA | 0xCAFE_BABF
            ) {
                return Ok(Box::new(MachOImage::parse(data, source_name)?));
            }
        }

        Err(BinaryImageError::invalid_data(format!(
            "无法识别的二进制镜像格式：{source_name}。"
        )))
    }
}
