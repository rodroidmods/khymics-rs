//! Port of `Khymics.Decompiler/Binary/MachOImage.cs`.
//!
//! iOS / macOS Mach-O 64-bit and Fat Universal (`UnityFramework`) image parser
//! implementing [`BinaryImage`]: Fat slice selection (prefer AArch64, then X64),
//! `LC_SEGMENT_64`, section table, `LC_SYMTAB` and `LC_MAIN`.

use std::path::Path;

use khymics_core::model::diagnostics::DiagnosticBag;

use super::binary_image::{
    BinaryArchitecture, BinaryFormat, BinaryImage, BinarySectionRange, BinarySymbol,
};
use super::error::BinaryImageError;
use super::little_endian_view::LittleEndianView;

const MAGIC64: u32 = 0xFEED_FACF;
const FAT_MAGIC_BE: u32 = 0xCAFE_BABE;
const FAT_MAGIC_LE: u32 = 0xBEBA_FECA;
const LC_SYMTAB: u32 = 0x02;
const LC_SEGMENT64: u32 = 0x19;
const LC_MAIN: u32 = 0x8000_0028;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;
const CPU_TYPE_X64: u32 = 0x0100_0007;

#[derive(Clone, Debug)]
struct MachOSegment {
    #[allow(dead_code)] // faithful record of the segment name; not yet read
    name: String,
    virtual_address: u64,
    virtual_size: u64,
    file_offset: u64,
    file_size: u64,
    init_prot: u32,
}

impl MachOSegment {
    fn is_readable(&self) -> bool {
        self.init_prot & 1 != 0
    }

    fn is_writable(&self) -> bool {
        self.init_prot & 2 != 0
    }

    fn is_executable(&self) -> bool {
        self.init_prot & 4 != 0
    }
}

/// Parsed Mach-O image.
pub struct MachOImage {
    view: LittleEndianView,
    segments: Vec<MachOSegment>,
    sections: Vec<BinarySectionRange>,
    symbols: Vec<BinarySymbol>,
    pub source_name: String,
    pub architecture: BinaryArchitecture,
    pub entry_point: u64,
    pub diagnostics: DiagnosticBag,
}

impl MachOImage {
    fn new(raw: Vec<u8>, source_name: String) -> Result<Self, BinaryImageError> {
        let view = LittleEndianView::from_bytes(unwrap_fat_slice(raw));
        if view.length() < 32 || view.u32(0, "Mach-O magic")? != MAGIC64 {
            return Err(BinaryImageError::invalid_data(
                "当前 Mach-O 解析器仅接受 64 位 little-endian Mach-O（或含 64 位切片的 Fat 镜像）。",
            ));
        }

        let cpu_type = view.u32(4, "cputype")?;
        let architecture = match cpu_type {
            CPU_TYPE_ARM64 => BinaryArchitecture::AArch64,
            CPU_TYPE_X64 => BinaryArchitecture::X64,
            _ => BinaryArchitecture::Unknown,
        };
        let ncmds = view.u32(16, "ncmds")?;
        let sizeofcmds = view.u32(20, "sizeofcmds")?;

        let mut segments: Vec<MachOSegment> = Vec::new();
        let mut sections: Vec<BinarySectionRange> = Vec::new();
        let mut symbols: Vec<BinarySymbol> = Vec::new();

        let mut cmd_offset = 32u64;
        let cmd_end = std::cmp::min(view.length() as u64, 32 + u64::from(sizeofcmds));
        let mut text_vm_addr = 0u64;
        let mut main_entry_offset = 0u64;
        let mut symtab: Option<(u32, u32, u32, u32)> = None;

        let mut command = 0u32;
        while command < ncmds && cmd_offset + 8 <= cmd_end {
            let cmd = view.u32(cmd_offset, "load_command.cmd")?;
            let cmd_size = view.u32(cmd_offset.wrapping_add(4), "load_command.cmdsize")?;
            if cmd_size < 8 || cmd_offset + u64::from(cmd_size) > cmd_end {
                break;
            }

            if cmd == LC_SEGMENT64 && cmd_size >= 72 {
                let seg_name = read_fixed_ascii(&view, cmd_offset + 8, 16)?;
                let vm_addr = view.u64(cmd_offset.wrapping_add(24), "vmaddr")?;
                let vm_size = view.u64(cmd_offset.wrapping_add(32), "vmsize")?;
                let file_off = view.u64(cmd_offset.wrapping_add(40), "fileoff")?;
                let file_size = view.u64(cmd_offset.wrapping_add(48), "filesize")?;
                let init_prot = view.u32(cmd_offset.wrapping_add(60), "initprot")?;
                let nsects = view.u32(cmd_offset.wrapping_add(64), "nsects")?;
                let seg = MachOSegment {
                    name: seg_name.clone(),
                    virtual_address: vm_addr,
                    virtual_size: vm_size,
                    file_offset: file_off,
                    file_size,
                    init_prot,
                };
                segments.push(seg.clone());
                if seg_name == "__TEXT" {
                    text_vm_addr = vm_addr;
                }

                let mut sec_off = cmd_offset + 72;
                let mut section_index = 0u32;
                while section_index < nsects && sec_off + 80 <= cmd_offset + u64::from(cmd_size) {
                    let sec_name = read_fixed_ascii(&view, sec_off, 16)?;
                    let sec_addr = view.u64(sec_off.wrapping_add(32), "sect.addr")?;
                    let sec_size = view.u64(sec_off.wrapping_add(40), "sect.size")?;
                    sections.push(BinarySectionRange::new(
                        sec_name,
                        sec_addr,
                        sec_size,
                        seg.is_readable(),
                        seg.is_writable(),
                        seg.is_executable(),
                    ));
                    section_index += 1;
                    sec_off += 80;
                }
            } else if cmd == LC_SYMTAB && cmd_size >= 24 {
                symtab = Some((
                    view.u32(cmd_offset.wrapping_add(8), "symoff")?,
                    view.u32(cmd_offset.wrapping_add(12), "nsyms")?,
                    view.u32(cmd_offset.wrapping_add(16), "stroff")?,
                    view.u32(cmd_offset.wrapping_add(20), "strsize")?,
                ));
            } else if cmd == LC_MAIN && cmd_size >= 16 {
                main_entry_offset = view.u64(cmd_offset.wrapping_add(8), "entryoff")?;
            }

            cmd_offset += u64::from(cmd_size);
            command += 1;
        }

        let entry_point = if main_entry_offset != 0 {
            text_vm_addr.wrapping_add(main_entry_offset)
        } else {
            0
        };

        if let Some((sym_off, n_syms, str_off, str_size)) = symtab {
            if u64::from(sym_off) < view.length() as u64
                && u64::from(str_off) < view.length() as u64
            {
                let str_end = std::cmp::min(
                    view.length() as u64,
                    u64::from(str_off).wrapping_add(u64::from(str_size)),
                );
                let limit = std::cmp::min(n_syms, 500_000u32);
                for index in 0..limit {
                    let nlist_off = u64::from(sym_off) + u64::from(index) * 16;
                    if nlist_off + 16 > view.length() as u64 {
                        break;
                    }

                    let strx = view.u32(nlist_off, "n_strx")?;
                    let n_type = view.u8(nlist_off.wrapping_add(4), "n_type")?;
                    let n_value = view.u64(nlist_off.wrapping_add(8), "n_value")?;
                    if strx == 0 || (n_type & 0xE0) != 0 {
                        continue;
                    }

                    let str_pos = u64::from(str_off).wrapping_add(u64::from(strx));
                    if str_pos < str_end {
                        if let Some(name) = view
                            .try_read_utf8_cstring(str_pos, str_end, 4096)
                            .ok()
                            .flatten()
                        {
                            if !name.is_empty() {
                                symbols.push(BinarySymbol::with_imported(
                                    name,
                                    n_value,
                                    0,
                                    n_value == 0,
                                ));
                            }
                        }
                    }
                }
            }
        }

        Ok(MachOImage {
            view,
            segments,
            sections,
            symbols,
            source_name,
            architecture,
            entry_point,
            diagnostics: DiagnosticBag::new(),
        })
    }

    pub fn format(&self) -> BinaryFormat {
        BinaryFormat::MachO
    }

    pub fn architecture(&self) -> BinaryArchitecture {
        self.architecture
    }

    pub fn source_name(&self) -> &str {
        &self.source_name
    }

    pub fn pointer_size(&self) -> i32 {
        8
    }

    pub fn entry_point(&self) -> u64 {
        self.entry_point
    }

    pub fn diagnostics(&self) -> &DiagnosticBag {
        &self.diagnostics
    }

    pub fn symbols(&self) -> Vec<BinarySymbol> {
        self.symbols.clone()
    }

    /// C# `Load(string path)`.
    pub fn load(path: &Path) -> Result<Self, BinaryImageError> {
        let data = std::fs::read(path)?;
        let full_path = std::fs::canonicalize(path)?;
        Self::new(data, full_path.to_string_lossy().into_owned())
    }

    /// C# `Parse(ReadOnlyMemory<byte> data, string sourceName = "<memory>")`.
    pub fn parse(data: &[u8], source_name: &str) -> Result<Self, BinaryImageError> {
        Self::new(data.to_vec(), source_name.to_owned())
    }

    pub fn read_bytes(&self, virtual_address: u64, size: i32) -> Result<&[u8], BinaryImageError> {
        if size < 0 {
            return Err(negative_size(size));
        }

        let Some(offset) = self.try_map_range(virtual_address, size as u64) else {
            return Err(BinaryImageError::invalid_data(format!(
                "Mach-O 虚拟地址 0x{virtual_address:X}+0x{size:X} 不在任何 LC_SEGMENT_64 映射内。"
            )));
        };

        self.view.slice_memory(offset, size as u64, "Mach-O 读取")
    }

    pub fn try_read_uint32(&self, virtual_address: u64) -> Option<u32> {
        let offset = self.try_map_range(virtual_address, 4)?;
        self.view.u32(offset, "Mach-O u32").ok()
    }

    pub fn try_read_uint64(&self, virtual_address: u64) -> Option<u64> {
        let offset = self.try_map_range(virtual_address, 8)?;
        self.view.u64(offset, "Mach-O u64").ok()
    }

    pub fn try_read_pointer(&self, virtual_address: u64) -> Option<u64> {
        self.try_read_uint64(virtual_address)
    }

    pub fn read_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        match self.try_read_uint64(virtual_address) {
            Some(value) => Ok(value),
            None => Err(BinaryImageError::invalid_data(format!(
                "无法读取 Mach-O 指针 0x{virtual_address:X}。"
            ))),
        }
    }

    pub fn read_relocated_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        Ok(self.try_read_uint64(virtual_address).unwrap_or(0))
    }

    pub fn try_read_cstring(&self, virtual_address: u64, maximum_bytes: i32) -> Option<String> {
        for segment in &self.segments {
            if virtual_address >= segment.virtual_address
                && virtual_address - segment.virtual_address < segment.file_size
            {
                let off = segment
                    .file_offset
                    .wrapping_add(virtual_address - segment.virtual_address);
                let end = std::cmp::min(
                    self.view.length() as u64,
                    segment.file_offset.wrapping_add(segment.file_size),
                );
                return self
                    .view
                    .try_read_utf8_cstring(off, end, maximum_bytes)
                    .ok()
                    .flatten();
            }
        }

        None
    }

    pub fn try_virtual_address_to_file_offset(&self, virtual_address: u64) -> Option<u64> {
        self.try_map_range(virtual_address, 1)
    }

    pub fn is_read_only_virtual_address(&self, virtual_address: u64) -> bool {
        self.segments.iter().any(|segment| {
            virtual_address >= segment.virtual_address
                && virtual_address - segment.virtual_address < segment.virtual_size
                && segment.is_readable()
                && !segment.is_writable()
        })
    }

    pub fn try_get_relocation_target(&self, _address: u64) -> Option<u64> {
        None
    }

    pub fn try_get_import_for_got_slot(&self, _address: u64) -> Option<String> {
        None
    }

    pub fn find_named_section(&self, name: &str) -> Option<BinarySectionRange> {
        self.sections
            .iter()
            .find(|section| section.name == name)
            .cloned()
    }

    fn try_map_range(&self, virtual_address: u64, size: u64) -> Option<u64> {
        for segment in &self.segments {
            if virtual_address < segment.virtual_address {
                continue;
            }

            let delta = virtual_address - segment.virtual_address;
            if delta > segment.file_size || size > segment.file_size - delta {
                continue;
            }

            let Some(off) = segment.file_offset.checked_add(delta) else {
                continue;
            };

            let view_len = self.view.length() as u64;
            if off <= view_len && size <= view_len - off {
                return Some(off);
            }
        }

        None
    }
}

impl BinaryImage for MachOImage {
    fn format(&self) -> BinaryFormat {
        MachOImage::format(self)
    }

    fn architecture(&self) -> BinaryArchitecture {
        MachOImage::architecture(self)
    }

    fn source_name(&self) -> &str {
        MachOImage::source_name(self)
    }

    fn pointer_size(&self) -> i32 {
        MachOImage::pointer_size(self)
    }

    fn entry_point(&self) -> u64 {
        MachOImage::entry_point(self)
    }

    fn diagnostics(&self) -> &DiagnosticBag {
        &self.diagnostics
    }

    fn read_bytes(&self, virtual_address: u64, size: i32) -> Result<&[u8], BinaryImageError> {
        MachOImage::read_bytes(self, virtual_address, size)
    }

    fn try_read_uint32(&self, virtual_address: u64) -> Option<u32> {
        MachOImage::try_read_uint32(self, virtual_address)
    }

    fn try_read_uint64(&self, virtual_address: u64) -> Option<u64> {
        MachOImage::try_read_uint64(self, virtual_address)
    }

    fn try_read_pointer(&self, virtual_address: u64) -> Option<u64> {
        MachOImage::try_read_pointer(self, virtual_address)
    }

    fn read_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        MachOImage::read_pointer(self, virtual_address)
    }

    fn read_relocated_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        MachOImage::read_relocated_pointer(self, virtual_address)
    }

    fn try_read_cstring(&self, virtual_address: u64, maximum_bytes: i32) -> Option<String> {
        MachOImage::try_read_cstring(self, virtual_address, maximum_bytes)
    }

    fn try_virtual_address_to_file_offset(&self, virtual_address: u64) -> Option<u64> {
        MachOImage::try_virtual_address_to_file_offset(self, virtual_address)
    }

    fn is_read_only_virtual_address(&self, virtual_address: u64) -> bool {
        MachOImage::is_read_only_virtual_address(self, virtual_address)
    }

    fn try_get_relocation_target(&self, address: u64) -> Option<u64> {
        MachOImage::try_get_relocation_target(self, address)
    }

    fn try_get_import_for_got_slot(&self, address: u64) -> Option<String> {
        MachOImage::try_get_import_for_got_slot(self, address)
    }

    fn find_named_section(&self, name: &str) -> Option<BinarySectionRange> {
        MachOImage::find_named_section(self, name)
    }

    fn symbols(&self) -> Vec<BinarySymbol> {
        MachOImage::symbols(self)
    }
}

fn read_fixed_ascii(
    view: &LittleEndianView,
    offset: u64,
    max_len: usize,
) -> Result<String, BinaryImageError> {
    let bytes = view.slice(offset, max_len as u64, "Mach-O fixed ascii")?;
    let zero = bytes.iter().position(|&byte| byte == 0);
    let text = match zero {
        Some(zero) => &bytes[..zero],
        None => bytes,
    };
    Ok(text
        .iter()
        .map(|&byte| if byte < 0x80 { byte as char } else { '?' })
        .collect())
}

fn unwrap_fat_slice(raw: Vec<u8>) -> Vec<u8> {
    if raw.len() < 8 {
        return raw;
    }

    let magic = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if magic != FAT_MAGIC_LE && magic != FAT_MAGIC_BE {
        return raw;
    }

    let nfat = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let mut fallback: Option<(u32, u32)> = None;
    let mut index = 0u32;
    while index < nfat && (8 + u64::from(index + 1) * 20) <= raw.len() as u64 {
        let at = 8 + index as usize * 20;
        let cpu = u32::from_be_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
        let offset = u32::from_be_bytes([raw[at + 8], raw[at + 9], raw[at + 10], raw[at + 11]]);
        let size = u32::from_be_bytes([raw[at + 12], raw[at + 13], raw[at + 14], raw[at + 15]]);
        if u64::from(offset) + u64::from(size) > raw.len() as u64 {
            index += 1;
            continue;
        }

        if cpu == CPU_TYPE_ARM64 {
            let end = (u64::from(offset) + u64::from(size)) as usize;
            return raw[offset as usize..end].to_vec();
        }

        if cpu == CPU_TYPE_X64 || fallback.is_none() {
            fallback = Some((offset, size));
        }

        index += 1;
    }

    match fallback {
        Some((offset, size)) => {
            let end = (u64::from(offset) + u64::from(size)) as usize;
            raw[offset as usize..end].to_vec()
        }
        None => raw,
    }
}

fn negative_size(size: i32) -> BinaryImageError {
    BinaryImageError::argument_out_of_range(format!(
        "size ('{size}') must be a non-negative value. (Parameter 'size')"
    ))
}
