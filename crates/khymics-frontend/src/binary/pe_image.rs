//! Port of `Khymics.Decompiler/Binary/PeImage.cs`.
//!
//! Windows PE32 / PE32+ (`GameAssembly.dll`) native image parser implementing
//! [`BinaryImage`]: DOS/NT headers, section-table VA/RVA↔file-offset mapping, the
//! export table, the import table (IAT) and the base relocation table.

use std::path::Path;

use indexmap::IndexMap;
use khymics_core::model::diagnostics::DiagnosticBag;

use super::binary_image::{
    BinaryArchitecture, BinaryFormat, BinaryImage, BinarySectionRange, BinarySymbol,
};
use super::error::BinaryImageError;
use super::little_endian_view::LittleEndianView;

#[derive(Clone, Debug)]
struct PeSection {
    name: String,
    virtual_address: u64,
    virtual_size: u64,
    raw_offset: u64,
    raw_size: u64,
    characteristics: u32,
}

impl PeSection {
    fn is_readable(&self) -> bool {
        self.characteristics & 0x4000_0000 != 0
    }

    fn is_writable(&self) -> bool {
        self.characteristics & 0x8000_0000 != 0
    }

    fn is_executable(&self) -> bool {
        self.characteristics & 0x2000_0000 != 0
    }

    fn mapped_size(&self) -> u64 {
        std::cmp::max(self.virtual_size, self.raw_size)
    }
}

/// Parsed PE image.
pub struct PeImage {
    view: LittleEndianView,
    sections: Vec<PeSection>,
    imports_by_iat_slot: IndexMap<u64, String>,
    relocated_pointers: IndexMap<u64, u64>,
    symbols: Vec<BinarySymbol>,
    pub source_name: String,
    pub architecture: BinaryArchitecture,
    pub pointer_size: i32,
    pub image_base: u64,
    pub entry_point: u64,
    pub diagnostics: DiagnosticBag,
}

impl PeImage {
    fn new(data: Vec<u8>, source_name: String) -> Result<Self, BinaryImageError> {
        let view = LittleEndianView::from_bytes(data);
        if view.length() < 64 || view.u16(0, "MZ")? != 0x5A4D {
            return Err(BinaryImageError::invalid_data("文件 magic 不是 PE (MZ)。"));
        }

        let pe_offset = u64::from(view.u32(0x3C, "e_lfanew")?);
        if pe_offset.wrapping_add(24) > view.length() as u64
            || view.u32(pe_offset, "PE signature")? != 0x0000_4550
        {
            return Err(BinaryImageError::invalid_data("无效的 PE\\0\\0 签名。"));
        }

        let coff = pe_offset + 4;
        let machine = view.u16(coff, "COFF Machine")?;
        let architecture = match machine {
            0x014C => BinaryArchitecture::X86,
            0x8664 => BinaryArchitecture::X64,
            0x01C4 => BinaryArchitecture::Arm32,
            0xAA64 => BinaryArchitecture::AArch64,
            _ => BinaryArchitecture::Unknown,
        };
        let section_count = view.u16(coff + 2, "NumberOfSections")?;
        let optional_header_size = view.u16(coff + 16, "SizeOfOptionalHeader")?;
        let opt = coff + 20;
        let opt_magic = view.u16(opt, "OptionalHeader Magic")?;
        let is_pe64 = match opt_magic {
            0x020B => true,
            0x010B => false,
            _ => {
                return Err(BinaryImageError::invalid_data(format!(
                    "不支持的 PE OptionalHeader magic：0x{opt_magic:04X}。"
                )));
            }
        };
        let pointer_size = if is_pe64 { 8 } else { 4 };
        let image_base = if is_pe64 {
            view.u64(opt + 24, "ImageBase")?
        } else {
            u64::from(view.u32(opt + 28, "ImageBase")?)
        };
        let entry_rva = view.u32(opt + 16, "AddressOfEntryPoint")?;
        let entry_point = if entry_rva == 0 {
            0
        } else {
            image_base.wrapping_add(u64::from(entry_rva))
        };

        let min_optional_header: u64 = if is_pe64 { 112 } else { 96 };
        let data_dir_offset = opt + min_optional_header;
        let data_dir_count = if u64::from(optional_header_size) >= min_optional_header {
            if is_pe64 {
                view.u32(opt + 108, "NumberOfRvaAndSizes")?
            } else {
                view.u32(opt + 92, "NumberOfRvaAndSizes")?
            }
        } else {
            0u32
        };

        let section_table = opt + u64::from(optional_header_size);
        let mut sections = Vec::with_capacity(section_count as usize);
        for index in 0..section_count {
            let at = section_table + u64::from(index) * 40;
            let name_bytes = view.slice(at, 8, "Section Name")?;
            let zero = name_bytes.iter().position(|&byte| byte == 0);
            let name: String = match zero {
                Some(zero) => name_bytes[..zero]
                    .iter()
                    .map(|&byte| ascii_char(byte))
                    .collect(),
                None => name_bytes.iter().map(|&byte| ascii_char(byte)).collect(),
            };
            let virtual_size = view.u32(at.wrapping_add(8), "VirtualSize")?;
            let virtual_address = view.u32(at.wrapping_add(12), "VirtualAddress")?;
            let raw_size = view.u32(at.wrapping_add(16), "SizeOfRawData")?;
            let raw_offset = view.u32(at.wrapping_add(20), "PointerToRawData")?;
            let characteristics = view.u32(at.wrapping_add(36), "Characteristics")?;
            sections.push(PeSection {
                name,
                virtual_address: image_base.wrapping_add(u64::from(virtual_address)),
                virtual_size: u64::from(virtual_size),
                raw_offset: u64::from(raw_offset),
                raw_size: u64::from(raw_size),
                characteristics,
            });
        }

        let mut image = PeImage {
            view,
            sections,
            imports_by_iat_slot: IndexMap::new(),
            relocated_pointers: IndexMap::new(),
            symbols: Vec::new(),
            source_name,
            architecture,
            pointer_size,
            image_base,
            entry_point,
            diagnostics: DiagnosticBag::new(),
        };

        let optional_header_end = opt + u64::from(optional_header_size);
        let mut symbols: Vec<BinarySymbol> = Vec::new();
        if data_dir_count > 0 && data_dir_offset + 8 <= optional_header_end {
            image.parse_exports(
                image.view.u32(data_dir_offset, "Export RVA")?,
                image.view.u32(data_dir_offset + 4, "Export Size")?,
                &mut symbols,
            )?;
        }

        if data_dir_count > 1 && data_dir_offset + 16 <= optional_header_end {
            image.imports_by_iat_slot = image.parse_imports(
                image.view.u32(data_dir_offset + 8, "Import RVA")?,
                image.view.u32(data_dir_offset + 12, "Import Size")?,
                &mut symbols,
            )?;
        }

        if data_dir_count > 5 && data_dir_offset + 48 <= optional_header_end {
            image.relocated_pointers = image.parse_base_relocations(
                image.view.u32(data_dir_offset + 40, "Reloc RVA")?,
                image.view.u32(data_dir_offset + 44, "Reloc Size")?,
            )?;
        }

        image.symbols = symbols;
        Ok(image)
    }

    pub fn format(&self) -> BinaryFormat {
        BinaryFormat::Pe
    }

    pub fn architecture(&self) -> BinaryArchitecture {
        self.architecture
    }

    pub fn source_name(&self) -> &str {
        &self.source_name
    }

    pub fn pointer_size(&self) -> i32 {
        self.pointer_size
    }

    pub fn image_base(&self) -> u64 {
        self.image_base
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
                "PE 虚拟地址 0x{virtual_address:X}+0x{size:X} 不在任何节文件映射内。"
            )));
        };

        self.view.slice_memory(offset, size as u64, "PE 读取")
    }

    pub fn try_read_uint32(&self, virtual_address: u64) -> Option<u32> {
        let offset = self.try_map_range(virtual_address, 4)?;
        self.view.u32(offset, "PE u32").ok()
    }

    pub fn try_read_uint64(&self, virtual_address: u64) -> Option<u64> {
        let offset = self.try_map_range(virtual_address, 8)?;
        self.view.u64(offset, "PE u64").ok()
    }

    pub fn try_read_pointer(&self, virtual_address: u64) -> Option<u64> {
        if self.pointer_size == 8 {
            return self.try_read_uint64(virtual_address);
        }

        self.try_read_uint32(virtual_address).map(u64::from)
    }

    pub fn read_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        match self.try_read_pointer(virtual_address) {
            Some(value) => Ok(value),
            None => Err(BinaryImageError::invalid_data(format!(
                "无法读取 PE 指针 0x{virtual_address:X}。"
            ))),
        }
    }

    pub fn read_relocated_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        if let Some(target) = self.relocated_pointers.get(&virtual_address) {
            return Ok(*target);
        }

        Ok(self.try_read_pointer(virtual_address).unwrap_or(0))
    }

    pub fn try_read_cstring(&self, virtual_address: u64, maximum_bytes: i32) -> Option<String> {
        for section in &self.sections {
            if virtual_address >= section.virtual_address
                && virtual_address - section.virtual_address < section.raw_size
            {
                let off = section
                    .raw_offset
                    .wrapping_add(virtual_address - section.virtual_address);
                let end = std::cmp::min(
                    self.view.length() as u64,
                    section.raw_offset.wrapping_add(section.raw_size),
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
        self.sections.iter().any(|section| {
            virtual_address >= section.virtual_address
                && virtual_address - section.virtual_address < section.mapped_size()
                && section.is_readable()
                && !section.is_writable()
        })
    }

    pub fn try_get_relocation_target(&self, address: u64) -> Option<u64> {
        self.relocated_pointers.get(&address).copied()
    }

    pub fn try_get_import_for_got_slot(&self, address: u64) -> Option<String> {
        self.imports_by_iat_slot.get(&address).cloned()
    }

    pub fn find_named_section(&self, name: &str) -> Option<BinarySectionRange> {
        let section = self.sections.iter().find(|section| section.name == name)?;
        Some(BinarySectionRange::new(
            section.name.clone(),
            section.virtual_address,
            section.mapped_size(),
            section.is_readable(),
            section.is_writable(),
            section.is_executable(),
        ))
    }

    fn try_map_range(&self, virtual_address: u64, size: u64) -> Option<u64> {
        for section in &self.sections {
            if virtual_address < section.virtual_address {
                continue;
            }

            let delta = virtual_address - section.virtual_address;
            if delta > section.raw_size || size > section.raw_size - delta {
                continue;
            }

            let Some(off) = section.raw_offset.checked_add(delta) else {
                continue;
            };

            let view_len = self.view.length() as u64;
            if off <= view_len && size <= view_len - off {
                return Some(off);
            }
        }

        None
    }

    fn parse_exports(
        &self,
        rva: u32,
        size: u32,
        symbols: &mut Vec<BinarySymbol>,
    ) -> Result<(), BinaryImageError> {
        if rva == 0 || size < 40 {
            return Ok(());
        }

        let Some(dir_off) = self.try_map_range(self.image_base.wrapping_add(u64::from(rva)), 40)
        else {
            return Ok(());
        };

        let num_functions = self
            .view
            .u32(dir_off.wrapping_add(20), "NumberOfFunctions")?;
        let num_names = self.view.u32(dir_off.wrapping_add(24), "NumberOfNames")?;
        let funcs_rva = self
            .view
            .u32(dir_off.wrapping_add(28), "AddressOfFunctions")?;
        let names_rva = self.view.u32(dir_off.wrapping_add(32), "AddressOfNames")?;
        let ords_rva = self
            .view
            .u32(dir_off.wrapping_add(36), "AddressOfNameOrdinals")?;
        let limit = std::cmp::min(num_names, 200_000u32);
        for index in 0..limit {
            let name_rva_va = self
                .image_base
                .wrapping_add(u64::from(names_rva.wrapping_add(index.wrapping_mul(4))));
            let Some(name_rva) = self.try_read_uint32(name_rva_va) else {
                break;
            };

            let ord_va = self
                .image_base
                .wrapping_add(u64::from(ords_rva.wrapping_add(index.wrapping_mul(2))));
            let Some(ord_off) = self.try_map_range(ord_va, 2) else {
                break;
            };

            let ord = self.view.u16(ord_off, "Export ordinal")?;
            if u32::from(ord) >= num_functions {
                continue;
            }

            let func_va = self
                .image_base
                .wrapping_add(u64::from(funcs_rva).wrapping_add(u64::from(ord) * 4));
            let Some(func_rva) = self.try_read_uint32(func_va) else {
                continue;
            };

            if let Some(name) = self.try_read_cstring(
                self.image_base.wrapping_add(u64::from(name_rva)),
                super::binary_image::DEFAULT_MAX_CSTRING_BYTES,
            ) {
                if !name.is_empty() {
                    symbols.push(BinarySymbol::with_imported(
                        name,
                        self.image_base.wrapping_add(u64::from(func_rva)),
                        0,
                        false,
                    ));
                }
            }
        }

        Ok(())
    }

    fn parse_imports(
        &self,
        rva: u32,
        size: u32,
        symbols: &mut Vec<BinarySymbol>,
    ) -> Result<IndexMap<u64, String>, BinaryImageError> {
        let mut imports: IndexMap<u64, String> = IndexMap::new();
        if rva == 0 || size < 20 {
            return Ok(imports);
        }

        let mut delta = 0u64;
        while delta + 20 <= u64::from(size) {
            let Some(desc_off) = self.try_map_range(
                self.image_base
                    .wrapping_add(u64::from(rva))
                    .wrapping_add(delta),
                20,
            ) else {
                break;
            };

            let ilt_rva = self.view.u32(desc_off, "OriginalFirstThunk")?;
            let iat_rva = self.view.u32(desc_off.wrapping_add(16), "FirstThunk")?;
            if ilt_rva == 0 && iat_rva == 0 {
                break;
            }

            let lookup_rva = if ilt_rva != 0 { ilt_rva } else { iat_rva };
            let stride = self.pointer_size as u64;
            let ordinal_flag: u64 = if self.pointer_size == 8 {
                1u64 << 63
            } else {
                1u64 << 31
            };
            for index in 0..65536u64 {
                let Some(entry) = self.try_read_pointer(
                    self.image_base
                        .wrapping_add(u64::from(lookup_rva))
                        .wrapping_add(index * stride),
                ) else {
                    break;
                };
                if entry == 0 {
                    break;
                }

                if entry & ordinal_flag != 0 {
                    continue;
                }

                let hint_name_va = self.image_base.wrapping_add(entry & 0x7FFF_FFFF);
                if let Some(name) = self.try_read_cstring(
                    hint_name_va.wrapping_add(2),
                    super::binary_image::DEFAULT_MAX_CSTRING_BYTES,
                ) {
                    if !name.is_empty() {
                        let slot_va = self
                            .image_base
                            .wrapping_add(u64::from(iat_rva))
                            .wrapping_add(index * stride);
                        imports.insert(slot_va, name.clone());
                        symbols.push(BinarySymbol::with_imported(name, slot_va, 0, true));
                    }
                }
            }

            delta += 20;
        }

        Ok(imports)
    }

    fn parse_base_relocations(
        &self,
        rva: u32,
        size: u32,
    ) -> Result<IndexMap<u64, u64>, BinaryImageError> {
        let mut relocated: IndexMap<u64, u64> = IndexMap::new();
        if rva == 0 || size < 8 {
            return Ok(relocated);
        }

        let mut pos = 0u64;
        while pos + 8 <= u64::from(size) {
            let Some(block_off) = self.try_map_range(
                self.image_base
                    .wrapping_add(u64::from(rva))
                    .wrapping_add(pos),
                8,
            ) else {
                break;
            };

            let page_rva = self.view.u32(block_off, "Reloc PageRVA")?;
            let block_size = self
                .view
                .u32(block_off.wrapping_add(4), "Reloc BlockSize")?;
            if block_size < 8 || pos + u64::from(block_size) > u64::from(size) {
                break;
            }

            let count = (block_size - 8) / 2;
            for index in 0..count {
                let Some(entry_off) = self.try_map_range(
                    self.image_base
                        .wrapping_add(u64::from(rva))
                        .wrapping_add(pos)
                        .wrapping_add(8)
                        .wrapping_add(u64::from(index) * 2),
                    2,
                ) else {
                    break;
                };

                let entry = self.view.u16(entry_off, "Reloc Entry")?;
                let kind = entry >> 12;
                let off = entry & 0x0FFF;
                // IMAGE_REL_BASED_HIGHLOW (3) / IMAGE_REL_BASED_DIR64 (10)
                if kind == 3 || kind == 10 {
                    let slot_va = self
                        .image_base
                        .wrapping_add(u64::from(page_rva))
                        .wrapping_add(u64::from(off));
                    if let Some(target) = self.try_read_pointer(slot_va) {
                        relocated.insert(slot_va, target);
                    }
                }
            }

            pos += u64::from(block_size);
        }

        Ok(relocated)
    }
}

impl BinaryImage for PeImage {
    fn format(&self) -> BinaryFormat {
        PeImage::format(self)
    }

    fn architecture(&self) -> BinaryArchitecture {
        PeImage::architecture(self)
    }

    fn source_name(&self) -> &str {
        PeImage::source_name(self)
    }

    fn pointer_size(&self) -> i32 {
        PeImage::pointer_size(self)
    }

    fn entry_point(&self) -> u64 {
        PeImage::entry_point(self)
    }

    fn diagnostics(&self) -> &DiagnosticBag {
        &self.diagnostics
    }

    fn read_bytes(&self, virtual_address: u64, size: i32) -> Result<&[u8], BinaryImageError> {
        PeImage::read_bytes(self, virtual_address, size)
    }

    fn try_read_uint32(&self, virtual_address: u64) -> Option<u32> {
        PeImage::try_read_uint32(self, virtual_address)
    }

    fn try_read_uint64(&self, virtual_address: u64) -> Option<u64> {
        PeImage::try_read_uint64(self, virtual_address)
    }

    fn try_read_pointer(&self, virtual_address: u64) -> Option<u64> {
        PeImage::try_read_pointer(self, virtual_address)
    }

    fn read_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        PeImage::read_pointer(self, virtual_address)
    }

    fn read_relocated_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        PeImage::read_relocated_pointer(self, virtual_address)
    }

    fn try_read_cstring(&self, virtual_address: u64, maximum_bytes: i32) -> Option<String> {
        PeImage::try_read_cstring(self, virtual_address, maximum_bytes)
    }

    fn try_virtual_address_to_file_offset(&self, virtual_address: u64) -> Option<u64> {
        PeImage::try_virtual_address_to_file_offset(self, virtual_address)
    }

    fn is_read_only_virtual_address(&self, virtual_address: u64) -> bool {
        PeImage::is_read_only_virtual_address(self, virtual_address)
    }

    fn try_get_relocation_target(&self, address: u64) -> Option<u64> {
        PeImage::try_get_relocation_target(self, address)
    }

    fn try_get_import_for_got_slot(&self, address: u64) -> Option<String> {
        PeImage::try_get_import_for_got_slot(self, address)
    }

    fn find_named_section(&self, name: &str) -> Option<BinarySectionRange> {
        PeImage::find_named_section(self, name)
    }

    fn symbols(&self) -> Vec<BinarySymbol> {
        PeImage::symbols(self)
    }
}

fn ascii_char(byte: u8) -> char {
    if byte < 0x80 { byte as char } else { '?' }
}

fn negative_size(size: i32) -> BinaryImageError {
    BinaryImageError::argument_out_of_range(format!(
        "size ('{size}') must be a non-negative value. (Parameter 'size')"
    ))
}
