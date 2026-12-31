//! Port of `Khymics.Decompiler/Binary/ElfImage.cs`.
//!
//! The C# type is a `partial class` split over seven files. Rust allows
//! `impl ElfImage` blocks in any module of the same crate, so the struct and its
//! constructor live here while parsing, native indexes, PLT decoding and file
//! reads extend it from their own modules.

use std::path::Path;

use khymics_core::model::diagnostics::DiagnosticBag;

use super::binary_image::{
    BinaryArchitecture, BinaryFormat, BinaryImage, BinarySectionRange, BinarySymbol,
};
use super::elf_image_parsing::HeaderLayout;
use super::elf_models::{
    ElfAddressRange, ElfClass, ElfLoadSegment, ElfMachine, ElfRelocation, ElfSection,
    ElfSectionType, ElfSymbol,
};
use super::error::{BinaryImageError, checked_int};
use super::little_endian_view::LittleEndianView;

/// Parsed ELF image.
pub struct ElfImage {
    pub(crate) view: LittleEndianView,
    pub source_name: String,
    pub class: ElfClass,
    pub machine: ElfMachine,
    pub entry_point: u64,
    pub load_segments: Vec<ElfLoadSegment>,
    pub dynamic_segment: Option<ElfLoadSegment>,
    pub eh_frame_header_segment: Option<ElfLoadSegment>,
    pub relro_segment: Option<ElfLoadSegment>,
    pub sections: Vec<ElfSection>,
    pub diagnostics: DiagnosticBag,
    // Fields declared by `ElfNativeIndexes.cs`.
    pub dynamic_symbols: Vec<ElfSymbol>,
    pub static_symbols: Vec<ElfSymbol>,
    pub relocations: Vec<ElfRelocation>,
    pub plt_relocations: Vec<ElfRelocation>,
    pub got_ranges: Vec<ElfAddressRange>,
    pub plt_range: Option<ElfAddressRange>,
    pub plt_ranges: Vec<ElfAddressRange>,
    pub relocations_by_offset: khymics_core::FxIndexMap<u64, ElfRelocation>,
    pub imports_by_got_slot: khymics_core::FxIndexMap<u64, String>,
}

impl ElfImage {
    fn new(data: Vec<u8>, source_name: String) -> Result<Self, BinaryImageError> {
        let view = LittleEndianView::from_bytes(data);
        let mut image = ElfImage {
            view,
            source_name,
            class: ElfClass::Invalid,
            machine: ElfMachine::Unknown,
            entry_point: 0,
            load_segments: Vec::new(),
            dynamic_segment: None,
            eh_frame_header_segment: None,
            relro_segment: None,
            sections: Vec::new(),
            diagnostics: DiagnosticBag::new(),
            dynamic_symbols: Vec::new(),
            static_symbols: Vec::new(),
            relocations: Vec::new(),
            plt_relocations: Vec::new(),
            got_ranges: Vec::new(),
            plt_range: None,
            plt_ranges: Vec::new(),
            relocations_by_offset: khymics_core::FxIndexMap::default(),
            imports_by_got_slot: khymics_core::FxIndexMap::default(),
        };

        image.validate_identification()?;
        image.class = ElfClass::from_u8(image.view.u8(4, "ELF class")?);
        image.machine = Self::parse_machine(image.view.u16(18, "ELF machine")?)?;
        image.validate_header_version()?;
        image.validate_machine_class()?;

        let header = image.read_header_layout()?;
        image.entry_point = header.entry_point;
        image.load_segments = image.parse_load_segments(&header)?;
        image.sections = image.parse_sections(&header)?;
        image.build_native_indexes()?;

        Ok(image)
    }

    pub fn format(&self) -> BinaryFormat {
        BinaryFormat::Elf
    }

    pub fn architecture(&self) -> BinaryArchitecture {
        match self.machine {
            ElfMachine::Arm => BinaryArchitecture::Arm32,
            ElfMachine::AArch64 => BinaryArchitecture::AArch64,
            ElfMachine::X86 => BinaryArchitecture::X86,
            ElfMachine::X64 => BinaryArchitecture::X64,
            ElfMachine::RiscV => {
                if self.class == ElfClass::Elf64 {
                    BinaryArchitecture::RiscV64
                } else {
                    BinaryArchitecture::RiscV32
                }
            }
            ElfMachine::Unknown => BinaryArchitecture::Unknown,
        }
    }

    pub fn source_name(&self) -> &str {
        &self.source_name
    }

    pub fn pointer_size(&self) -> i32 {
        if self.class == ElfClass::Elf64 { 8 } else { 4 }
    }

    /// Clears the Thumb bit (bit 0) of a code address on `EM_ARM` images:
    /// IL2CPP method pointers on arm32 carry the Thumb bit for T32 functions
    /// while branch targets and instruction addresses are even.
    pub fn normalize_code_address(&self, address: u64) -> u64 {
        if self.machine == ElfMachine::Arm {
            address & !1
        } else {
            address
        }
    }

    pub fn entry_point(&self) -> u64 {
        self.entry_point
    }

    pub fn diagnostics(&self) -> &DiagnosticBag {
        &self.diagnostics
    }

    pub fn find_named_section(&self, name: &str) -> Option<BinarySectionRange> {
        let section = self.find_section(name)?;
        Some(BinarySectionRange::new(
            section.name.clone(),
            section.address,
            section.size,
            section.flags & 0x2 != 0,
            section.flags & 0x1 != 0,
            section.flags & 0x4 != 0,
        ))
    }

    pub fn symbols(&self) -> Vec<BinarySymbol> {
        self.dynamic_symbols
            .iter()
            .chain(self.static_symbols.iter())
            .map(|symbol| {
                BinarySymbol::with_imported(
                    symbol.name.clone(),
                    symbol.value,
                    symbol.size,
                    symbol.value == 0,
                )
            })
            .collect()
    }

    /// C# `Load(string path)`.
    pub fn load(path: &Path) -> Result<Self, BinaryImageError> {
        if path.as_os_str().is_empty() {
            return Err(BinaryImageError::argument_out_of_range(
                "路径不能为空。 (Parameter 'path')",
            ));
        }

        // The array read from disk belongs solely to this image and is not copied:
        // on a large image that would be another hundred-megabyte temporary.
        let data = std::fs::read(path)?;
        let full_path = std::fs::canonicalize(path)?;
        Self::new(data, full_path.to_string_lossy().into_owned())
    }

    /// C# `Parse(ReadOnlyMemory<byte> data, string sourceName = "<memory>")`.
    pub fn parse(data: &[u8], source_name: &str) -> Result<Self, BinaryImageError> {
        Self::new(data.to_vec(), source_name.to_owned())
    }

    pub fn find_section(&self, name: &str) -> Option<&ElfSection> {
        self.sections.iter().find(|section| section.name == name)
    }

    pub fn read_section(&self, section: &ElfSection) -> Result<&[u8], BinaryImageError> {
        if section.section_type == ElfSectionType::NO_BITS {
            return Err(BinaryImageError::invalid_data(format!(
                "节 {} 是 SHT_NOBITS，没有文件内容。",
                section.name
            )));
        }

        self.view.slice_memory(
            section.file_offset,
            section.size,
            &format!("节 {}", section.name),
        )
    }

    pub fn read_file_bytes(&self, offset: u64, size: i32) -> Result<&[u8], BinaryImageError> {
        if size < 0 {
            return Err(negative_size(size));
        }

        self.view.slice_memory(offset, size as u64, "文件读取")
    }

    pub fn read_bytes(&self, virtual_address: u64, size: i32) -> Result<&[u8], BinaryImageError> {
        if size < 0 {
            return Err(negative_size(size));
        }

        let Some(offset) = self.try_map_virtual_range(virtual_address, size as u64) else {
            return Err(BinaryImageError::invalid_data(format!(
                "虚拟地址范围 0x{virtual_address:X}+0x{size:X} 不在同一文件映射 PT_LOAD 段内。"
            )));
        };

        self.view.slice_memory(offset, size as u64, "虚拟地址读取")
    }

    pub fn read_uint32(&self, virtual_address: u64) -> Result<u32, BinaryImageError> {
        self.view
            .u32(self.map_virtual_range(virtual_address, 4)?, "虚拟地址 u32")
    }

    pub fn read_uint64(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        self.view
            .u64(self.map_virtual_range(virtual_address, 8)?, "虚拟地址 u64")
    }

    pub fn read_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        if self.pointer_size() == 8 {
            self.read_uint64(virtual_address)
        } else {
            self.read_uint32(virtual_address).map(u64::from)
        }
    }

    pub fn try_read_uint32(&self, virtual_address: u64) -> Option<u32> {
        let offset = self.try_map_virtual_range(virtual_address, 4)?;
        self.view.u32(offset, "虚拟地址 u32").ok()
    }

    pub fn try_read_uint64(&self, virtual_address: u64) -> Option<u64> {
        let offset = self.try_map_virtual_range(virtual_address, 8)?;
        self.view.u64(offset, "虚拟地址 u64").ok()
    }

    pub fn read_cstring(
        &self,
        virtual_address: u64,
        maximum_bytes: i32,
    ) -> Result<String, BinaryImageError> {
        let Some(segment) = self
            .load_segments
            .iter()
            .find(|item| item.contains_file_address(virtual_address))
        else {
            return Err(BinaryImageError::invalid_data(format!(
                "字符串地址 0x{virtual_address:X} 不在文件映射 PT_LOAD 段内。"
            )));
        };

        let offset = segment
            .file_offset
            .checked_add(virtual_address - segment.virtual_address)
            .ok_or(BinaryImageError::Overflow)?;
        let end = segment
            .file_offset
            .checked_add(segment.file_size)
            .ok_or(BinaryImageError::Overflow)?;
        self.view
            .read_utf8_cstring(offset, end, maximum_bytes, "ELF C 字符串")
    }

    pub fn try_read_cstring(&self, virtual_address: u64, maximum_bytes: i32) -> Option<String> {
        // Same checks as ReadCString without exceptions: registration discovery
        // tries module names relocation by relocation, and failures are the norm.
        let segment = self
            .load_segments
            .iter()
            .find(|item| item.contains_file_address(virtual_address))?;
        let offset = segment
            .file_offset
            .checked_add(virtual_address - segment.virtual_address)?;
        let end = segment.file_offset.checked_add(segment.file_size)?;
        self.view
            .try_read_utf8_cstring(offset, end, maximum_bytes)
            .ok()
            .flatten()
    }

    pub fn try_virtual_address_to_file_offset(&self, virtual_address: u64) -> Option<u64> {
        self.try_map_virtual_range(virtual_address, 1)
    }

    pub fn try_file_offset_to_virtual_address(&self, file_offset: u64) -> Option<u64> {
        for segment in &self.load_segments {
            if !segment.contains_file_offset(file_offset) {
                continue;
            }

            return segment
                .virtual_address
                .checked_add(file_offset - segment.file_offset);
        }

        None
    }

    pub fn is_read_only_virtual_address(&self, virtual_address: u64) -> bool {
        if let Some(relro) = &self.relro_segment {
            if relro.contains_memory_address(virtual_address) {
                return true;
            }
        }

        match self
            .load_segments
            .iter()
            .find(|item| item.contains_memory_address(virtual_address))
        {
            Some(segment) => segment.is_readable() && !segment.is_writable(),
            None => false,
        }
    }

    fn validate_identification(&self) -> Result<(), BinaryImageError> {
        let ident = self.view.slice(0, 16, "ELF e_ident")?;
        if ident[..4] != *b"\x7FELF" {
            return Err(BinaryImageError::invalid_data("文件 magic 不是 ELF。"));
        }

        if ident[4] != ElfClass::Elf32 as u8 && ident[4] != ElfClass::Elf64 as u8 {
            return Err(BinaryImageError::invalid_data(format!(
                "不支持的 ELF class：{}。",
                ident[4]
            )));
        }

        if ident[5] != 1 {
            return Err(BinaryImageError::invalid_data(format!(
                "只支持 little-endian ELF，EI_DATA={}。",
                ident[5]
            )));
        }

        if ident[6] != 1 {
            return Err(BinaryImageError::invalid_data(format!(
                "ELF identification version 非 1：{}。",
                ident[6]
            )));
        }

        Ok(())
    }

    fn validate_header_version(&self) -> Result<(), BinaryImageError> {
        let version = self.view.u32(20, "ELF e_version")?;
        if version != 1 {
            return Err(BinaryImageError::invalid_data(format!(
                "ELF header version 非 1：{version}。"
            )));
        }

        Ok(())
    }

    fn parse_machine(value: u16) -> Result<ElfMachine, BinaryImageError> {
        match value {
            v if v == ElfMachine::X86 as u16 => Ok(ElfMachine::X86),
            v if v == ElfMachine::Arm as u16 => Ok(ElfMachine::Arm),
            v if v == ElfMachine::AArch64 as u16 => Ok(ElfMachine::AArch64),
            v if v == ElfMachine::X64 as u16 => Ok(ElfMachine::X64),
            v if v == ElfMachine::RiscV as u16 => Ok(ElfMachine::RiscV),
            _ => Err(BinaryImageError::invalid_data(format!(
                "不支持的 ELF machine：{value}。"
            ))),
        }
    }

    fn validate_machine_class(&self) -> Result<(), BinaryImageError> {
        let valid = match self.machine {
            ElfMachine::Arm | ElfMachine::X86 => self.class == ElfClass::Elf32,
            ElfMachine::AArch64 | ElfMachine::X64 => self.class == ElfClass::Elf64,
            ElfMachine::RiscV => self.class == ElfClass::Elf32 || self.class == ElfClass::Elf64,
            ElfMachine::Unknown => false,
        };
        if !valid {
            return Err(BinaryImageError::invalid_data(format!(
                "ELF machine {} 与 {} 不匹配。",
                machine_name(self.machine),
                class_name(self.class)
            )));
        }

        Ok(())
    }

    fn read_header_layout(&self) -> Result<HeaderLayout, BinaryImageError> {
        let is64 = self.class == ElfClass::Elf64;
        let minimum_header_size: i32 = if is64 { 64 } else { 52 };
        let header_size = self.view.u16(if is64 { 52 } else { 40 }, "ELF e_ehsize")?;
        if i32::from(header_size) < minimum_header_size {
            return Err(BinaryImageError::invalid_data(format!(
                "ELF header 太短：{header_size}，至少需要 {minimum_header_size}。"
            )));
        }

        let program_offset = if is64 {
            self.view.u64(32, "ELF e_phoff")?
        } else {
            u64::from(self.view.u32(28, "ELF e_phoff")?)
        };
        let section_offset = if is64 {
            self.view.u64(40, "ELF e_shoff")?
        } else {
            u64::from(self.view.u32(32, "ELF e_shoff")?)
        };
        let program_entry_size = self
            .view
            .u16(if is64 { 54 } else { 42 }, "ELF e_phentsize")?;
        let mut program_count =
            i32::from(self.view.u16(if is64 { 56 } else { 44 }, "ELF e_phnum")?);
        let section_entry_size = self
            .view
            .u16(if is64 { 58 } else { 46 }, "ELF e_shentsize")?;
        let mut section_count =
            i32::from(self.view.u16(if is64 { 60 } else { 48 }, "ELF e_shnum")?);
        let mut names_index = i32::from(
            self.view
                .u16(if is64 { 62 } else { 50 }, "ELF e_shstrndx")?,
        );

        // ELF spec extended numbering (PN_XNUM / SHN_XINDEX / e_shnum==0): the real
        // counts live in section header 0.
        let needs_extended = program_count == i32::from(u16::MAX)
            || names_index == i32::from(u16::MAX)
            || (section_offset != 0 && section_count == 0);
        if needs_extended {
            let min_sh_ent: i32 = if is64 { 64 } else { 40 };
            if section_offset == 0 || i32::from(section_entry_size) < min_sh_ent {
                return Err(BinaryImageError::invalid_data(
                    "ELF 声明了扩展节/段编号，但缺少合法的第 0 个 section header。",
                ));
            }

            let sh0 = self.read_raw_section(section_offset)?;
            if section_count == 0 {
                section_count = checked_int(sh0.size)?;
            }

            if program_count == i32::from(u16::MAX) {
                program_count = checked_int(u64::from(sh0.info))?;
            }

            if names_index == i32::from(u16::MAX) {
                names_index = checked_int(u64::from(sh0.link))?;
            }
        }

        if section_count == 0 && names_index != 0 {
            return Err(BinaryImageError::invalid_data(
                "没有 section header 时 e_shstrndx 必须为零。",
            ));
        }

        let entry_point = if is64 {
            self.view.u64(24, "ELF e_entry")?
        } else {
            u64::from(self.view.u32(24, "ELF e_entry")?)
        };

        Ok(HeaderLayout {
            entry_point,
            program_offset,
            program_entry_size,
            program_count,
            section_offset,
            section_entry_size,
            section_count,
            section_names_index: names_index,
        })
    }
}

impl BinaryImage for ElfImage {
    fn format(&self) -> BinaryFormat {
        ElfImage::format(self)
    }

    fn architecture(&self) -> BinaryArchitecture {
        ElfImage::architecture(self)
    }

    fn source_name(&self) -> &str {
        ElfImage::source_name(self)
    }

    fn pointer_size(&self) -> i32 {
        ElfImage::pointer_size(self)
    }

    fn entry_point(&self) -> u64 {
        ElfImage::entry_point(self)
    }

    fn diagnostics(&self) -> &DiagnosticBag {
        &self.diagnostics
    }

    fn read_bytes(&self, virtual_address: u64, size: i32) -> Result<&[u8], BinaryImageError> {
        ElfImage::read_bytes(self, virtual_address, size)
    }

    fn try_read_uint32(&self, virtual_address: u64) -> Option<u32> {
        ElfImage::try_read_uint32(self, virtual_address)
    }

    fn try_read_uint64(&self, virtual_address: u64) -> Option<u64> {
        ElfImage::try_read_uint64(self, virtual_address)
    }

    fn try_read_pointer(&self, virtual_address: u64) -> Option<u64> {
        ElfImage::try_read_pointer(self, virtual_address)
    }

    fn read_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        ElfImage::read_pointer(self, virtual_address)
    }

    fn read_relocated_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError> {
        ElfImage::read_relocated_pointer(self, virtual_address)
    }

    fn try_read_cstring(&self, virtual_address: u64, maximum_bytes: i32) -> Option<String> {
        ElfImage::try_read_cstring(self, virtual_address, maximum_bytes)
    }

    fn try_virtual_address_to_file_offset(&self, virtual_address: u64) -> Option<u64> {
        ElfImage::try_virtual_address_to_file_offset(self, virtual_address)
    }

    fn is_read_only_virtual_address(&self, virtual_address: u64) -> bool {
        ElfImage::is_read_only_virtual_address(self, virtual_address)
    }

    fn try_get_relocation_target(&self, address: u64) -> Option<u64> {
        ElfImage::try_get_relocation_target(self, address)
    }

    fn try_get_import_for_got_slot(&self, address: u64) -> Option<String> {
        ElfImage::try_get_import_for_got_slot(self, address)
    }

    fn find_named_section(&self, name: &str) -> Option<BinarySectionRange> {
        ElfImage::find_named_section(self, name)
    }

    fn symbols(&self) -> Vec<BinarySymbol> {
        ElfImage::symbols(self)
    }
}

fn negative_size(size: i32) -> BinaryImageError {
    BinaryImageError::argument_out_of_range(format!(
        "size ('{size}') must be a non-negative value. (Parameter 'size')"
    ))
}

fn machine_name(machine: ElfMachine) -> String {
    match machine {
        ElfMachine::Unknown => "Unknown".to_owned(),
        ElfMachine::X86 => "X86".to_owned(),
        ElfMachine::Arm => "Arm".to_owned(),
        ElfMachine::X64 => "X64".to_owned(),
        ElfMachine::AArch64 => "AArch64".to_owned(),
        ElfMachine::RiscV => "RiscV".to_owned(),
    }
}

fn class_name(class: ElfClass) -> String {
    match class {
        ElfClass::Invalid => "Invalid".to_owned(),
        ElfClass::Elf32 => "Elf32".to_owned(),
        ElfClass::Elf64 => "Elf64".to_owned(),
    }
}
