//! Port of `Khymics.Decompiler/Binary/ElfImageParsing.cs`.

use super::elf_image::ElfImage;
use super::elf_models::{ElfLoadSegment, ElfSection, ElfSectionType, ElfSegmentPermissions};
use super::error::BinaryImageError;

const LOAD_PROGRAM_HEADER: u32 = 1;
const DYNAMIC_PROGRAM_HEADER: u32 = 2;
const GNU_EH_FRAME_PROGRAM_HEADER: u32 = 0x6474_E550;
const GNU_RELRO_PROGRAM_HEADER: u32 = 0x6474_E552;

/// C# `HeaderLayout` private record.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeaderLayout {
    pub entry_point: u64,
    pub program_offset: u64,
    pub program_entry_size: u16,
    pub program_count: i32,
    pub section_offset: u64,
    pub section_entry_size: u16,
    pub section_count: i32,
    pub section_names_index: i32,
}

/// C# `RawSection` private record.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawSection {
    pub name_offset: u32,
    pub section_type: ElfSectionType,
    pub flags: u64,
    pub address: u64,
    pub file_offset: u64,
    pub size: u64,
    pub link: u32,
    pub info: u32,
    pub alignment: u64,
    pub entry_size: u64,
}

impl ElfImage {
    pub(crate) fn parse_load_segments(
        &mut self,
        header: &HeaderLayout,
    ) -> Result<Vec<ElfLoadSegment>, BinaryImageError> {
        if header.program_count == 0 {
            return Ok(Vec::new());
        }

        if header.program_offset == 0 {
            return Err(BinaryImageError::invalid_data(
                "e_phnum 非零但 e_phoff 为零。",
            ));
        }

        let minimum: i32 = if self.class == super::elf_models::ElfClass::Elf64 {
            56
        } else {
            32
        };
        self.validate_table(
            header.program_offset,
            header.program_entry_size,
            header.program_count,
            minimum,
            "program header",
        )?;

        let mut result: Vec<ElfLoadSegment> = Vec::new();
        let mut dynamic_segment: Option<ElfLoadSegment> = None;
        let mut eh_frame_header_segment: Option<ElfLoadSegment> = None;
        let mut relro_segment: Option<ElfLoadSegment> = None;
        for index in 0..header.program_count {
            let at = header
                .program_offset
                .checked_add(index as u64 * u64::from(header.program_entry_size))
                .ok_or(BinaryImageError::Overflow)?;
            let p_type = self.view.u32(at, "program header p_type")?;
            if p_type != LOAD_PROGRAM_HEADER
                && p_type != DYNAMIC_PROGRAM_HEADER
                && p_type != GNU_EH_FRAME_PROGRAM_HEADER
                && p_type != GNU_RELRO_PROGRAM_HEADER
            {
                continue;
            }

            let file_offset;
            let virtual_address;
            let file_size;
            let memory_size;
            let alignment;
            let flags;
            if self.class == super::elf_models::ElfClass::Elf64 {
                flags = self.view.u32(at + 4, "PT p_flags")?;
                file_offset = self.view.u64(at + 8, "PT p_offset")?;
                virtual_address = self.view.u64(at + 16, "PT p_vaddr")?;
                file_size = self.view.u64(at + 32, "PT p_filesz")?;
                memory_size = self.view.u64(at + 40, "PT p_memsz")?;
                alignment = self.view.u64(at + 48, "PT p_align")?;
            } else {
                file_offset = u64::from(self.view.u32(at + 4, "PT p_offset")?);
                virtual_address = u64::from(self.view.u32(at + 8, "PT p_vaddr")?);
                file_size = u64::from(self.view.u32(at + 16, "PT p_filesz")?);
                memory_size = u64::from(self.view.u32(at + 20, "PT p_memsz")?);
                flags = self.view.u32(at + 24, "PT p_flags")?;
                alignment = u64::from(self.view.u32(at + 28, "PT p_align")?);
            }

            let permissions = ElfSegmentPermissions(flags & 7);
            if p_type == DYNAMIC_PROGRAM_HEADER {
                dynamic_segment = Some(ElfLoadSegment::new(
                    virtual_address,
                    file_offset,
                    file_size,
                    memory_size,
                    permissions,
                    alignment,
                ));
                continue;
            }

            if p_type == GNU_EH_FRAME_PROGRAM_HEADER {
                eh_frame_header_segment = Some(ElfLoadSegment::new(
                    virtual_address,
                    file_offset,
                    file_size,
                    memory_size,
                    permissions,
                    alignment,
                ));
                continue;
            }

            if p_type == GNU_RELRO_PROGRAM_HEADER {
                relro_segment = Some(ElfLoadSegment::new(
                    virtual_address,
                    file_offset,
                    file_size,
                    memory_size,
                    permissions,
                    alignment,
                ));
                continue;
            }

            if file_size > memory_size {
                return Err(BinaryImageError::invalid_data(format!(
                    "PT_LOAD[{index}] 的 p_filesz 大于 p_memsz。"
                )));
            }

            self.view
                .slice(file_offset, file_size, &format!("PT_LOAD[{index}]"))?;
            Self::ensure_add_does_not_overflow(
                virtual_address,
                memory_size,
                &format!("PT_LOAD[{index}] VA"),
            )?;
            result.push(ElfLoadSegment::new(
                virtual_address,
                file_offset,
                file_size,
                memory_size,
                permissions,
                alignment,
            ));
        }

        result.sort_by_key(|segment| segment.virtual_address);
        self.dynamic_segment = dynamic_segment;
        self.eh_frame_header_segment = eh_frame_header_segment;
        self.relro_segment = relro_segment;
        Ok(result)
    }

    pub(crate) fn parse_sections(
        &self,
        header: &HeaderLayout,
    ) -> Result<Vec<ElfSection>, BinaryImageError> {
        if header.section_count == 0 {
            return Ok(Vec::new());
        }

        if header.section_offset == 0 {
            return Err(BinaryImageError::invalid_data(
                "e_shnum 非零但 e_shoff 为零。",
            ));
        }

        let minimum: i32 = if self.class == super::elf_models::ElfClass::Elf64 {
            64
        } else {
            40
        };
        self.validate_table(
            header.section_offset,
            header.section_entry_size,
            header.section_count,
            minimum,
            "section header",
        )?;
        if header.section_names_index >= header.section_count {
            return Err(BinaryImageError::invalid_data(
                "e_shstrndx 超过 section header 数量。",
            ));
        }

        let mut raw = vec![
            RawSection {
                name_offset: 0,
                section_type: ElfSectionType::NULL,
                flags: 0,
                address: 0,
                file_offset: 0,
                size: 0,
                link: 0,
                info: 0,
                alignment: 0,
                entry_size: 0,
            };
            header.section_count as usize
        ];
        for index in 0..raw.len() {
            let at = header
                .section_offset
                .checked_add(index as u64 * u64::from(header.section_entry_size))
                .ok_or(BinaryImageError::Overflow)?;
            raw[index] = self.read_raw_section(at)?;
            if raw[index].section_type != ElfSectionType::NO_BITS {
                self.view.slice(
                    raw[index].file_offset,
                    raw[index].size,
                    &format!("section[{index}]"),
                )?;
            }

            Self::ensure_add_does_not_overflow(
                raw[index].address,
                raw[index].size,
                &format!("section[{index}] VA"),
            )?;
        }

        let mut names: Option<RawSection> = None;
        if header.section_names_index == 0 {
            self.diagnostics.warn(
                "ELF_SECTION_NAMES",
                "ELF 没有 section name string table；节名称保持为空。",
                None,
            );
        } else {
            let item = raw[header.section_names_index as usize];
            if item.section_type != ElfSectionType::STRING_TABLE {
                return Err(BinaryImageError::invalid_data(
                    "e_shstrndx 指向的不是字符串表。",
                ));
            }

            names = Some(item);
        }

        let mut result = Vec::with_capacity(raw.len());
        for (index, item) in raw.iter().enumerate() {
            let name = if item.name_offset == 0 {
                String::new()
            } else if let Some(names) = names {
                if u64::from(item.name_offset) >= names.size {
                    return Err(BinaryImageError::invalid_data(format!(
                        "section[{index}] 的名称偏移越过 shstrtab。"
                    )));
                }

                self.view.read_utf8_cstring(
                    names
                        .file_offset
                        .checked_add(u64::from(item.name_offset))
                        .ok_or(BinaryImageError::Overflow)?,
                    names
                        .file_offset
                        .checked_add(names.size)
                        .ok_or(BinaryImageError::Overflow)?,
                    4096,
                    &format!("section[{index}] 名称"),
                )?
            } else {
                String::new()
            };

            result.push(ElfSection {
                index: index as i32,
                name,
                section_type: item.section_type,
                flags: item.flags,
                address: item.address,
                file_offset: item.file_offset,
                size: item.size,
                link: item.link,
                info: item.info,
                alignment: item.alignment,
                entry_size: item.entry_size,
            });
        }

        Ok(result)
    }

    pub(crate) fn read_raw_section(&self, at: u64) -> Result<RawSection, BinaryImageError> {
        let name = self.view.u32(at, "section sh_name")?;
        let section_type = ElfSectionType(self.view.u32(at + 4, "section sh_type")?);
        if self.class == super::elf_models::ElfClass::Elf64 {
            return Ok(RawSection {
                name_offset: name,
                section_type,
                flags: self.view.u64(at + 8, "section sh_flags")?,
                address: self.view.u64(at + 16, "section sh_addr")?,
                file_offset: self.view.u64(at + 24, "section sh_offset")?,
                size: self.view.u64(at + 32, "section sh_size")?,
                link: self.view.u32(at + 40, "section sh_link")?,
                info: self.view.u32(at + 44, "section sh_info")?,
                alignment: self.view.u64(at + 48, "section sh_addralign")?,
                entry_size: self.view.u64(at + 56, "section sh_entsize")?,
            });
        }

        Ok(RawSection {
            name_offset: name,
            section_type,
            flags: u64::from(self.view.u32(at + 8, "section sh_flags")?),
            address: u64::from(self.view.u32(at + 12, "section sh_addr")?),
            file_offset: u64::from(self.view.u32(at + 16, "section sh_offset")?),
            size: u64::from(self.view.u32(at + 20, "section sh_size")?),
            link: self.view.u32(at + 24, "section sh_link")?,
            info: self.view.u32(at + 28, "section sh_info")?,
            alignment: u64::from(self.view.u32(at + 32, "section sh_addralign")?),
            entry_size: u64::from(self.view.u32(at + 36, "section sh_entsize")?),
        })
    }

    pub(crate) fn map_virtual_range(
        &self,
        virtual_address: u64,
        size: u64,
    ) -> Result<u64, BinaryImageError> {
        match self.try_map_virtual_range(virtual_address, size) {
            Some(offset) => Ok(offset),
            None => Err(BinaryImageError::invalid_data(format!(
                "虚拟地址范围 0x{virtual_address:X}+0x{size:X} 不在同一文件映射 PT_LOAD 段内。"
            ))),
        }
    }

    pub(crate) fn try_map_virtual_range(&self, virtual_address: u64, size: u64) -> Option<u64> {
        for segment in &self.load_segments {
            if virtual_address < segment.virtual_address {
                continue;
            }

            let delta = virtual_address - segment.virtual_address;
            if delta > segment.file_size || size > segment.file_size - delta {
                continue;
            }

            return segment.file_offset.checked_add(delta);
        }

        None
    }

    fn validate_table(
        &self,
        offset: u64,
        entry_size: u16,
        count: i32,
        minimum_entry_size: i32,
        context: &str,
    ) -> Result<(), BinaryImageError> {
        if i32::from(entry_size) < minimum_entry_size {
            return Err(BinaryImageError::invalid_data(format!(
                "{context} 项大小 {entry_size} 小于最低要求 {minimum_entry_size}。"
            )));
        }

        let byte_count = u64::from(entry_size)
            .checked_mul(count as u64)
            .ok_or(BinaryImageError::Overflow)?;
        self.view.slice(offset, byte_count, context)?;
        Ok(())
    }

    fn ensure_add_does_not_overflow(
        start: u64,
        size: u64,
        context: &str,
    ) -> Result<(), BinaryImageError> {
        if size > u64::MAX - start {
            return Err(BinaryImageError::invalid_data(format!(
                "{context} 的起点与长度相加溢出。"
            )));
        }

        Ok(())
    }
}
