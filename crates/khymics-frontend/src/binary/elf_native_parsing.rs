//! Port of `Khymics.Decompiler/Binary/ElfNativeParsing.cs`.

use std::collections::HashSet;

use super::elf_image::ElfImage;
use super::elf_models::{
    ElfClass, ElfMachine, ElfRelocation, ElfSection, ElfSectionType, ElfSymbol,
};
use super::error::{BinaryImageError, checked_int};

impl ElfImage {
    pub(crate) fn build_native_indexes(&mut self) -> Result<(), BinaryImageError> {
        let mut symbols_by_section: indexmap::IndexMap<i32, Vec<ElfSymbol>> =
            indexmap::IndexMap::new();
        let mut all_dynamic_symbols: Vec<ElfSymbol> = Vec::new();
        let mut all_static_symbols: Vec<ElfSymbol> = Vec::new();
        for section in &self.sections {
            if section.section_type == ElfSectionType::DYNAMIC_SYMBOLS {
                let symbols = self.parse_symbol_section(section)?;
                symbols_by_section.insert(section.index, symbols.clone());
                all_dynamic_symbols.extend(symbols);
            } else if section.section_type == ElfSectionType::SYMBOL_TABLE {
                match self.parse_symbol_section(section) {
                    Ok(symbols) => {
                        symbols_by_section.insert(section.index, symbols.clone());
                        all_static_symbols.extend(symbols);
                    }
                    // A corrupt debug symbol section does not affect dynamic symbols
                    // or relocations.
                    Err(BinaryImageError::InvalidData(_)) => {}
                    Err(error) => return Err(error),
                }
            }
        }

        self.dynamic_symbols = all_dynamic_symbols;
        self.static_symbols = all_static_symbols;

        let mut parsed_relocation_addresses: HashSet<u64> = HashSet::new();
        let mut relocations: Vec<ElfRelocation> = Vec::new();
        for section in &self.sections {
            if section.section_type == ElfSectionType::REL
                || section.section_type == ElfSectionType::RELA
            {
                if section.address != 0 {
                    parsed_relocation_addresses.insert(section.address);
                }

                let linked_symbols: &[ElfSymbol] = if section.link <= i32::MAX as u32 {
                    symbols_by_section
                        .get(&(section.link as i32))
                        .map(Vec::as_slice)
                        .unwrap_or(&[])
                } else {
                    &[]
                };

                relocations.extend(self.parse_relocations(section, linked_symbols)?);
            } else if section.section_type == ElfSectionType::RELR
                || section.section_type == ElfSectionType::GNU_RELR
            {
                if section.address != 0 {
                    parsed_relocation_addresses.insert(section.address);
                }

                relocations.extend(self.parse_relr_section(
                    &section.name,
                    section.file_offset,
                    section.size,
                )?);
            } else if section.section_type == ElfSectionType::ANDROID_REL
                || section.section_type == ElfSectionType::ANDROID_RELA
            {
                if section.address != 0 {
                    parsed_relocation_addresses.insert(section.address);
                }

                let linked_symbols: &[ElfSymbol] = if section.link <= i32::MAX as u32 {
                    symbols_by_section
                        .get(&(section.link as i32))
                        .map(Vec::as_slice)
                        .unwrap_or(&[])
                } else {
                    &[]
                };

                relocations.extend(self.parse_android_packed_relocations(
                    &section.name,
                    section.file_offset,
                    section.size,
                    section.section_type == ElfSectionType::ANDROID_RELA,
                    linked_symbols,
                )?);
            }
        }

        // Section-stripped binaries / partially missing section headers (for example
        // section headers lacking DT_RELR / DT_ANDROID_RELA / DT_JMPREL): always
        // inspect PT_DYNAMIC for symbol and relocation tables the headers did not cover.
        if let Some(dynamic_segment) = self.dynamic_segment.clone() {
            self.parse_from_dynamic_segment(
                &dynamic_segment,
                &mut relocations,
                &mut parsed_relocation_addresses,
            )?;
        }

        self.relocations = relocations;
        self.build_got_and_plt_indexes();
        Ok(())
    }

    fn parse_symbol_section(
        &self,
        section: &ElfSection,
    ) -> Result<Vec<ElfSymbol>, BinaryImageError> {
        self.parse_dynamic_symbols(section)
    }

    fn parse_dynamic_symbols(
        &self,
        section: &ElfSection,
    ) -> Result<Vec<ElfSymbol>, BinaryImageError> {
        let minimum: u64 = if self.class == ElfClass::Elf64 {
            24
        } else {
            16
        };
        let entry_size = section.entry_size;
        if entry_size < minimum || section.size % entry_size != 0 {
            return Err(BinaryImageError::invalid_data(format!(
                "动态符号节 {} 的 entry size/总长度不合法。",
                section.name
            )));
        }

        if u64::from(section.link) >= self.sections.len() as u64 {
            return Err(BinaryImageError::invalid_data(format!(
                "动态符号节 {} 的 sh_link 越界。",
                section.name
            )));
        }

        let strings = &self.sections[section.link as usize];
        if strings.section_type != ElfSectionType::STRING_TABLE {
            return Err(BinaryImageError::invalid_data(format!(
                "动态符号节 {} 未链接到字符串表。",
                section.name
            )));
        }

        let count = checked_int(section.size / entry_size)?;
        let mut result = Vec::with_capacity(count as usize);
        for index in 0..count {
            let at = section.file_offset.wrapping_add(index as u64 * entry_size);
            let name_offset = self.view.u32(at, &format!("{} st_name", section.name))?;
            let info;
            let other;
            let section_index;
            let value;
            let size;
            if self.class == ElfClass::Elf64 {
                info = self
                    .view
                    .u8(at.wrapping_add(4), &format!("{} st_info", section.name))?;
                other = self
                    .view
                    .u8(at.wrapping_add(5), &format!("{} st_other", section.name))?;
                section_index = self
                    .view
                    .u16(at.wrapping_add(6), &format!("{} st_shndx", section.name))?;
                value = self
                    .view
                    .u64(at.wrapping_add(8), &format!("{} st_value", section.name))?;
                size = self
                    .view
                    .u64(at.wrapping_add(16), &format!("{} st_size", section.name))?;
            } else {
                value = u64::from(
                    self.view
                        .u32(at.wrapping_add(4), &format!("{} st_value", section.name))?,
                );
                size = u64::from(
                    self.view
                        .u32(at.wrapping_add(8), &format!("{} st_size", section.name))?,
                );
                info = self
                    .view
                    .u8(at.wrapping_add(12), &format!("{} st_info", section.name))?;
                other = self
                    .view
                    .u8(at.wrapping_add(13), &format!("{} st_other", section.name))?;
                section_index = self
                    .view
                    .u16(at.wrapping_add(14), &format!("{} st_shndx", section.name))?;
            }

            let name = self.read_linked_string(
                strings,
                name_offset,
                &format!("{} symbol[{index}]", section.name),
            )?;
            result.push(ElfSymbol {
                index,
                name,
                value,
                size,
                info,
                other,
                section_index,
            });
        }

        Ok(result)
    }

    fn parse_relocations(
        &self,
        section: &ElfSection,
        linked_symbols: &[ElfSymbol],
    ) -> Result<Vec<ElfRelocation>, BinaryImageError> {
        let is_rela = section.section_type == ElfSectionType::RELA;
        let minimum: u64 = match (self.class, is_rela) {
            (ElfClass::Elf64, true) => 24,
            (ElfClass::Elf64, false) => 16,
            (ElfClass::Elf32, true) => 12,
            _ => 8,
        };
        let entry_size = section.entry_size;
        if entry_size < minimum || section.size % entry_size != 0 {
            return Err(BinaryImageError::invalid_data(format!(
                "重定位节 {} 的 entry size/总长度不合法。",
                section.name
            )));
        }

        let count = checked_int(section.size / entry_size)?;
        // Validate the whole section boundary once (the message carries the section
        // name); per-entry reads use constant contexts because building interpolated
        // strings for hundreds of thousands of relocations allocates hundreds of MB.
        self.view.slice(
            section.file_offset,
            section.size,
            &format!("重定位节 {}", section.name),
        )?;
        let mut result = Vec::with_capacity(count as usize);
        for index in 0..count {
            let at = section.file_offset.wrapping_add(index as u64 * entry_size);
            let offset;
            let info;
            let addend;
            let symbol_index;
            let relocation_type;
            if self.class == ElfClass::Elf64 {
                offset = self.view.u64(at, "r_offset")?;
                info = self.view.u64(at.wrapping_add(8), "r_info")?;
                addend = if is_rela {
                    Some(self.view.i64(at.wrapping_add(16), "r_addend")?)
                } else {
                    None
                };
                symbol_index = (info >> 32) as u32;
                relocation_type = (info & u64::from(u32::MAX)) as u32;
            } else {
                offset = u64::from(self.view.u32(at, "r_offset")?);
                info = u64::from(self.view.u32(at.wrapping_add(4), "r_info")?);
                addend = if is_rela {
                    Some(i64::from(self.view.i32(at.wrapping_add(8), "r_addend")?))
                } else {
                    None
                };
                symbol_index = (info >> 8) as u32;
                relocation_type = (info & 0xFF) as u32;
            }

            let mut symbol_name: Option<String> = None;
            let mut symbol_value = 0u64;
            if symbol_index != 0 {
                if linked_symbols.is_empty() || symbol_index as usize >= linked_symbols.len() {
                    self.diagnostics.warn(
                        "ELF_RELOC_SYMBOL",
                        format!(
                            "重定位节 {} 的符号索引 {symbol_index} 无法由动态符号表确认。",
                            section.name
                        ),
                        Some(offset),
                    );
                } else {
                    let symbol = &linked_symbols[symbol_index as usize];
                    symbol_name = Some(symbol.name.clone());
                    symbol_value = symbol.value;
                }
            }

            result.push(ElfRelocation {
                section_name: section.name.clone(),
                offset,
                info,
                relocation_type,
                symbol_index,
                symbol_name,
                addend,
                symbol_value,
            });
        }

        Ok(result)
    }

    pub(crate) fn relative_relocation_type(&self) -> u32 {
        match self.machine {
            ElfMachine::AArch64 => 1027, // R_AARCH64_RELATIVE
            ElfMachine::X64 => 8,        // R_X86_64_RELATIVE
            ElfMachine::Arm => 23,       // R_ARM_RELATIVE
            ElfMachine::X86 => 8,        // R_386_RELATIVE
            ElfMachine::RiscV => 3,      // R_RISCV_RELATIVE
            ElfMachine::Unknown => 1027,
        }
    }

    /// Decode ELF `SHT_RELR` / `DT_RELR` packed relative relocations (the Android
    /// NDK `lld --pack-dyn-relocs=relr` default): an even entry sets the base
    /// address and emits one RELATIVE relocation there; an odd entry has bit 0 set
    /// and the remaining `wordBits - 1` bits as a bitmap, each bit corresponding to
    /// a relative relocation slot stepping `PointerSize` from the base.
    fn parse_relr_section(
        &self,
        section_name: &str,
        file_offset: u64,
        size: u64,
    ) -> Result<Vec<ElfRelocation>, BinaryImageError> {
        let word_size = self.pointer_size() as u64;
        if size < word_size || size % word_size != 0 {
            return Ok(Vec::new());
        }

        let count = checked_int(size / word_size)?;
        let word_bits = self.pointer_size() * 8;
        let relocation_type = self.relative_relocation_type();
        let mut result: Vec<ElfRelocation> = Vec::new();
        let mut location = 0u64;

        for index in 0..count {
            let at = file_offset.wrapping_add(index as u64 * word_size);
            let entry = if self.class == ElfClass::Elf64 {
                self.view.u64(at, "RELR entry")?
            } else {
                u64::from(self.view.u32(at, "RELR entry")?)
            };
            if entry & 1 == 0 {
                location = entry;
                result.push(ElfRelocation {
                    section_name: section_name.to_owned(),
                    offset: location,
                    info: u64::from(relocation_type),
                    relocation_type,
                    symbol_index: 0,
                    symbol_name: None,
                    addend: None,
                    symbol_value: 0,
                });
                location = location.wrapping_add(word_size);
            } else {
                let mut bitmap = entry >> 1;
                for bit in 0..word_bits - 1 {
                    if bitmap & 1 != 0 {
                        let slot = location.wrapping_add(bit as u64 * word_size);
                        result.push(ElfRelocation {
                            section_name: section_name.to_owned(),
                            offset: slot,
                            info: u64::from(relocation_type),
                            relocation_type,
                            symbol_index: 0,
                            symbol_name: None,
                            addend: None,
                            symbol_value: 0,
                        });
                    }

                    bitmap >>= 1;
                }

                location = location.wrapping_add((word_bits as u64 - 1) * word_size);
            }
        }

        Ok(result)
    }

    /// Decode Android NDK APS2 packed relocations (`SHT_ANDROID_REL` /
    /// `SHT_ANDROID_RELA` / `DT_ANDROID_RELA`).
    fn parse_android_packed_relocations(
        &self,
        section_name: &str,
        file_offset: u64,
        size: u64,
        is_rela: bool,
        linked_symbols: &[ElfSymbol],
    ) -> Result<Vec<ElfRelocation>, BinaryImageError> {
        if size < 6 {
            return Ok(Vec::new());
        }

        let bytes =
            self.view
                .slice(file_offset, size, &format!("Android packed {section_name}"))?;
        if bytes[0] != b'A' || bytes[1] != b'P' || bytes[2] != b'S' || bytes[3] != b'2' {
            return Ok(Vec::new());
        }

        let mut cursor = 4usize;
        let total_count = read_sleb128(bytes, &mut cursor);
        let mut reloc_offset = read_sleb128(bytes, &mut cursor);
        if total_count <= 0 || total_count > 20_000_000 {
            return Ok(Vec::new());
        }

        const GROUPED_BY_INFO_FLAG: i64 = 1;
        const GROUPED_BY_OFFSET_DELTA_FLAG: i64 = 2;
        const GROUPED_BY_ADDEND_FLAG: i64 = 4;
        const GROUP_HAS_ADDEND_FLAG: i64 = 8;

        let mut result: Vec<ElfRelocation> =
            Vec::with_capacity(total_count.min(1_000_000) as usize);
        let mut reloc_addend: i64 = 0;
        let mut remaining = total_count;
        while remaining > 0 && cursor < bytes.len() {
            let group_size = read_sleb128(bytes, &mut cursor);
            if group_size <= 0 || group_size > remaining {
                break;
            }

            let group_flags = read_sleb128(bytes, &mut cursor);
            let group_offset_delta = if group_flags & GROUPED_BY_OFFSET_DELTA_FLAG != 0 {
                read_sleb128(bytes, &mut cursor)
            } else {
                0
            };
            let group_info = if group_flags & GROUPED_BY_INFO_FLAG != 0 {
                read_sleb128(bytes, &mut cursor)
            } else {
                0
            };
            if group_flags & GROUP_HAS_ADDEND_FLAG != 0 && group_flags & GROUPED_BY_ADDEND_FLAG != 0
            {
                reloc_addend = reloc_addend.wrapping_add(read_sleb128(bytes, &mut cursor));
            } else if group_flags & GROUP_HAS_ADDEND_FLAG == 0 {
                reloc_addend = 0;
            }

            let mut item = 0i64;
            while item < group_size && cursor < bytes.len() {
                reloc_offset =
                    reloc_offset.wrapping_add(if group_flags & GROUPED_BY_OFFSET_DELTA_FLAG != 0 {
                        group_offset_delta
                    } else {
                        read_sleb128(bytes, &mut cursor)
                    });
                let info = if group_flags & GROUPED_BY_INFO_FLAG != 0 {
                    group_info
                } else {
                    read_sleb128(bytes, &mut cursor)
                } as u64;
                if group_flags & GROUP_HAS_ADDEND_FLAG != 0
                    && group_flags & GROUPED_BY_ADDEND_FLAG == 0
                {
                    reloc_addend = reloc_addend.wrapping_add(read_sleb128(bytes, &mut cursor));
                }

                let (symbol_index, relocation_type) = if self.class == ElfClass::Elf64 {
                    ((info >> 32) as u32, (info & u64::from(u32::MAX)) as u32)
                } else {
                    ((info >> 8) as u32, (info & 0xFF) as u32)
                };
                let mut symbol_name: Option<String> = None;
                let mut symbol_value = 0u64;
                if symbol_index != 0
                    && !linked_symbols.is_empty()
                    && (symbol_index as usize) < linked_symbols.len()
                {
                    let symbol = &linked_symbols[symbol_index as usize];
                    symbol_name = Some(symbol.name.clone());
                    symbol_value = symbol.value;
                }

                result.push(ElfRelocation {
                    section_name: section_name.to_owned(),
                    offset: reloc_offset as u64,
                    info,
                    relocation_type,
                    symbol_index,
                    symbol_name,
                    addend: if is_rela { Some(reloc_addend) } else { None },
                    symbol_value,
                });
                item += 1;
            }

            remaining -= group_size;
        }

        Ok(result)
    }

    /// Recover or supplement the dynamic symbol and relocation tables directly from
    /// the `PT_DYNAMIC` segment so section-stripped (`e_shnum == 0`) or partially
    /// headed binaries still work.
    fn parse_from_dynamic_segment(
        &mut self,
        dynamic: &super::elf_models::ElfLoadSegment,
        relocations: &mut Vec<ElfRelocation>,
        parsed_relocation_addresses: &mut HashSet<u64>,
    ) -> Result<(), BinaryImageError> {
        let stride: u64 = if self.class == ElfClass::Elf64 { 16 } else { 8 };
        if dynamic.file_size < stride {
            return Ok(());
        }

        let mut symtab_va = 0u64;
        let mut strtab_va = 0u64;
        let mut strsz = 0u64;
        let mut syment: u64 = if self.class == ElfClass::Elf64 {
            24
        } else {
            16
        };
        let mut rela_va = 0u64;
        let mut rela_sz = 0u64;
        let mut rela_ent: u64 = if self.class == ElfClass::Elf64 {
            24
        } else {
            12
        };
        let mut rel_va = 0u64;
        let mut rel_sz = 0u64;
        let mut rel_ent: u64 = if self.class == ElfClass::Elf64 { 16 } else { 8 };
        let mut jmprel_va = 0u64;
        let mut pltrel_sz = 0u64;
        let mut pltrel_kind = 7u64;
        let mut relr_va = 0u64;
        let mut relr_sz = 0u64;
        let mut android_rela_va = 0u64;
        let mut android_rela_sz = 0u64;
        let mut android_rel_va = 0u64;
        let mut android_rel_sz = 0u64;
        let mut hash_va = 0u64;
        let mut gnu_hash_va = 0u64;

        let mut off = 0u64;
        while off + stride <= dynamic.file_size {
            let at = dynamic.file_offset.wrapping_add(off);
            let tag = if self.class == ElfClass::Elf64 {
                self.view.i64(at, "d_tag")?
            } else {
                i64::from(self.view.i32(at, "d_tag")?)
            };
            let value = if self.class == ElfClass::Elf64 {
                self.view.u64(at.wrapping_add(8), "d_val")?
            } else {
                u64::from(self.view.u32(at.wrapping_add(4), "d_val")?)
            };
            if tag == 0 {
                break;
            }

            match tag {
                2 => pltrel_sz = value,                 // DT_PLTRELSZ
                4 => hash_va = value,                   // DT_HASH
                5 => strtab_va = value,                 // DT_STRTAB
                6 => symtab_va = value,                 // DT_SYMTAB
                7 => rela_va = value,                   // DT_RELA
                8 => rela_sz = value,                   // DT_RELASZ
                9 => rela_ent = value,                  // DT_RELAENT
                10 => strsz = value,                    // DT_STRSZ
                11 => syment = value,                   // DT_SYMENT
                17 => rel_va = value,                   // DT_REL
                18 => rel_sz = value,                   // DT_RELSZ
                19 => rel_ent = value,                  // DT_RELENT
                20 => pltrel_kind = value,              // DT_PLTREL
                23 => jmprel_va = value,                // DT_JMPREL
                35 => relr_sz = value,                  // DT_RELRSZ
                36 => relr_va = value,                  // DT_RELR
                0x6000_000F => android_rel_va = value,  // DT_ANDROID_REL
                0x6000_0010 => android_rel_sz = value,  // DT_ANDROID_RELSZ
                0x6000_0011 => android_rela_va = value, // DT_ANDROID_RELA
                0x6000_0012 => android_rela_sz = value, // DT_ANDROID_RELASZ
                0x6FFF_FEF5 => gnu_hash_va = value,     // DT_GNU_HASH
                0x6FFFE000 => {
                    if relr_va == 0 {
                        relr_va = value;
                    }
                }
                0x6FFFE001 => {
                    if relr_sz == 0 {
                        relr_sz = value;
                    }
                }
                _ => {}
            }

            off += stride;
        }

        let min_sym_ent: u64 = if self.class == ElfClass::Elf64 {
            24
        } else {
            16
        };
        if self.dynamic_symbols.is_empty()
            && symtab_va != 0
            && strtab_va != 0
            && strsz != 0
            && syment >= min_sym_ent
        {
            if let (Some(sym_file_off), Some(str_file_off)) = (
                self.try_map_virtual_range(symtab_va, syment),
                self.try_map_virtual_range(strtab_va, strsz),
            ) {
                let mut sym_count = 0u64;
                let hash_mapped = if hash_va != 0 {
                    self.try_map_virtual_range(hash_va, 8)
                } else {
                    None
                };
                if let Some(hash_file_off) = hash_mapped {
                    sym_count = u64::from(
                        self.view
                            .u32(hash_file_off.wrapping_add(4), "DT_HASH nchain")?,
                    );
                } else {
                    let gnu_count = if gnu_hash_va != 0 {
                        self.try_count_symbols_from_gnu_hash(gnu_hash_va)
                    } else {
                        None
                    };
                    if let Some(count) = gnu_count {
                        sym_count = count;
                    } else if strtab_va > symtab_va {
                        sym_count = (strtab_va - symtab_va) / syment;
                    }
                }

                if sym_count > 0
                    && sym_count <= 500_000
                    && sym_count <= u64::MAX / syment
                    && self
                        .try_map_virtual_range(symtab_va, sym_count * syment)
                        .is_some()
                {
                    let count = sym_count as i32;
                    let mut symbols = Vec::with_capacity(count as usize);
                    for index in 0..count {
                        let at = sym_file_off.wrapping_add(index as u64 * syment);
                        let name_offset = self.view.u32(at, "dyn st_name")?;
                        let info;
                        let other;
                        let section_index;
                        let value;
                        let size;
                        if self.class == ElfClass::Elf64 {
                            info = self.view.u8(at.wrapping_add(4), "dyn st_info")?;
                            other = self.view.u8(at.wrapping_add(5), "dyn st_other")?;
                            section_index = self.view.u16(at.wrapping_add(6), "dyn st_shndx")?;
                            value = self.view.u64(at.wrapping_add(8), "dyn st_value")?;
                            size = self.view.u64(at.wrapping_add(16), "dyn st_size")?;
                        } else {
                            value = u64::from(self.view.u32(at.wrapping_add(4), "dyn st_value")?);
                            size = u64::from(self.view.u32(at.wrapping_add(8), "dyn st_size")?);
                            info = self.view.u8(at.wrapping_add(12), "dyn st_info")?;
                            other = self.view.u8(at.wrapping_add(13), "dyn st_other")?;
                            section_index = self.view.u16(at.wrapping_add(14), "dyn st_shndx")?;
                        }

                        // Same 1 MB cap as .strtab: in a section-stripped libil2cpp.so
                        // C++ nested generic decorated names can exceed 4 KB.
                        let name = if name_offset != 0 && u64::from(name_offset) < strsz {
                            self.view.read_utf8_cstring(
                                str_file_off.wrapping_add(u64::from(name_offset)),
                                str_file_off.wrapping_add(strsz),
                                1024 * 1024,
                                "DT_STRTAB",
                            )?
                        } else {
                            String::new()
                        };
                        symbols.push(ElfSymbol {
                            index,
                            name,
                            value,
                            size,
                            info,
                            other,
                            section_index,
                        });
                    }

                    self.dynamic_symbols = symbols;
                }
            }
        }

        if rela_va != 0 && rela_sz > 0 && !parsed_relocation_addresses.contains(&rela_va) {
            if let Some(rela_off) = self.try_map_virtual_range(rela_va, rela_sz) {
                parsed_relocation_addresses.insert(rela_va);
                let section = ElfSection {
                    index: -1,
                    name: ".rela.dyn".to_owned(),
                    section_type: ElfSectionType::RELA,
                    flags: 0,
                    address: rela_va,
                    file_offset: rela_off,
                    size: rela_sz,
                    link: 0,
                    info: 0,
                    alignment: self.pointer_size() as u64,
                    entry_size: rela_ent,
                };
                relocations.extend(self.parse_relocations(&section, &self.dynamic_symbols)?);
            }
        }

        if rel_va != 0 && rel_sz > 0 && !parsed_relocation_addresses.contains(&rel_va) {
            if let Some(rel_off) = self.try_map_virtual_range(rel_va, rel_sz) {
                parsed_relocation_addresses.insert(rel_va);
                let section = ElfSection {
                    index: -1,
                    name: ".rel.dyn".to_owned(),
                    section_type: ElfSectionType::REL,
                    flags: 0,
                    address: rel_va,
                    file_offset: rel_off,
                    size: rel_sz,
                    link: 0,
                    info: 0,
                    alignment: self.pointer_size() as u64,
                    entry_size: rel_ent,
                };
                relocations.extend(self.parse_relocations(&section, &self.dynamic_symbols)?);
            }
        }

        if jmprel_va != 0 && pltrel_sz > 0 && !parsed_relocation_addresses.contains(&jmprel_va) {
            if let Some(jmp_off) = self.try_map_virtual_range(jmprel_va, pltrel_sz) {
                parsed_relocation_addresses.insert(jmprel_va);
                let is_rela = pltrel_kind == 7;
                let section = ElfSection {
                    index: -1,
                    name: if is_rela {
                        ".rela.plt".to_owned()
                    } else {
                        ".rel.plt".to_owned()
                    },
                    section_type: if is_rela {
                        ElfSectionType::RELA
                    } else {
                        ElfSectionType::REL
                    },
                    flags: 0,
                    address: jmprel_va,
                    file_offset: jmp_off,
                    size: pltrel_sz,
                    link: 0,
                    info: 0,
                    alignment: self.pointer_size() as u64,
                    entry_size: if is_rela { rela_ent } else { rel_ent },
                };
                relocations.extend(self.parse_relocations(&section, &self.dynamic_symbols)?);
            }
        }

        if relr_va != 0 && relr_sz > 0 && !parsed_relocation_addresses.contains(&relr_va) {
            if let Some(relr_off) = self.try_map_virtual_range(relr_va, relr_sz) {
                parsed_relocation_addresses.insert(relr_va);
                relocations.extend(self.parse_relr_section(".relr.dyn", relr_off, relr_sz)?);
            }
        }

        if android_rela_va != 0
            && android_rela_sz > 0
            && !parsed_relocation_addresses.contains(&android_rela_va)
        {
            if let Some(a_rela_off) = self.try_map_virtual_range(android_rela_va, android_rela_sz) {
                parsed_relocation_addresses.insert(android_rela_va);
                relocations.extend(self.parse_android_packed_relocations(
                    ".rela.dyn",
                    a_rela_off,
                    android_rela_sz,
                    true,
                    &self.dynamic_symbols,
                )?);
            }
        }

        if android_rel_va != 0
            && android_rel_sz > 0
            && !parsed_relocation_addresses.contains(&android_rel_va)
        {
            if let Some(a_rel_off) = self.try_map_virtual_range(android_rel_va, android_rel_sz) {
                parsed_relocation_addresses.insert(android_rel_va);
                relocations.extend(self.parse_android_packed_relocations(
                    ".rel.dyn",
                    a_rel_off,
                    android_rel_sz,
                    false,
                    &self.dynamic_symbols,
                )?);
            }
        }

        Ok(())
    }

    /// Compute the dynamic symbol table entry count from the modern Android NDK /
    /// LLD `DT_GNU_HASH` (even with no `DT_HASH` and no section headers): take the
    /// maximum symbol index across all buckets and follow its chain to the
    /// terminating bit (bit 0 == 1); `symCount = maxIdx + 1`.
    fn try_count_symbols_from_gnu_hash(&self, gnu_hash_va: u64) -> Option<u64> {
        let header_off = self.try_map_virtual_range(gnu_hash_va, 16)?;

        let nbuckets = self.view.u32(header_off, "DT_GNU_HASH nbuckets").ok()?;
        let symoffset = self
            .view
            .u32(header_off.wrapping_add(4), "DT_GNU_HASH symoffset")
            .ok()?;
        let bloom_size = self
            .view
            .u32(header_off.wrapping_add(8), "DT_GNU_HASH bloom_size")
            .ok()?;
        if nbuckets == 0 || nbuckets > 500_000 || bloom_size > 500_000 {
            return None;
        }

        let bloom_bytes = u64::from(bloom_size) * self.pointer_size() as u64;
        let buckets_va = gnu_hash_va.wrapping_add(16).wrapping_add(bloom_bytes);
        let buckets_bytes = u64::from(nbuckets) * 4;
        let buckets_off = self.try_map_virtual_range(buckets_va, buckets_bytes)?;

        let mut max_sym = 0u32;
        for index in 0..nbuckets {
            let symbol = self
                .view
                .u32(
                    buckets_off.wrapping_add(u64::from(index) * 4),
                    "DT_GNU_HASH bucket",
                )
                .ok()?;
            if symbol > max_sym {
                max_sym = symbol;
            }
        }

        if max_sym < symoffset {
            let count = u64::from(symoffset);
            return if count > 0 { Some(count) } else { None };
        }

        let chains_va = buckets_va.wrapping_add(buckets_bytes);
        let mut idx = max_sym;
        for _guard in 0..500_000 {
            let chain_entry_va = chains_va.wrapping_add(u64::from(idx - symoffset) * 4);
            let chain_off = self.try_map_virtual_range(chain_entry_va, 4)?;

            let chain_value = self.view.u32(chain_off, "DT_GNU_HASH chain").ok()?;
            if chain_value & 1 != 0 {
                return Some(u64::from(idx) + 1);
            }

            idx = idx.wrapping_add(1);
        }

        None
    }

    fn build_got_and_plt_indexes(&mut self) {
        self.got_ranges = self
            .sections
            .iter()
            .filter(|section| section.name == ".got" || section.name == ".got.plt")
            .map(|section| section.address_range())
            .collect();

        self.plt_ranges = self
            .sections
            .iter()
            .filter(|section| {
                section.name == ".plt" || section.name == ".plt.sec" || section.name == ".plt.got"
            })
            .map(|section| section.address_range())
            .collect();
        let plt_range = {
            let mut plt = self.find_section(".plt");
            if plt.is_none() {
                plt = self.find_section(".plt.sec");
            }
            if plt.is_none() {
                plt = self.find_section(".plt.got");
            }
            plt.map(|section| section.address_range())
        };
        self.plt_range = plt_range;

        // A plain hash table written once and read-only afterwards. ImmutableDictionary
        // is a balanced tree: one node per entry, ~20 levels per lookup, while lookup by
        // address is among the hottest reads in the whole program.
        let mut relocation_index: khymics_core::FxIndexMap<u64, ElfRelocation> =
            khymics_core::FxIndexMap::with_capacity_and_hasher(self.relocations.len(), Default::default());
        let mut imports: khymics_core::FxIndexMap<u64, String> = khymics_core::FxIndexMap::default();
        let mut plt_relocations: Vec<ElfRelocation> = Vec::new();
        for relocation in &self.relocations {
            if relocation_index.contains_key(&relocation.offset) {
                self.diagnostics.warn(
                    "ELF_RELOC_DUPLICATE",
                    format!(
                        "地址 0x{:X} 有多条重定位；索引保留第一条。",
                        relocation.offset
                    ),
                    Some(relocation.offset),
                );
            } else {
                relocation_index.insert(relocation.offset, relocation.clone());
            }

            let is_plt = relocation.section_name.contains(".plt");
            if is_plt {
                plt_relocations.push(relocation.clone());
            }

            // Register only real PLT/JUMP_SLOT or undefined external import symbols
            // (SymbolValue == 0) as external import GOT slots; a .got slot for a symbol
            // defined inside this image (SymbolValue != 0) must never be mistaken for
            // an external import.
            if let Some(symbol_name) = &relocation.symbol_name {
                if !symbol_name.is_empty() {
                    let is_jump_slot = is_plt
                        || (self.machine == ElfMachine::AArch64
                            && relocation.relocation_type == 1026);
                    let is_external_got_symbol = !is_jump_slot
                        && relocation.symbol_value == 0
                        && ((self.machine == ElfMachine::AArch64
                            && relocation.relocation_type == 1025)
                            || self.is_in_got_range(relocation.offset));
                    if is_jump_slot || is_external_got_symbol {
                        imports
                            .entry(relocation.offset)
                            .or_insert_with(|| symbol_name.clone());
                    }
                }
            }
        }

        self.relocations_by_offset = relocation_index;
        self.imports_by_got_slot = imports;
        self.plt_relocations = plt_relocations;
    }

    fn is_in_got_range(&self, offset: u64) -> bool {
        self.got_ranges.iter().any(|range| range.contains(offset))
    }

    fn read_linked_string(
        &self,
        strings: &ElfSection,
        name_offset: u32,
        context: &str,
    ) -> Result<String, BinaryImageError> {
        if name_offset == 0 {
            return Ok(String::new());
        }

        if u64::from(name_offset) >= strings.size {
            return Err(BinaryImageError::invalid_data(format!(
                "{context} 的字符串偏移越过字符串表。"
            )));
        }

        self.view.read_utf8_cstring(
            strings.file_offset.wrapping_add(u64::from(name_offset)),
            strings.file_offset.wrapping_add(strings.size),
            1 << 20,
            context,
        )
    }
}

/// C# `ReadSleb128(ReadOnlySpan<byte> data, ref int cursor)`.
fn read_sleb128(data: &[u8], cursor: &mut usize) -> i64 {
    let mut result = 0u64;
    let mut shift = 0i32;
    let mut byte = 0u8;
    while *cursor < data.len() {
        byte = data[*cursor];
        *cursor += 1;
        if shift < 64 {
            result |= u64::from(byte & 0x7F) << shift;
        }

        shift += 7;
        if byte & 0x80 == 0 || shift >= 70 {
            break;
        }
    }

    if shift < 64 && byte & 0x40 != 0 {
        result |= u64::MAX << shift;
    }

    result as i64
}
