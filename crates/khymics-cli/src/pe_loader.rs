//! Windows PE (`GameAssembly.dll`) loader bridge.
//!
//! The decompiler session consumes the shared ELF image model. For PE inputs we
//! map the PE image into a synthetic ELF64 container at the PE preferred image
//! base (preserving virtual addresses, sections, and base relocations as
//! `R_X86_64_RELATIVE` entries) and select the Win64 ABI for the session.

use std::path::PathBuf;

fn u16le(data: &[u8], offset: usize) -> Result<u16, String> {
    data.get(offset..offset + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or_else(|| "PE: truncated u16".to_string())
}

fn u32le(data: &[u8], offset: usize) -> Result<u32, String> {
    data.get(offset..offset + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| "PE: truncated u32".to_string())
}

fn u64le(data: &[u8], offset: usize) -> Result<u64, String> {
    data.get(offset..offset + 8)
        .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .ok_or_else(|| "PE: truncated u64".to_string())
}

struct Section {
    name: String,
    virtual_address: u64,
    virtual_size: u64,
    raw_offset: u64,
    raw_size: u64,
    characteristics: u32,
    mapped_size: u64,
}

fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) / align * align
}

fn write_u16(out: &mut [u8], offset: usize, value: u16) {
    out[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}
fn write_u32(out: &mut [u8], offset: usize, value: u32) {
    out[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn write_u64(out: &mut [u8], offset: usize, value: u64) {
    out[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}
fn write_i64(out: &mut [u8], offset: usize, value: i64) {
    out[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn pe_to_synthetic_elf(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 64 || &data[..2] != b"MZ" {
        return Err("PE: invalid MZ header".to_string());
    }
    let pe = u32le(data, 0x3c)? as usize;
    if data.get(pe..pe + 4) != Some(b"PE\0\0") {
        return Err("PE: invalid PE signature".to_string());
    }
    let coff = pe + 4;
    let machine = u16le(data, coff)?;
    if machine != 0x8664 {
        return Err(format!("PE: unsupported machine 0x{machine:04X} (only x86-64)"));
    }
    let section_count = u16le(data, coff + 2)? as usize;
    let optional_size = u16le(data, coff + 16)? as usize;
    let opt = coff + 20;
    if u16le(data, opt)? != 0x20b {
        return Err("PE: only PE32+ (x86-64) is supported".to_string());
    }
    let image_base = u64le(data, opt + 24)?;
    let entry_rva = u32le(data, opt + 16)? as u64;
    let data_dirs = opt + 112;
    let reloc_rva = u32le(data, data_dirs + 5 * 8)? as u64;
    let reloc_size = u32le(data, data_dirs + 5 * 8 + 4)? as u64;
    let pdata_rva = u32le(data, data_dirs + 3 * 8)? as u64;
    let pdata_size = u32le(data, data_dirs + 3 * 8 + 4)? as u64;
    let section_table = opt + optional_size;
    let mut sections = Vec::with_capacity(section_count);
    for index in 0..section_count {
        let at = section_table + index * 40;
        let raw_name = data
            .get(at..at + 8)
            .ok_or_else(|| "PE: truncated section header".to_string())?;
        let end = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
        let name = String::from_utf8_lossy(&raw_name[..end]).into_owned();
        let virtual_size = u32le(data, at + 8)? as u64;
        let virtual_address = u32le(data, at + 12)? as u64;
        let raw_size = u32le(data, at + 16)? as u64;
        let raw_offset = u32le(data, at + 20)? as u64;
        let characteristics = u32le(data, at + 36)?;
        let mapped_size = virtual_size.max(raw_size);
        if mapped_size == 0 {
            continue;
        }
        sections.push(Section {
            name,
            virtual_address,
            virtual_size,
            raw_offset,
            raw_size,
            characteristics,
            mapped_size,
        });
    }

    let map_va = |va: u64| -> Option<usize> {
        if va < image_base {
            return None;
        }
        let rva = va - image_base;
        for section in &sections {
            if rva >= section.virtual_address
                && rva < section.virtual_address + section.mapped_size
            {
                let offset = section.raw_offset + (rva - section.virtual_address);
                if offset < data.len() as u64 {
                    return Some(offset as usize);
                }
            }
        }
        None
    };

    let mut relocations: Vec<(u64, u64)> = Vec::new();
    if reloc_rva != 0 && reloc_size >= 8 {
        let mut pos = 0u64;
        while pos + 8 <= reloc_size {
            let Some(block_offset) = map_va(image_base + reloc_rva + pos) else {
                break;
            };
            let page_rva = u32le(data, block_offset)? as u64;
            let block_size = u32le(data, block_offset + 4)? as u64;
            if block_size < 8 || pos + block_size > reloc_size {
                break;
            }
            let count = (block_size - 8) / 2;
            for i in 0..count {
                let Some(entry_offset) =
                    map_va(image_base + reloc_rva + pos + 8 + i * 2)
                else {
                    break;
                };
                let entry = u16le(data, entry_offset)?;
                let kind = entry >> 12;
                let offset = u64::from(entry & 0x0fff);
                if kind == 3 || kind == 10 {
                    let slot = image_base + page_rva + offset;
                    if let Some(slot_offset) = map_va(slot) {
                        if slot_offset + 8 <= data.len() {
                            let target = u64le(data, slot_offset)?;
                            relocations.push((slot, target));
                        }
                    }
                }
            }
            pos += block_size;
        }
    }

    let mut runtime_functions: Vec<(u64, u64)> = Vec::new();
    if pdata_rva != 0 && pdata_size >= 12 {
        let mut pos = 0u64;
        while pos + 12 <= pdata_size {
            let Some(entry_offset) = map_va(image_base + pdata_rva + pos) else {
                break;
            };
            let begin = u64::from(u32le(data, entry_offset)?);
            let end = u64::from(u32le(data, entry_offset + 4)?);
            let unwind_rva = u64::from(u32le(data, entry_offset + 8)?);
            let is_chained = unwind_rva != 0
                && map_va(image_base + unwind_rva)
                    .is_some_and(|at| data[at] & 0x20 != 0);
            if end > begin {
                let start_va = image_base + begin;
                if is_chained
                    && let Some(last) = runtime_functions.last_mut()
                    && last.0 + last.1 == start_va
                {
                    last.1 = end - begin + last.1;
                } else {
                    runtime_functions.push((start_va, end - begin));
                }
            }
            pos += 12;
        }
    }

    let mut names: Vec<&str> = sections.iter().map(|s| s.name.as_str()).collect();
    names.push(".rela.dyn");
    names.push(".symtab");
    names.push(".strtab");
    names.push(".shstrtab");
    let mut shstr = vec![0u8];
    let mut name_offsets = Vec::with_capacity(names.len());
    for name in &names {
        name_offsets.push(shstr.len() as u32);
        shstr.extend_from_slice(name.as_bytes());
        shstr.push(0);
    }
    let ehsize = 64usize;
    let phentsize = 56usize;
    let shentsize = 64usize;
    let output_section_count = 1 + sections.len() + 4;
    let phoff = ehsize;
    let shoff = phoff + phentsize * sections.len();
    let shstr_off = shoff + shentsize * output_section_count;
    let mut cursor = align_up(shstr_off + shstr.len(), 0x1000);
    let mut file_sections = Vec::with_capacity(sections.len());
    for section in &sections {
        cursor = align_up(cursor, 0x1000);
        file_sections.push(cursor);
        cursor += section.mapped_size as usize;
    }
    cursor = align_up(cursor, 8);
    let rela_off = cursor;
    let rela_size = relocations.len() * 24;
    cursor += rela_size;
    cursor = align_up(cursor, 8);
    let symtab_off = cursor;
    let symtab_size = (1 + runtime_functions.len()) * 24;
    cursor += symtab_size;
    let strtab_off = cursor;
    cursor += 1;
    let mut out = vec![0u8; cursor];

    out[..4].copy_from_slice(b"\x7fELF");
    out[4] = 2;
    out[5] = 1;
    out[6] = 1;
    write_u16(&mut out, 16, 3);
    write_u16(&mut out, 18, 62);
    write_u32(&mut out, 20, 1);
    write_u64(&mut out, 24, if entry_rva != 0 { image_base + entry_rva } else { 0 });
    write_u64(&mut out, 32, phoff as u64);
    write_u64(&mut out, 40, shoff as u64);
    write_u32(&mut out, 48, 0);
    write_u16(&mut out, 52, ehsize as u16);
    write_u16(&mut out, 54, phentsize as u16);
    write_u16(&mut out, 56, sections.len() as u16);
    write_u16(&mut out, 58, shentsize as u16);
    write_u16(&mut out, 60, output_section_count as u16);
    write_u16(&mut out, 62, (output_section_count - 1) as u16);
    // strtab is just a single NUL byte; symbol names stay empty.
    out[strtab_off] = 0;

    for (index, section) in sections.iter().enumerate() {
        let flags = {
            let mut flags = 0u32;
            if section.characteristics & 0x4000_0000 != 0 {
                flags |= 4;
            }
            if section.characteristics & 0x8000_0000 != 0 {
                flags |= 2;
            }
            if section.characteristics & 0x2000_0000 != 0 {
                flags |= 1;
            }
            if flags == 0 { 4 } else { flags }
        };
        let at = phoff + index * phentsize;
        write_u32(&mut out, at, 1);
        write_u32(&mut out, at + 4, flags);
        write_u64(&mut out, at + 8, file_sections[index] as u64);
        write_u64(&mut out, at + 16, image_base + section.virtual_address);
        write_u64(&mut out, at + 24, image_base + section.virtual_address);
        write_u64(&mut out, at + 32, section.mapped_size);
        write_u64(&mut out, at + 40, section.mapped_size);
        write_u64(&mut out, at + 48, 0x1000);
    }

    for (index, section) in sections.iter().enumerate() {
        let file_offset = file_sections[index];
        let copy_size = section.raw_size.min(section.mapped_size) as usize;
        let raw_start = section.raw_offset as usize;
        if raw_start < data.len() {
            let end = (raw_start + copy_size).min(data.len());
            out[file_offset..file_offset + (end - raw_start)]
                .copy_from_slice(&data[raw_start..end]);
        }
    }

    for (index, section) in sections.iter().enumerate() {
        let flags = {
            let mut flags = 2u32;
            if section.characteristics & 0x8000_0000 != 0 {
                flags |= 1;
            }
            if section.characteristics & 0x2000_0000 != 0 {
                flags |= 4;
            }
            flags
        };
        let at = shoff + (index + 1) * shentsize;
        write_u32(&mut out, at, name_offsets[index]);
        write_u32(&mut out, at + 4, 1);
        write_u64(&mut out, at + 8, flags as u64);
        write_u64(&mut out, at + 16, image_base + section.virtual_address);
        write_u64(&mut out, at + 24, file_sections[index] as u64);
        write_u64(&mut out, at + 32, section.mapped_size);
        write_u32(&mut out, at + 40, 0);
        write_u32(&mut out, at + 44, 0);
        write_u64(&mut out, at + 48, 0x1000);
        write_u64(&mut out, at + 56, 0);
    }
    let rela_index = sections.len() + 1;
    let at = shoff + rela_index * shentsize;
    write_u32(&mut out, at, name_offsets[sections.len()]);
    write_u32(&mut out, at + 4, 4);
    write_u64(&mut out, at + 8, 0);
    write_u64(&mut out, at + 16, 0);
    write_u64(&mut out, at + 24, rela_off as u64);
    write_u64(&mut out, at + 32, rela_size as u64);
    write_u32(&mut out, at + 40, 0);
    write_u32(&mut out, at + 44, 0);
    write_u64(&mut out, at + 48, 8);
    write_u64(&mut out, at + 56, 24);

    let symtab_index = sections.len() + 2;
    let at = shoff + symtab_index * shentsize;
    write_u32(&mut out, at, name_offsets[sections.len() + 1]);
    write_u32(&mut out, at + 4, 2);
    write_u64(&mut out, at + 8, 0);
    write_u64(&mut out, at + 16, 0);
    write_u64(&mut out, at + 24, symtab_off as u64);
    write_u64(&mut out, at + 32, symtab_size as u64);
    write_u32(&mut out, at + 40, (sections.len() + 3) as u32);
    write_u32(&mut out, at + 44, 1);
    write_u64(&mut out, at + 48, 8);
    write_u64(&mut out, at + 56, 24);

    let strtab_index = sections.len() + 3;
    let at = shoff + strtab_index * shentsize;
    write_u32(&mut out, at, name_offsets[sections.len() + 2]);
    write_u32(&mut out, at + 4, 3);
    write_u64(&mut out, at + 8, 0);
    write_u64(&mut out, at + 16, 0);
    write_u64(&mut out, at + 24, strtab_off as u64);
    write_u64(&mut out, at + 32, 1);
    write_u32(&mut out, at + 40, 0);
    write_u32(&mut out, at + 44, 0);
    write_u64(&mut out, at + 48, 1);
    write_u64(&mut out, at + 56, 0);

    let shstr_index = sections.len() + 4;
    let at = shoff + shstr_index * shentsize;
    write_u32(&mut out, at, name_offsets[names.len() - 1]);
    write_u32(&mut out, at + 4, 3);
    write_u64(&mut out, at + 8, 0);
    write_u64(&mut out, at + 16, 0);
    write_u64(&mut out, at + 24, shstr_off as u64);
    write_u64(&mut out, at + 32, shstr.len() as u64);
    write_u32(&mut out, at + 40, 0);
    write_u32(&mut out, at + 44, 0);
    write_u64(&mut out, at + 48, 1);
    write_u64(&mut out, at + 56, 0);

    out[shstr_off..shstr_off + shstr.len()].copy_from_slice(&shstr);
    for (index, (start, size)) in runtime_functions.iter().enumerate() {
        let at = symtab_off + (index + 1) * 24;
        write_u32(&mut out, at, 0);
        out[at + 4] = 0x12;
        out[at + 5] = 0;
        write_u16(&mut out, at + 6, 1);
        write_u64(&mut out, at + 8, *start);
        write_u64(&mut out, at + 16, *size);
    }
    for (index, (slot, target)) in relocations.iter().enumerate() {
        let at = rela_off + index * 24;
        write_u64(&mut out, at, *slot);
        write_u64(&mut out, at + 8, 8);
        write_i64(&mut out, at + 16, *target as i64);
    }
    let _ = (sections.first().map(|s| s.virtual_size), &sections);
    Ok(out)
}

/// Returns the binary path to use for the session. PE inputs are translated to a
/// temporary synthetic ELF and mark the session for the Win64 ABI.
pub fn prepare_binary(path: &str) -> Result<(String, Option<PathBuf>), String> {
    let mut magic = [0u8; 2];
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    use std::io::Read as _;
    let read = file.read(&mut magic).map_err(|e| e.to_string())?;
    if read < 2 || magic != *b"MZ" {
        return Ok((path.to_string(), None));
    }
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let elf = pe_to_synthetic_elf(&data)?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_path = std::env::temp_dir().join(format!(
        "khymics-pe-{}-{stamp}.elf",
        std::process::id()
    ));
    std::fs::write(&temp_path, &elf).map_err(|e| e.to_string())?;
    // SAFETY: called on the CLI main/worker thread before session threads start.
    unsafe {
        std::env::set_var("KHYMICS_X64_WIN64", "1");
    }
    Ok((temp_path.to_string_lossy().into_owned(), Some(temp_path)))
}
