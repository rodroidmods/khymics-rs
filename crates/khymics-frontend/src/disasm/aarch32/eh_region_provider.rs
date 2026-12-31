//! AArch32 `.ARM.exidx` / `.ARM.extab` exception-region provider.
//!
//! ARM EHABI stores unwinding and exception tables in `.ARM.exidx` plus
//! `.ARM.extab` (or a linker-merged section such as `.ARM.extabil2cpp`).
//! Functions with C++ handlers use the generic model: the extab entry starts
//! with a `prel31` personality routine pointer, followed by a layout word
//! whose top byte counts additional unwind-instruction words and whose low
//! 24 bits are unwind instructions; the GNU LSDA starts right after those
//! instruction words. Out-of-line compact-model entries carry descriptors
//! directly (cleanup / catch / exception-spec records). Inline compact entries
//! cannot have descriptors and therefore have no exception regions.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::binary::eh_frame_reader::EhFrameReader;
use crate::binary::elf_image::ElfImage;
use crate::binary::lsda_reader::{LsdaAction, LsdaCallSite};

use crate::disasm::exception_region_provider::{
    EhFrameExceptionRegionProvider, IExceptionRegionProvider,
};

struct EhabiEntry {
    word1_address: u64,
    word1: u32,
    function_end: u64,
}

pub struct EhabiExceptionRegionProvider {
    image: Arc<ElfImage>,
    entries: HashMap<u64, EhabiEntry>,
    cache: Mutex<HashMap<u64, Vec<LsdaCallSite>>>,
    raw_cache: Mutex<HashMap<u64, Vec<LsdaCallSite>>>,
}

impl EhabiExceptionRegionProvider {
    pub fn create(image: impl Into<Arc<ElfImage>>) -> Self {
        let image: Arc<ElfImage> = image.into();
        let mut entries: HashMap<u64, EhabiEntry> = HashMap::new();
        if let Some(section) = image.find_section(".ARM.exidx")
            && let Ok(bytes) = image.read_section(section)
        {
            let mut raw: Vec<(u64, u64, u32)> = Vec::new();
            for (index, chunk) in bytes.chunks_exact(8).enumerate() {
                let word0 = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let word1 = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                if word0 == 0 && word1 == 0 {
                    continue;
                }
                let entry_address = section.address.wrapping_add((index as u64) * 8);
                let start = prel31(entry_address, word0);
                raw.push((start, entry_address.wrapping_add(4), word1));
            }
            raw.sort_by_key(|(start, _, _)| *start);
            let starts: Vec<u64> = raw.iter().map(|(start, _, _)| *start).collect();
            let max_end = image
                .load_segments
                .iter()
                .filter(|segment| segment.is_executable())
                .map(|segment| {
                    segment
                        .virtual_address
                        .saturating_add(segment.memory_size)
                })
                .max()
                .unwrap_or(u64::MAX);
            for (start, word1_address, word1) in raw {
                if entries.contains_key(&start) {
                    continue;
                }
                let function_end = match starts.binary_search(&start) {
                    Ok(index) => starts.get(index + 1).copied().unwrap_or(max_end),
                    Err(_) => max_end,
                };
                entries.insert(
                    start,
                    EhabiEntry {
                        word1_address,
                        word1,
                        function_end,
                    },
                );
            }
        }
        Self {
            image,
            entries,
            cache: Mutex::new(HashMap::new()),
            raw_cache: Mutex::new(HashMap::new()),
        }
    }

    pub fn functions_with_exception_data(&self) -> usize {
        self.entries.len()
    }

    fn resolve_raw(&self, entry_address: u64) -> Vec<LsdaCallSite> {
        let Some(entry) = self.entries.get(&entry_address) else {
            return Vec::new();
        };
        let word1 = entry.word1;
        if word1 <= 1 || (word1 & 0x8000_0000) != 0 {
            return Vec::new();
        }
        let target = prel31(entry.word1_address, word1);
        let Some(header) = self.image.try_read_uint32(target) else {
            return Vec::new();
        };
        if (header & 0x8000_0000) != 0 {
            return self.parse_compact(header, target, entry_address, entry.function_end);
        }
        let Some(layout) = self.image.try_read_uint32(target.wrapping_add(4)) else {
            return Vec::new();
        };
        let extra_words = ((layout >> 24) & 0xFF) as u64;
        let lsda_address = target
            .wrapping_add(8)
            .wrapping_add(extra_words.wrapping_mul(4));
        match EhFrameReader::try_read_lsda(
            &self.image,
            lsda_address,
            entry_address,
            entry.function_end,
        ) {
            Some(table) => table.call_sites,
            None => Vec::new(),
        }
    }

    fn parse_compact(
        &self,
        header: u32,
        target: u64,
        function_start: u64,
        function_end: u64,
    ) -> Vec<LsdaCallSite> {
        let personality = (header >> 24) & 0xF;
        let extra_words = match personality {
            0 => 0u64,
            1 | 2 => ((header >> 16) & 0xFF) as u64,
            _ => return Vec::new(),
        };
        let wide = personality == 2;
        let mut pos = target.wrapping_add(4 + extra_words * 4);
        let mut sites: Vec<LsdaCallSite> = Vec::new();
        for _ in 0..4096 {
            let (length, offset, word_after) = if wide {
                let Some(length) = self.image.try_read_uint32(pos) else {
                    break;
                };
                if length == 0 {
                    break;
                }
                let Some(offset) = self.image.try_read_uint32(pos.wrapping_add(4)) else {
                    break;
                };
                (u64::from(length), u64::from(offset), pos.wrapping_add(8))
            } else {
                let Some(word) = self.image.try_read_uint32(pos) else {
                    break;
                };
                let length = u64::from(word & 0xFFFF);
                let offset = u64::from((word >> 16) & 0xFFFF);
                if length == 0 && offset == 0 {
                    break;
                }
                (length, offset, pos.wrapping_add(4))
            };
            let scope_length = length & !1;
            let scope_offset = offset & !1;
            if scope_length == 0 {
                break;
            }
            let start = function_start.wrapping_add(scope_offset);
            if start < function_start
                || start
                    .checked_add(scope_length)
                    .is_none_or(|end| end > function_end)
            {
                break;
            }
            pos = word_after;
            match (length & 1, offset & 1) {
                (0, 0) => {
                    let Some(word) = self.image.try_read_uint32(pos) else {
                        break;
                    };
                    let landing_pad = prel31(pos, word);
                    pos = pos.wrapping_add(4);
                    sites.push(LsdaCallSite::new(start, scope_length, landing_pad, 0, Vec::new()));
                }
                (1, 0) => {
                    let Some(word) = self.image.try_read_uint32(pos) else {
                        break;
                    };
                    let landing_pad = prel31(pos, word);
                    pos = pos.wrapping_add(4);
                    let Some(catch_word) = self.image.try_read_uint32(pos) else {
                        break;
                    };
                    pos = pos.wrapping_add(4);
                    let action = if catch_word == 0xFFFF_FFFF || catch_word == 0xFFFF_FFFE {
                        LsdaAction::new(1, 0, true)
                    } else {
                        LsdaAction::new(1, u64::from(catch_word), false)
                    };
                    sites.push(LsdaCallSite::new(
                        start,
                        scope_length,
                        landing_pad,
                        1,
                        vec![action],
                    ));
                }
                (0, 1) => {
                    let Some(word) = self.image.try_read_uint32(pos) else {
                        break;
                    };
                    pos = pos.wrapping_add(4);
                    let count = u64::from(word & 0x7FFF_FFFF);
                    pos = pos.wrapping_add(count.wrapping_mul(4));
                    if (word & 0x8000_0000) != 0 {
                        let Some(lp_word) = self.image.try_read_uint32(pos) else {
                            break;
                        };
                        let landing_pad = prel31(pos, lp_word);
                        pos = pos.wrapping_add(4);
                        if landing_pad != 0 {
                            sites.push(LsdaCallSite::new(
                                start,
                                scope_length,
                                landing_pad,
                                0,
                                Vec::new(),
                            ));
                        }
                    }
                }
                _ => break,
            }
        }
        sites
    }

    fn raw_regions_locked(&self, entry_address: u64) -> Vec<LsdaCallSite> {
        let mut raw_cache = self
            .raw_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cached) = raw_cache.get(&entry_address) {
            return cached.clone();
        }
        let resolved = self.resolve_raw(entry_address);
        raw_cache.insert(entry_address, resolved.clone());
        resolved
    }

    fn resolve(&self, entry_address: u64) -> Vec<LsdaCallSite> {
        let raw = self.raw_regions_locked(entry_address);
        if raw.is_empty() {
            Vec::new()
        } else {
            EhFrameExceptionRegionProvider::coalesce(&raw)
        }
    }
}

impl IExceptionRegionProvider for EhabiExceptionRegionProvider {
    fn try_get_regions(&self, entry_address: u64) -> Option<Vec<LsdaCallSite>> {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cached) = cache.get(&entry_address) {
            return (!cached.is_empty()).then(|| cached.clone());
        }
        let resolved = self.resolve(entry_address);
        cache.insert(entry_address, resolved.clone());
        (!resolved.is_empty()).then_some(resolved)
    }

    fn try_get_raw_regions(&self, entry_address: u64) -> Option<Vec<LsdaCallSite>> {
        let resolved = self.raw_regions_locked(entry_address);
        (!resolved.is_empty()).then_some(resolved)
    }
}

fn prel31(place: u64, word: u32) -> u64 {
    let value = (((word & 0x7FFF_FFFF) << 1) as i32) >> 1;
    place.wrapping_add(value as i64 as u64) & 0xFFFF_FFFF
}
