//! Port of `Khymics.Decompiler/Metadata/Il2CppTypeBitfield.cs`.
//!
//! The `Il2CppType` bitfield has two layouts: 2021.1+ puts `byref` at bit 29,
//! 2020.x at bit 30. The layout is decided from the data (value types set the
//! top bit in the newer layout), not from a version number. The C# caches one
//! result per `ElfImage`; Rust keys a small process-wide map by image address.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::binary::elf_image::ElfImage;

pub const VALUE_TYPE_KIND: i32 = 0x11;
const SAMPLE_LIMIT: i32 = 4096;

fn cache() -> &'static Mutex<HashMap<usize, i32>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, i32>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn image_key(image: &ElfImage) -> usize {
    image as *const ElfImage as usize
}

/// Decide and record the byref bit for this image; an image is judged once.
pub fn detect(image: &ElfImage, table: u64, count: i32) -> i32 {
    let key = image_key(image);
    {
        let guard = cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(&known) = guard.get(&key) {
            return known;
        }
    }

    let mut value_types = 0i32;
    let mut flagged = 0i32;
    let mut index = 0i32;
    while index < count && value_types < SAMPLE_LIMIT {
        let Some(slot_disp) = (index as u64).checked_mul(image.pointer_size() as u64) else {
            break;
        };
        let Some(slot) = table.checked_add(slot_disp) else {
            break;
        };
        if image.try_read_pointer(slot).is_none() {
            break;
        }

        let pointer = match image.read_relocated_pointer(slot) {
            Ok(pointer) => pointer,
            Err(_) => break,
        };
        if pointer == 0 {
            index += 1;
            continue;
        }
        let Some(bits) = pointer
            .checked_add(image.pointer_size() as u64)
            .and_then(|address| image.try_read_uint32(address))
        else {
            index += 1;
            continue;
        };
        if ((bits >> 16) & 0xFF) != VALUE_TYPE_KIND as u32 {
            index += 1;
            continue;
        }

        value_types += 1;
        if (bits >> 31) != 0 {
            flagged += 1;
        }
        index += 1;
    }

    let bit = if value_types > 0 && flagged * 2 < value_types {
        30
    } else {
        29
    };
    let mut guard = cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.insert(key, bit);
    bit
}

/// The already-decided byref bit; defaults to the newer layout (29).
pub fn by_ref_bit(image: &ElfImage) -> i32 {
    let key = image_key(image);
    let guard = cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.get(&key).copied().unwrap_or(29)
}

pub fn is_by_ref(bits: u32, by_ref_bit: i32) -> bool {
    ((bits >> by_ref_bit) & 1) != 0
}

/// Mirror of the C# `internal static class Il2CppTypeBitfield`.
pub struct Il2CppTypeBitfield;

impl Il2CppTypeBitfield {
    pub fn detect(image: &ElfImage, table: u64, count: i32) -> i32 {
        detect(image, table, count)
    }

    pub fn by_ref_bit(image: &ElfImage) -> i32 {
        by_ref_bit(image)
    }

    pub fn is_by_ref(bits: u32, by_ref_bit: i32) -> bool {
        is_by_ref(bits, by_ref_bit)
    }
}
