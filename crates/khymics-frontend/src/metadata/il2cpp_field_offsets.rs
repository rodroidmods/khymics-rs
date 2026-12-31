//! Port of `Khymics.Decompiler/Metadata/Il2CppFieldOffsets.cs`.

/// `THREAD_LOCAL_STATIC_MASK`.
pub const THREAD_LOCAL_STATIC_MASK: u32 = 0x8000_0000;

pub fn is_thread_local_static(offset: i32) -> bool {
    ((offset as u32) & THREAD_LOCAL_STATIC_MASK) != 0
}

pub fn thread_local_storage_offset(offset: i32) -> i32 {
    ((offset as u32) & !THREAD_LOCAL_STATIC_MASK) as i32
}

/// A registration `fieldOffsets` entry is bindable when it is a positive instance
/// offset, a ThreadStatic slot, or the legitimate zero first slot of a value type.
pub fn is_bindable_registration_offset(offset: i32, system_value_type_or_enum: bool) -> bool {
    offset > 0 || is_thread_local_static(offset) || (offset == 0 && system_value_type_or_enum)
}
