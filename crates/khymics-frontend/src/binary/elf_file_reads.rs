//! Port of `Khymics.Decompiler/Binary/ElfFileReads.cs`.

use super::elf_image::ElfImage;
use super::error::BinaryImageError;

impl ElfImage {
    pub fn read_uint32_at_file_offset(&self, file_offset: u64) -> Result<u32, BinaryImageError> {
        self.view.u32(file_offset, "文件偏移 u32")
    }

    pub fn read_uint64_at_file_offset(&self, file_offset: u64) -> Result<u64, BinaryImageError> {
        self.view.u64(file_offset, "文件偏移 u64")
    }

    pub fn read_cstring_at_file_offset(
        &self,
        file_offset: u64,
        maximum_bytes: i32,
    ) -> Result<String, BinaryImageError> {
        self.view.read_utf8_cstring(
            file_offset,
            self.view.length() as u64,
            maximum_bytes,
            "文件偏移 C 字符串",
        )
    }

    pub fn try_read_pointer(&self, virtual_address: u64) -> Option<u64> {
        if self.pointer_size() == 8 {
            return self.try_read_uint64(virtual_address);
        }

        self.try_read_uint32(virtual_address).map(u64::from)
    }
}
