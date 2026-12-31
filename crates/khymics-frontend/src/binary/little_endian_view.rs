//! Port of `Khymics.Decompiler/Binary/LittleEndianView.cs`.
//!
//! Bounds-checked little-endian view over an immutable byte buffer. The C#
//! version holds a `ReadOnlyMemory<byte>`; here the buffer is shared through an
//! `Arc<[u8]>` so `ElfImage`, `PeImage` and `MachOImage` can keep it alive and
//! still hand out borrowed slices.

use std::sync::Arc;

use super::error::{BinaryImageError, checked_int, checked_uint};

/// A little-endian, bounds-checked byte view.
#[derive(Clone, Debug)]
pub struct LittleEndianView {
    data: Arc<[u8]>,
}

impl LittleEndianView {
    pub fn new(data: Arc<[u8]>) -> Self {
        Self { data }
    }

    pub fn from_bytes(data: Vec<u8>) -> Self {
        Self {
            data: Arc::from(data),
        }
    }

    pub fn from_slice(data: &[u8]) -> Self {
        Self {
            data: Arc::from(data),
        }
    }

    pub fn length(&self) -> usize {
        self.data.len()
    }

    pub fn memory(&self) -> &[u8] {
        &self.data
    }

    pub fn slice(&self, offset: u64, size: u64, context: &str) -> Result<&[u8], BinaryImageError> {
        if offset > self.data.len() as u64 || size > self.data.len() as u64 - offset {
            return Err(BinaryImageError::invalid_data(format!(
                "{context} 越过文件边界：offset=0x{offset:X}，size=0x{size:X}，file=0x{:X}",
                self.data.len()
            )));
        }

        let start = checked_int(offset)? as usize;
        let count = checked_int(size)? as usize;
        Ok(&self.data[start..start + count])
    }

    pub fn slice_memory(
        &self,
        offset: u64,
        size: u64,
        context: &str,
    ) -> Result<&[u8], BinaryImageError> {
        self.slice(offset, size, context)
    }

    pub fn u8(&self, offset: u64, context: &str) -> Result<u8, BinaryImageError> {
        Ok(self.slice(offset, 1, context)?[0])
    }

    pub fn u16(&self, offset: u64, context: &str) -> Result<u16, BinaryImageError> {
        let bytes = self.slice(offset, 2, context)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    pub fn u32(&self, offset: u64, context: &str) -> Result<u32, BinaryImageError> {
        let bytes = self.slice(offset, 4, context)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub fn i32(&self, offset: u64, context: &str) -> Result<i32, BinaryImageError> {
        let bytes = self.slice(offset, 4, context)?;
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub fn u64(&self, offset: u64, context: &str) -> Result<u64, BinaryImageError> {
        let bytes = self.slice(offset, 8, context)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    pub fn i64(&self, offset: u64, context: &str) -> Result<i64, BinaryImageError> {
        let bytes = self.slice(offset, 8, context)?;
        Ok(i64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    pub fn read_utf8_cstring(
        &self,
        offset: u64,
        exclusive_end: u64,
        maximum_bytes: i32,
        context: &str,
    ) -> Result<String, BinaryImageError> {
        if maximum_bytes <= 0 {
            return Err(BinaryImageError::argument_out_of_range(
                "字符串读取上限必须大于零。",
            ));
        }

        if exclusive_end > self.data.len() as u64 || offset >= exclusive_end {
            return Err(BinaryImageError::invalid_data(format!(
                "{context} 的字符串起点或终点越界。"
            )));
        }

        let available = exclusive_end - offset;
        let length = available.min(checked_uint(maximum_bytes as u64)? as u64);
        let bytes = self.slice(offset, length, context)?;
        let Some(terminator) = bytes.iter().position(|&byte| byte == 0) else {
            return Err(BinaryImageError::invalid_data(format!(
                "{context} 在允许范围内没有 NUL 终止符。"
            )));
        };

        std::str::from_utf8(&bytes[..terminator])
            .map(str::to_owned)
            .map_err(|_| BinaryImageError::invalid_data(format!("{context} 不是合法 UTF-8。")))
    }

    /// Same checks as [`Self::read_utf8_cstring`] but returns `None` instead of
    /// throwing: a full-image scan fails constantly, and exceptions would cost
    /// hundreds of milliseconds across thousands of misses.
    pub fn try_read_utf8_cstring(
        &self,
        offset: u64,
        exclusive_end: u64,
        maximum_bytes: i32,
    ) -> Result<Option<String>, BinaryImageError> {
        if maximum_bytes <= 0 {
            return Err(BinaryImageError::argument_out_of_range(
                "字符串读取上限必须大于零。",
            ));
        }

        if exclusive_end > self.data.len() as u64 || offset >= exclusive_end {
            return Ok(None);
        }

        let length = (exclusive_end - offset).min(checked_uint(maximum_bytes as u64)? as u64);
        let start = checked_int(offset)? as usize;
        let count = checked_int(length)? as usize;
        let bytes = &self.data[start..start + count];
        let Some(terminator) = bytes.iter().position(|&byte| byte == 0) else {
            return Ok(None);
        };

        match std::str::from_utf8(&bytes[..terminator]) {
            Ok(value) => Ok(Some(value.to_owned())),
            Err(_) => Ok(None),
        }
    }
}
