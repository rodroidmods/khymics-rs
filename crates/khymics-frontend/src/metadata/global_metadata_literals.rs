//! Port of `Khymics.Decompiler/Metadata/GlobalMetadataLiterals.cs`.
//!
//! String-literal table layout detection and decoding. C# splits this across a
//! partial `GlobalMetadata`; Rust keeps the same type in a sibling module.

use super::global_metadata::GlobalMetadata;
use super::global_metadata_models::{GlobalMetadataTable, StringLiteralLayout};

impl GlobalMetadata {
    pub fn literal_layout(&self) -> Option<StringLiteralLayout> {
        *self.ensure_literal_layout()
    }

    pub fn string_literal_count(&self) -> i32 {
        let width = self.literal_width();
        if width == 0 {
            return 0;
        }
        let Some(literals) = self.tables_by_name.get("stringLiteral") else {
            return 0;
        };

        let raw_entries = literals.size / width;
        if width == 4 && raw_entries > 0 {
            if let Some(data) = self.tables_by_name.get("stringLiteralData") {
                if self.has_trailing_offset_sentinel(literals, data, raw_entries) {
                    return raw_entries - 1;
                }
            }
        }

        raw_entries
    }

    pub fn string_literal_at(&self, index: i32) -> Option<String> {
        let bytes = self.try_get_string_literal_bytes(index)?;
        match std::str::from_utf8(bytes) {
            Ok(value) => Some(value.to_string()),
            // C# source may contain lone UTF-16 surrogates written as non-standard
            // UTF-8/WTF-8; fall back to replacement decoding instead of dropping it.
            Err(_) => Some(String::from_utf8_lossy(bytes).into_owned()),
        }
    }

    pub fn try_get_string_literal_bytes(&self, index: i32) -> Option<&[u8]> {
        let width = self.literal_width();
        if width == 0 || index < 0 {
            return None;
        }
        let literals = self.tables_by_name.get("stringLiteral")?;
        if index >= self.string_literal_count() {
            return None;
        }
        let data = self.tables_by_name.get("stringLiteralData")?;
        let (offset, length) = self.try_get_literal_range(index, width, literals, data)?;
        self.view
            .slice_memory(
                (data.offset + offset) as u64,
                length as u64,
                &format!("字符串字面量[{index}]"),
            )
            .ok()
    }

    fn has_trailing_offset_sentinel(
        &self,
        literals: &GlobalMetadataTable,
        data: &GlobalMetadataTable,
        raw_entries: i32,
    ) -> bool {
        if raw_entries <= 0 {
            return false;
        }

        let last_entry = (literals.offset as i64 + (raw_entries as i64 - 1) * 4) as u64;
        let Ok(last_offset) = self.view.u32(last_entry, "字符串字面量尾项偏移") else {
            return false;
        };
        if last_offset != data.size as u32 {
            return false;
        }

        (!literals.extra_fields.is_empty() && literals.extra_fields[0] == raw_entries - 1)
            || (self.version >= 39 && (raw_entries > 1 || data.size == 0))
    }

    fn literal_width(&self) -> i32 {
        match self.literal_layout() {
            Some(StringLiteralLayout::LengthAndOffset8) => 8,
            Some(StringLiteralLayout::OffsetOnly4) => 4,
            None => 0,
        }
    }

    fn ensure_literal_layout(&self) -> &Option<StringLiteralLayout> {
        self.literal_layout
            .get_or_init(|| self.compute_literal_layout())
    }

    fn compute_literal_layout(&self) -> Option<StringLiteralLayout> {
        let literals = self.tables_by_name.get("stringLiteral")?;
        let data = self.tables_by_name.get("stringLiteralData")?;
        if literals.size == 0 {
            return None;
        }

        let mut widths = vec![8, 4];
        if !literals.extra_fields.is_empty() && literals.extra_fields[0] > 0 {
            let count = literals.extra_fields[0];
            if literals.size % count == 0 {
                let hinted = literals.size / count;
                if hinted == 4 || hinted == 8 {
                    widths.retain(|width| *width != hinted);
                    widths.insert(0, hinted);
                }
            } else if literals.size as i64 == (count as i64 + 1) * 4 {
                // v39+ stringLiterals table has one trailing sentinel offset:
                // count is the valid string count, size == (count + 1) * 4.
                widths.retain(|width| *width != 4);
                widths.insert(0, 4);
            }
        }

        let mut matches = Vec::with_capacity(2);
        for width in &widths {
            if self.validate_literal_layout(*width, literals, data) {
                matches.push(*width);
            }
        }

        if matches.len() == 1 {
            return Some(if matches[0] == 8 {
                StringLiteralLayout::LengthAndOffset8
            } else {
                StringLiteralLayout::OffsetOnly4
            });
        }

        if matches.len() == 2
            && !literals.extra_fields.is_empty()
            && literals.extra_fields[0] > 0
            && literals.size % literals.extra_fields[0] == 0
        {
            let hinted_width = literals.size / literals.extra_fields[0];
            if matches.contains(&hinted_width) {
                return Some(if hinted_width == 8 {
                    StringLiteralLayout::LengthAndOffset8
                } else {
                    StringLiteralLayout::OffsetOnly4
                });
            }
        }

        self.diagnostics.warn(
            "METADATA_LITERAL_LAYOUT",
            if matches.is_empty() {
                "字符串字面量表不满足 8 字节或 4 字节布局约束；不返回猜测结果。"
            } else {
                "字符串字面量表同时满足两种布局；不返回不确定结果。"
            },
            None,
        );
        None
    }

    fn validate_literal_layout(
        &self,
        width: i32,
        literals: &GlobalMetadataTable,
        data: &GlobalMetadataTable,
    ) -> bool {
        if width == 0 || literals.size % width != 0 {
            return false;
        }

        let count = literals.size / width;
        let mut invalid_utf8 = 0i32;
        // Tolerate a few WTF-8 / raw-binary strings, but reject the wrong layout
        // as soon as ranges are out of bounds or many strings are garbage.
        let max_invalid_utf8 = 4.max(count / 100);
        for index in 0..count {
            let Some((offset, length)) = self.try_get_literal_range(index, width, literals, data)
            else {
                return false;
            };

            let Ok(bytes) = self.view.slice_memory(
                (data.offset + offset) as u64,
                length as u64,
                &format!("字符串字面量[{index}]"),
            ) else {
                return false;
            };

            if std::str::from_utf8(bytes).is_err() {
                invalid_utf8 += 1;
                if invalid_utf8 > max_invalid_utf8 {
                    return false;
                }
            }
        }

        true
    }

    fn try_get_literal_range(
        &self,
        index: i32,
        width: i32,
        literals: &GlobalMetadataTable,
        data: &GlobalMetadataTable,
    ) -> Option<(i32, i32)> {
        let entry = (literals.offset as i64 + index as i64 * width as i64) as u64;
        let (offset, length) = if width == 8 {
            let raw_length = self.view.u32(entry, "字符串字面量 length").ok()?;
            let offset = self.view.i32(entry + 4, "字符串字面量 dataIndex").ok()?;
            if raw_length > i32::MAX as u32 {
                return None;
            }
            (offset, raw_length as i32)
        } else {
            let raw_offset = self.view.u32(entry, "字符串字面量 dataIndex").ok()?;
            if raw_offset > i32::MAX as u32 {
                return None;
            }
            let offset = raw_offset as i32;
            let count = literals.size / width;
            let following = if index + 1 < count {
                let raw_following = self
                    .view
                    .u32(entry + 4, "下一字符串字面量 dataIndex")
                    .ok()?;
                if raw_following > i32::MAX as u32 {
                    return None;
                }
                raw_following as i32
            } else {
                data.size
            };

            if following < offset {
                return None;
            }
            (offset, following - offset)
        };

        if offset >= 0 && length >= 0 && offset <= data.size && length <= data.size - offset {
            Some((offset, length))
        } else {
            None
        }
    }
}
