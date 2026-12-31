//! Port of `Khymics.Decompiler/Metadata/GlobalMetadataModels.cs`.

/// `GlobalMetadataTable`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalMetadataTable {
    pub index: i32,
    pub name: String,
    pub offset: i32,
    pub size: i32,
    pub extra_fields: Vec<i32>,
}

impl GlobalMetadataTable {
    pub fn new(
        index: i32,
        name: impl Into<String>,
        offset: i32,
        size: i32,
        extra_fields: Vec<i32>,
    ) -> Self {
        Self {
            index,
            name: name.into(),
            offset,
            size,
            extra_fields,
        }
    }

    /// C# `checked(Offset + Size)`.
    pub fn end(&self) -> Result<i32, super::BinaryImageError> {
        self.offset
            .checked_add(self.size)
            .ok_or(super::BinaryImageError::Overflow)
    }
}

/// `enum StringLiteralLayout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StringLiteralLayout {
    LengthAndOffset8,
    OffsetOnly4,
}
