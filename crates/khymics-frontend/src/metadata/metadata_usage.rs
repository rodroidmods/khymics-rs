//! Port of `Khymics.Decompiler/Metadata/MetadataUsage.cs`.

use super::BinaryImageError;

/// `enum MetadataUsageKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum MetadataUsageKind {
    Invalid = 0,
    TypeInfo = 1,
    Type = 2,
    Method = 3,
    Field = 4,
    String = 5,
    GenericMethod = 6,
    FieldData = 7,
}

/// `MetadataUsage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MetadataUsage {
    pub kind: MetadataUsageKind,
    pub index: u32,
    pub encoded_token: u32,
}

impl MetadataUsage {
    pub fn new(kind: MetadataUsageKind, index: u32, encoded_token: u32) -> Self {
        Self {
            kind,
            index,
            encoded_token,
        }
    }

    pub fn is_type(&self) -> bool {
        matches!(
            self.kind,
            MetadataUsageKind::TypeInfo | MetadataUsageKind::Type
        )
    }
}

impl Default for MetadataUsage {
    fn default() -> Self {
        Self {
            kind: MetadataUsageKind::Invalid,
            index: 0,
            encoded_token: 0,
        }
    }
}

/// `MetadataUsageEncoding`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetadataUsageEncoding {
    pub kind_mask: u32,
    pub kind_shift: i32,
    pub index_mask: u32,
    pub index_shift: i32,
    pub required_mask: u32,
    pub required_value: u32,
    pub omit_il2cpp_type: bool,
}

impl MetadataUsageEncoding {
    pub fn top_three_bits() -> Self {
        Self::new(0xE000_0000, 29, 0x1FFF_FFFE, 1, 1, 1, false)
    }

    /// Unity 6000.6+ (metadata v108): `kIl2CppMetadataUsageIl2CppType` removed.
    pub fn v108() -> Self {
        Self::new(0xE000_0000, 29, 0x1FFF_FFFE, 1, 1, 1, true)
    }

    /// Unity 2019–2020.1 (metadata v24): no bit0 marker, low 29 bits hold the index.
    pub fn legacy_v24() -> Self {
        Self::new(0xE000_0000, 29, 0x1FFF_FFFF, 0, 0, 0, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind_mask: u32,
        kind_shift: i32,
        index_mask: u32,
        index_shift: i32,
        required_mask: u32,
        required_value: u32,
        omit_il2cpp_type: bool,
    ) -> Self {
        Self::validate_mask(kind_mask, kind_shift, "kind_mask");
        Self::validate_mask(index_mask, index_shift, "index_mask");
        assert_eq!(
            kind_mask & index_mask,
            0,
            "kind mask 与 index mask 不能重叠。"
        );
        assert_eq!(
            required_value & !required_mask,
            0,
            "required value 不能设置 mask 之外的位。"
        );
        assert_eq!(
            required_mask & (kind_mask | index_mask),
            0,
            "required mask 不能与 kind/index mask 重叠。"
        );

        Self {
            kind_mask,
            kind_shift,
            index_mask,
            index_shift,
            required_mask,
            required_value,
            omit_il2cpp_type,
        }
    }

    pub fn for_version(metadata_version: i32) -> Self {
        if metadata_version >= 108 {
            Self::v108()
        } else if metadata_version <= 24 {
            Self::legacy_v24()
        } else {
            Self::top_three_bits()
        }
    }

    pub fn try_decode(&self, token: u32, usage: &mut MetadataUsage) -> bool {
        if (token & self.required_mask) != self.required_value {
            *usage = MetadataUsage::default();
            return false;
        }

        let raw_kind = (token & self.kind_mask) >> self.kind_shift;
        let kind = if self.omit_il2cpp_type {
            match raw_kind {
                1 => MetadataUsageKind::TypeInfo,
                2 => MetadataUsageKind::Method,
                3 => MetadataUsageKind::Field,
                4 => MetadataUsageKind::String,
                5 => MetadataUsageKind::GenericMethod,
                6 => MetadataUsageKind::FieldData,
                _ => MetadataUsageKind::Invalid,
            }
        } else {
            match raw_kind {
                1 => MetadataUsageKind::TypeInfo,
                2 => MetadataUsageKind::Type,
                3 => MetadataUsageKind::Method,
                4 => MetadataUsageKind::Field,
                5 => MetadataUsageKind::String,
                6 => MetadataUsageKind::GenericMethod,
                7 => MetadataUsageKind::FieldData,
                _ => MetadataUsageKind::Invalid,
            }
        };

        if kind == MetadataUsageKind::Invalid {
            *usage = MetadataUsage::default();
            return false;
        }

        let index = (token & self.index_mask) >> self.index_shift;
        *usage = MetadataUsage::new(kind, index, token);
        true
    }

    pub fn decode(&self, token: u32) -> Result<MetadataUsage, BinaryImageError> {
        let mut usage = MetadataUsage::default();
        if !self.try_decode(token, &mut usage) {
            return Err(BinaryImageError::invalid_data(format!(
                "metadata usage token 0x{token:08X} 不满足当前编码策略。"
            )));
        }
        Ok(usage)
    }

    pub fn encode(&self, kind: MetadataUsageKind, index: u32) -> Result<u32, BinaryImageError> {
        let raw_kind: u32 = if self.omit_il2cpp_type {
            match kind {
                MetadataUsageKind::TypeInfo => 1,
                MetadataUsageKind::Method => 2,
                MetadataUsageKind::Field => 3,
                MetadataUsageKind::String => 4,
                MetadataUsageKind::GenericMethod => 5,
                MetadataUsageKind::FieldData => 6,
                _ => {
                    return Err(BinaryImageError::argument_out_of_range(
                        "v108 编码不支持该 usage kind。",
                    ));
                }
            }
        } else {
            match kind {
                MetadataUsageKind::TypeInfo
                | MetadataUsageKind::Type
                | MetadataUsageKind::Method
                | MetadataUsageKind::Field
                | MetadataUsageKind::String
                | MetadataUsageKind::GenericMethod
                | MetadataUsageKind::FieldData => kind as u32,
                _ => {
                    return Err(BinaryImageError::argument_out_of_range(
                        "不能编码未知 usage kind。",
                    ));
                }
            }
        };

        let kind_bits = Self::encode_component(raw_kind, self.kind_shift, self.kind_mask, "kind")?;
        let index_bits = Self::encode_component(index, self.index_shift, self.index_mask, "index")?;
        Ok(self.required_value | kind_bits | index_bits)
    }

    fn encode_component(
        value: u32,
        shift: i32,
        mask: u32,
        context: &str,
    ) -> Result<u32, BinaryImageError> {
        let shifted = (value as u64) << shift;
        if shifted > u32::MAX as u64 || ((shifted as u32) & !mask) != 0 {
            return Err(BinaryImageError::argument_out_of_range(format!(
                "{context}={value} 超过编码 mask 可表达范围。"
            )));
        }
        Ok((shifted as u32) & mask)
    }

    fn validate_mask(mask: u32, shift: i32, parameter: &str) {
        assert_ne!(mask, 0, "编码 mask 不能为零。");
        assert!((0..=31).contains(&shift), "编码 shift 必须在 0..31。");
        let lower_bits = if shift == 0 {
            0u32
        } else {
            (1u32 << shift) - 1
        };
        assert_eq!(
            mask & lower_bits,
            0,
            "编码 mask 在 shift 以下仍有置位。{parameter}"
        );
    }
}
