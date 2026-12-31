//! Port of `Khymics.Decompiler/Metadata/FlagsEnums.cs`.
//!
//! 标了 `[System.Flags]` 的枚举（类型下标），委托给通用
//! [`CustomAttributeCatalog`](crate::metadata::custom_attribute_reader::CustomAttributeCatalog)
//! （兼容 v24–v40+）。发射层据此把组合值写成成员按位或
//! （`BindingFlags.Instance | BindingFlags.NonPublic`），不写 `(BindingFlags)36`。

use indexmap::IndexSet;

use super::global_metadata::GlobalMetadata;
use super::metadata_members::MetadataMemberModel;
use crate::metadata::custom_attribute_reader::CustomAttributeCatalog;

/// `FlagsEnums`.
pub struct FlagsEnums;

impl FlagsEnums {
    /// `FlagsEnums.Read`.
    pub fn read(metadata: &GlobalMetadata, model: &MetadataMemberModel) -> IndexSet<i32> {
        CustomAttributeCatalog::read(metadata, model, None).get_flags_enums()
    }
}
