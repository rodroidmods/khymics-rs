//! Port of `Khymics.Decompiler/Metadata/MetadataCodec.cs`.

use khymics_core::evidence::EvidenceConfidence;

use super::BinaryImageError;
use super::adaptive_metadata_codec::AdaptiveMetadataCodec;
use super::fact_db::FactDb;
use super::global_metadata::GlobalMetadata;

/// `MetadataTableLayout`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataTableLayout {
    pub entry_size: i32,
    pub name_index_offset: i32,
    pub namespace_index_offset: Option<i32>,
    pub token_offset: Option<i32>,
    pub type_index_offset: Option<i32>,
    pub method_start_offset: Option<i32>,
    pub field_start_offset: Option<i32>,
    pub confidence: EvidenceConfidence,
}

impl MetadataTableLayout {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        entry_size: i32,
        name_index_offset: i32,
        namespace_index_offset: Option<i32>,
        token_offset: Option<i32>,
        type_index_offset: Option<i32>,
        method_start_offset: Option<i32>,
        field_start_offset: Option<i32>,
        confidence: EvidenceConfidence,
    ) -> Self {
        Self {
            entry_size,
            name_index_offset,
            namespace_index_offset,
            token_offset,
            type_index_offset,
            method_start_offset,
            field_start_offset,
            confidence,
        }
    }
}

/// `MetadataCodecLayout`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataCodecLayout {
    pub types: MetadataTableLayout,
    pub methods: MetadataTableLayout,
    pub fields: MetadataTableLayout,
}

impl MetadataCodecLayout {
    pub fn new(
        types: MetadataTableLayout,
        methods: MetadataTableLayout,
        fields: MetadataTableLayout,
    ) -> Self {
        Self {
            types,
            methods,
            fields,
        }
    }
}

/// `IMetadataCodec`.
pub trait IMetadataCodec {
    fn version(&self) -> i32;

    fn layout(&self) -> &MetadataCodecLayout;

    fn populate_fact_db(&self, database: &mut FactDb);
}

/// `MetadataCodecFactory.Create`.
pub fn create<'a>(
    metadata: &'a GlobalMetadata,
) -> Result<Box<dyn IMetadataCodec + 'a>, BinaryImageError> {
    Ok(Box::new(AdaptiveMetadataCodec::new(metadata)?))
}
