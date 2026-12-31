//! Differential test against the C# CLI's `metadata-members` output.
//! Skipped unless `KHYMICS_TEST_METADATA` is set.

use std::path::PathBuf;

use khymics_frontend::metadata::global_metadata::GlobalMetadata;
use khymics_frontend::metadata::metadata_member_reader::try_read;

#[test]
fn metadata_counts_match_the_csharp_oracle() {
    let Ok(path) = std::env::var("KHYMICS_TEST_METADATA") else {
        return;
    };

    let metadata = GlobalMetadata::load(&PathBuf::from(path)).expect("load global-metadata.dat");
    assert_eq!(metadata.version(), 31);

    let model = try_read(&metadata).expect("exact member model");
    assert_eq!(model.types.len(), 11186);
    assert_eq!(model.methods.len(), 79728);
    assert_eq!(model.fields.len(), 54194);
    assert_eq!(model.parameters.len(), 78995);
    assert_eq!(model.properties.len(), 13000);
    assert_eq!(model.events.len(), 557);
    assert_eq!(model.images.len(), 87);
    assert_eq!(model.nested_type_indices.len(), 3654);
    assert_eq!(model.interface_type_indices.len(), 3284);
    assert_eq!(model.generic_containers.len(), 1473);
    assert_eq!(model.generic_parameters.len(), 2524);
}

#[test]
fn system_string_members_match_the_csharp_oracle() {
    let Ok(path) = std::env::var("KHYMICS_TEST_METADATA") else {
        return;
    };

    let metadata = GlobalMetadata::load(&PathBuf::from(path)).expect("load global-metadata.dat");
    let model = try_read(&metadata).expect("exact member model");

    let string_type = model
        .types
        .iter()
        .find(|ty| ty.name == "String" && ty.namespace == "System")
        .expect("System.String");

    assert_eq!(string_type.index, 2862);
    assert_eq!(string_type.fields.start, 21023);
    assert_eq!(string_type.fields.count, 7);
    assert_eq!(string_type.methods.start, 22845);

    let equals_helper = &model.methods[22845];
    assert_eq!(equals_helper.name, "EqualsHelper");
    assert_eq!(equals_helper.flags, 0x91);
    assert_eq!(equals_helper.return_type_index, 11214);
    assert_eq!(equals_helper.parameter_start, 17482);
    assert_eq!(equals_helper.parameter_count, 2);
    assert_eq!(equals_helper.token, 0x6000219);

    let str_a = &model.parameters[17482];
    assert_eq!(str_a.name, "strA");
    assert_eq!(str_a.type_index, 19201);
    assert_eq!(str_a.token, 0x8000350);
}
