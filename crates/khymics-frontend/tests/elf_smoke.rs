//! Smoke test against the real oracle binary. Skipped unless `KHYMICS_TEST_ELF` is set.

use std::path::PathBuf;

use khymics_frontend::binary::binary_image::{BinaryArchitecture, BinaryFormat};
use khymics_frontend::binary::elf_image::ElfImage;

#[test]
fn parses_the_real_libil2cpp() {
    let Ok(path) = std::env::var("KHYMICS_TEST_ELF") else {
        return;
    };

    let image = ElfImage::load(&PathBuf::from(path)).expect("load libil2cpp.so");
    assert_eq!(image.format(), BinaryFormat::Elf);
    assert_eq!(image.architecture(), BinaryArchitecture::AArch64);
    assert_eq!(image.pointer_size(), 8);
    assert_ne!(image.entry_point(), 0);
    assert!(image.find_named_section(".text").is_some());
    assert!(image.find_named_section(".eh_frame").is_some());

    let symbols = image.symbols();
    assert!(!symbols.is_empty(), "no symbols parsed");
    assert!(
        symbols
            .iter()
            .any(|symbol| symbol.name == "il2cpp_runtime_class_init"),
        "dynamic symbol il2cpp_runtime_class_init not found"
    );
}
