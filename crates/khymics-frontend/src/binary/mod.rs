//! ELF, PE, and Mach-O image loading. Mirrors `Khymics.Decompiler/Binary`.

pub mod binary_image;
pub mod binary_image_loader;
pub mod eh_frame;
pub mod eh_frame_cie_reader;
pub mod eh_frame_encoding;
pub mod eh_frame_models;
pub mod eh_frame_reader;
pub mod elf_file_reads;
pub mod elf_image;
pub mod elf_image_parsing;
pub mod elf_models;
pub mod elf_native_indexes;
pub mod elf_native_parsing;
pub mod elf_plt_symbols;
pub mod error;
pub mod first_argument_return;
pub mod il2cpp_defaults_locator;
pub mod little_endian_view;
pub mod lsda_reader;
pub mod macho_image;
pub mod pe_image;
