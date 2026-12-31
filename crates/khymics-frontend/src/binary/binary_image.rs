//! Port of `Khymics.Decompiler/Binary/IBinaryImage.cs` (the interface and its
//! record types; the loader lives in [`super::binary_image_loader`]).
//!
//! `IBinaryImage` decouples the core session, metadata discovery, relocation and
//! disassembly layers from the Android AArch64 `ElfImage` so Windows
//! (`GameAssembly.dll`), iOS/macOS (`UnityFramework`) and multi-architecture
//! binaries share one memory/symbol/relocation view.

use khymics_core::model::diagnostics::DiagnosticBag;

use super::error::BinaryImageError;

/// `enum BinaryFormat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryFormat {
    Elf,
    Pe,
    MachO,
}

/// `enum BinaryArchitecture`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BinaryArchitecture {
    Unknown = 0,
    Arm32,
    AArch64,
    X86,
    X64,
    RiscV32,
    RiscV64,
}

/// `BinarySectionRange`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinarySectionRange {
    pub name: String,
    pub virtual_address: u64,
    pub size: u64,
    pub is_readable: bool,
    pub is_writable: bool,
    pub is_executable: bool,
}

impl BinarySectionRange {
    pub fn new(
        name: impl Into<String>,
        virtual_address: u64,
        size: u64,
        is_readable: bool,
        is_writable: bool,
        is_executable: bool,
    ) -> Self {
        Self {
            name: name.into(),
            virtual_address,
            size,
            is_readable,
            is_writable,
            is_executable,
        }
    }
}

/// `BinarySymbol`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinarySymbol {
    pub name: String,
    pub virtual_address: u64,
    pub size: u64,
    pub is_imported: bool,
}

impl BinarySymbol {
    /// C# `new BinarySymbol(name, virtualAddress, size)` — `IsImported` defaults to `false`.
    pub fn new(name: impl Into<String>, virtual_address: u64, size: u64) -> Self {
        Self {
            name: name.into(),
            virtual_address,
            size,
            is_imported: false,
        }
    }

    /// C# `new BinarySymbol(name, virtualAddress, size, IsImported: ...)`.
    pub fn with_imported(
        name: impl Into<String>,
        virtual_address: u64,
        size: u64,
        is_imported: bool,
    ) -> Self {
        Self {
            name: name.into(),
            virtual_address,
            size,
            is_imported,
        }
    }
}

/// Unified executable-image abstraction (ELF / PE-COFF / Mach-O).
pub trait BinaryImage {
    fn format(&self) -> BinaryFormat;

    fn architecture(&self) -> BinaryArchitecture;

    fn source_name(&self) -> &str;

    fn pointer_size(&self) -> i32;

    fn entry_point(&self) -> u64;

    fn diagnostics(&self) -> &DiagnosticBag;

    fn read_bytes(&self, virtual_address: u64, size: i32) -> Result<&[u8], BinaryImageError>;

    fn try_read_uint32(&self, virtual_address: u64) -> Option<u32>;

    fn try_read_uint64(&self, virtual_address: u64) -> Option<u64>;

    fn try_read_pointer(&self, virtual_address: u64) -> Option<u64>;

    fn read_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError>;

    fn read_relocated_pointer(&self, virtual_address: u64) -> Result<u64, BinaryImageError>;

    fn try_read_cstring(&self, virtual_address: u64, maximum_bytes: i32) -> Option<String>;

    fn try_virtual_address_to_file_offset(&self, virtual_address: u64) -> Option<u64>;

    fn is_read_only_virtual_address(&self, virtual_address: u64) -> bool;

    fn try_get_relocation_target(&self, address: u64) -> Option<u64>;

    fn try_get_import_for_got_slot(&self, address: u64) -> Option<String>;

    fn find_named_section(&self, name: &str) -> Option<BinarySectionRange>;

    fn symbols(&self) -> Vec<BinarySymbol>;
}

/// `maximumBytes = 4096` default for the C# `TryReadCString` overload.
pub const DEFAULT_MAX_CSTRING_BYTES: i32 = 4096;
