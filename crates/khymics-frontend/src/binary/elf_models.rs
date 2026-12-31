//! Port of `Khymics.Decompiler/Binary/ElfModels.cs`.

/// `ElfClass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ElfClass {
    Invalid = 0,
    Elf32 = 1,
    Elf64 = 2,
}

impl ElfClass {
    pub fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Elf32,
            2 => Self::Elf64,
            _ => Self::Invalid,
        }
    }
}

/// `ElfMachine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum ElfMachine {
    Unknown = 0,
    X86 = 3,
    Arm = 40,
    X64 = 62,
    AArch64 = 183,
    RiscV = 243,
}

/// `[Flags] enum ElfSegmentPermissions`.
///
/// C# casts arbitrary bit patterns into the enum (`(ElfSegmentPermissions)(flags & 7)`),
/// which a Rust `enum` cannot represent, so this is a transparent newtype with
/// the same flag values and `HasFlag` semantics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ElfSegmentPermissions(pub u32);

impl ElfSegmentPermissions {
    pub const NONE: Self = Self(0);
    pub const EXECUTE: Self = Self(1);
    pub const WRITE: Self = Self(2);
    pub const READ: Self = Self(4);

    pub fn has_flag(self, flag: Self) -> bool {
        self.0 & flag.0 == flag.0
    }
}

/// `enum ElfSectionType : uint`.
///
/// A transparent newtype because the C# code casts arbitrary `uint` values into
/// it (`(ElfSectionType)_view.U32(...)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ElfSectionType(pub u32);

impl ElfSectionType {
    pub const NULL: Self = Self(0);
    pub const PROGRAM_BITS: Self = Self(1);
    pub const SYMBOL_TABLE: Self = Self(2);
    pub const STRING_TABLE: Self = Self(3);
    pub const RELA: Self = Self(4);
    pub const NO_BITS: Self = Self(8);
    pub const REL: Self = Self(9);
    pub const DYNAMIC_SYMBOLS: Self = Self(11);
    pub const RELR: Self = Self(19);
    pub const ANDROID_REL: Self = Self(0x6000_0001);
    pub const ANDROID_RELA: Self = Self(0x6000_0002);
    pub const GNU_RELR: Self = Self(0x6FFF_FF00);
}

/// `readonly record struct ElfAddressRange(ulong Start, ulong Size)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ElfAddressRange {
    pub start: u64,
    pub size: u64,
}

impl ElfAddressRange {
    pub fn new(start: u64, size: u64) -> Self {
        Self { start, size }
    }

    pub fn contains(&self, address: u64) -> bool {
        address >= self.start && address - self.start < self.size
    }
}

/// `ElfLoadSegment`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfLoadSegment {
    pub virtual_address: u64,
    pub file_offset: u64,
    pub file_size: u64,
    pub memory_size: u64,
    pub permissions: ElfSegmentPermissions,
    pub alignment: u64,
}

impl ElfLoadSegment {
    pub fn new(
        virtual_address: u64,
        file_offset: u64,
        file_size: u64,
        memory_size: u64,
        permissions: ElfSegmentPermissions,
        alignment: u64,
    ) -> Self {
        Self {
            virtual_address,
            file_offset,
            file_size,
            memory_size,
            permissions,
            alignment,
        }
    }

    pub fn is_readable(&self) -> bool {
        self.permissions.has_flag(ElfSegmentPermissions::READ)
    }

    pub fn is_writable(&self) -> bool {
        self.permissions.has_flag(ElfSegmentPermissions::WRITE)
    }

    pub fn is_executable(&self) -> bool {
        self.permissions.has_flag(ElfSegmentPermissions::EXECUTE)
    }

    pub fn contains_memory_address(&self, address: u64) -> bool {
        address >= self.virtual_address && address - self.virtual_address < self.memory_size
    }

    pub fn contains_file_address(&self, address: u64) -> bool {
        address >= self.virtual_address && address - self.virtual_address < self.file_size
    }

    pub fn contains_file_offset(&self, offset: u64) -> bool {
        offset >= self.file_offset && offset - self.file_offset < self.file_size
    }
}

/// `ElfSection`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfSection {
    pub index: i32,
    pub name: String,
    pub section_type: ElfSectionType,
    pub flags: u64,
    pub address: u64,
    pub file_offset: u64,
    pub size: u64,
    pub link: u32,
    pub info: u32,
    pub alignment: u64,
    pub entry_size: u64,
}

impl ElfSection {
    pub fn address_range(&self) -> ElfAddressRange {
        ElfAddressRange::new(self.address, self.size)
    }
}

/// `ElfSymbol`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfSymbol {
    pub index: i32,
    pub name: String,
    pub value: u64,
    pub size: u64,
    pub info: u8,
    pub other: u8,
    pub section_index: u16,
}

/// `ElfRelocation`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfRelocation {
    pub section_name: String,
    pub offset: u64,
    pub info: u64,
    /// C# `Type`; renamed because `type` is a Rust keyword.
    pub relocation_type: u32,
    pub symbol_index: u32,
    pub symbol_name: Option<String>,
    pub addend: Option<i64>,
    pub symbol_value: u64,
}

impl ElfRelocation {
    pub fn has_explicit_addend(&self) -> bool {
        self.addend.is_some()
    }
}
