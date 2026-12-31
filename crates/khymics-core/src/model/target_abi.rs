//! Port of `Khymics.Decompiler/Model/TargetAbi.cs`.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetArchitecture {
    Arm64,
    Arm32,
    X64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetEndianness {
    Little,
    Big,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TargetAbi {
    pub architecture: TargetArchitecture,
    pub pointer_size: i32,
    pub endianness: TargetEndianness,
    pub calling_convention: String,
}

impl TargetAbi {
    pub fn new(
        architecture: TargetArchitecture,
        pointer_size: i32,
        endianness: TargetEndianness,
        calling_convention: impl Into<String>,
    ) -> Self {
        Self {
            architecture,
            pointer_size,
            endianness,
            calling_convention: calling_convention.into(),
        }
    }

    pub fn aapcs64() -> Self {
        Self::new(
            TargetArchitecture::Arm64,
            8,
            TargetEndianness::Little,
            "AAPCS64",
        )
    }

    pub fn aapcs32() -> Self {
        Self::new(
            TargetArchitecture::Arm32,
            4,
            TargetEndianness::Little,
            "AAPCS32",
        )
    }

    pub fn sysv_x64() -> Self {
        Self::new(
            TargetArchitecture::X64,
            8,
            TargetEndianness::Little,
            "SysV_x64",
        )
    }

    pub fn win64() -> Self {
        Self::new(
            TargetArchitecture::X64,
            8,
            TargetEndianness::Little,
            "Win64",
        )
    }
}
