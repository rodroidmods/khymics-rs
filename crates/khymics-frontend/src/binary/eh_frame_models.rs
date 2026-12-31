//! Port of `Khymics.Decompiler/Binary/EhFrameModels.cs`.

use khymics_core::model::diagnostics::DecompilerDiagnostic;

use super::error::BinaryImageError;

/// `EhFrameCie`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EhFrameCie {
    pub entry_offset: u64,
    pub version: u8,
    pub augmentation: String,
    pub fde_pointer_encoding: Option<u8>,
    pub lsda_encoding: Option<u8>,
}

impl EhFrameCie {
    pub fn new(
        entry_offset: u64,
        version: u8,
        augmentation: String,
        fde_pointer_encoding: Option<u8>,
        lsda_encoding: Option<u8>,
    ) -> Self {
        Self {
            entry_offset,
            version,
            augmentation,
            fde_pointer_encoding,
            lsda_encoding,
        }
    }
}

/// `EhFrameFde`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EhFrameFde {
    pub entry_offset: u64,
    pub cie_offset: u64,
    pub start_address: u64,
    pub address_range: u64,
    pub lsda_address: Option<u64>,
}

impl EhFrameFde {
    pub fn new(
        entry_offset: u64,
        cie_offset: u64,
        start_address: u64,
        address_range: u64,
        lsda_address: Option<u64>,
    ) -> Self {
        Self {
            entry_offset,
            cie_offset,
            start_address,
            address_range,
            lsda_address,
        }
    }

    /// C# `checked(StartAddress + AddressRange)`.
    pub fn end_address(&self) -> Result<u64, BinaryImageError> {
        self.start_address
            .checked_add(self.address_range)
            .ok_or(BinaryImageError::Overflow)
    }

    pub fn contains(&self, address: u64) -> bool {
        address >= self.start_address && address - self.start_address < self.address_range
    }
}

/// `EhFrameParseResult`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EhFrameParseResult {
    pub cies: Vec<EhFrameCie>,
    pub fdes: Vec<EhFrameFde>,
    pub diagnostics: Vec<DecompilerDiagnostic>,
}

impl EhFrameParseResult {
    pub fn new(
        cies: Vec<EhFrameCie>,
        fdes: Vec<EhFrameFde>,
        diagnostics: Vec<DecompilerDiagnostic>,
    ) -> Self {
        Self {
            cies,
            fdes,
            diagnostics,
        }
    }

    /// C# `Empty`.
    pub fn empty() -> Self {
        Self::new(Vec::new(), Vec::new(), Vec::new())
    }
}

impl Default for EhFrameParseResult {
    fn default() -> Self {
        Self::empty()
    }
}
