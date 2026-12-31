//! Binary image loading, ARM64 disassembly, `global-metadata.dat` binding, and Unity
//! source profiles.
//!
//! Mirrors `Khymics.Decompiler/Binary`, `Disassembly`, `Metadata`, and `Profiles` as one
//! crate. Those four folders are mutually recursive in C#:
//! `Binary` -> `Disassembly` (`Il2CppDefaultsLocator`, `FirstArgumentReturn`) while
//! `Disassembly` -> `Binary` in 8 files; `Metadata` -> `Profiles` while `Profiles` ->
//! `Metadata`; and `Profiles` -> `Semantics` only through `HelperSymbolBinder`, which is
//! placed here so the passes crate can depend on it instead.

pub mod binary;
pub mod disasm;
pub mod metadata;
pub mod profiles;
