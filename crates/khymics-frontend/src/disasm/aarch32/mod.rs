//! AArch32 (A32 / T32) disassembly and lifting, built on the pure-Rust
//! `exarmo-aarch32` decoder.
//!
//! Mirrors the arm64 pipeline shape (`exarmo` decoder → `DecodedInstruction`
//! → control-flow graph → `MachineMethod`) so the SSA / semantic / structuring
//! stages can consume arm32 methods without a second IR.
//!
//! Register naming follows the arm64 vocabulary so the arm64-oriented semantic
//! passes keep working on arm32 code:
//! - `r0`–`r12` → `x0`–`x12` (`GeneralPurpose`, index = number, 32-bit);
//! - `sp` → `sp` (`StackPointer`);
//! - `lr` → `x30` (`GeneralPurpose`, index 30, 32-bit);
//! - `pc` → `pc`;
//! - VFP `sN` / `dN` / `qN` keep their arm64 spelling and share the `v` bank
//!   (`sN` is `v(N/2)`, `dN` is `vN`, `qN` is `vN`).

pub mod abi;
pub mod cfg;
pub mod classifier;
pub mod decoder;
pub mod eh_region_provider;
pub mod jump_table;
pub mod lift;
pub mod lifter;
pub mod operands;
