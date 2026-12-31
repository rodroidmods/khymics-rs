//! x86-64 disassembly and lifting, built on the pure-Rust `iced-x86` decoder.
//!
//! Mirrors the arm64/arm32 pipeline shape (`DecodedInstruction` →
//! control-flow graph → `MachineMethod`) so the SSA / semantic / structuring
//! stages can consume x64 methods through the same IR.

pub mod abi;
pub mod cfg;
pub mod decoder;
pub mod flow;
pub mod jump_table;
pub mod lift;
pub mod lift_context;
pub mod lift_semantics;
pub mod register_model;
