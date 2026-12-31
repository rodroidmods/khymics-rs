//! Port of `Khymics.Decompiler/Disassembly/Arm64ControlFlowGraph.cs`.
//!
//! `Arm64ControlFlowEdge` / `Arm64ControlFlowEdgeKind` live in
//! [`super::arm64_lift_semantics`] (they were declared there before this module
//! existed); they are re-exported here so callers can keep using the C# names
//! from the graph module.

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::BlockId;
use khymics_core::model::DecompilerDiagnostic;

use super::arm64_jump_table_resolver::{IJumpTableResolver, JumpTableRegistry};
pub use super::arm64_lift_semantics::{Arm64ControlFlowEdge, Arm64ControlFlowEdgeKind};
use super::exception_region_provider::IExceptionRegionProvider;
use super::instruction_model::DecodedInstruction;

/// `sealed record Arm64BasicBlock`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arm64BasicBlock {
    pub id: BlockId,
    pub start_address: u64,
    pub instructions: Vec<DecodedInstruction>,
    pub successors: Vec<Arm64ControlFlowEdge>,
}

impl Arm64BasicBlock {
    pub fn new(
        id: BlockId,
        start_address: u64,
        instructions: Vec<DecodedInstruction>,
        successors: Vec<Arm64ControlFlowEdge>,
    ) -> Self {
        Self {
            id,
            start_address,
            instructions,
            successors,
        }
    }
}

/// `sealed record Arm64ControlFlowGraph`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arm64ControlFlowGraph {
    pub entry_block: BlockId,
    pub blocks: Vec<Arm64BasicBlock>,
    pub diagnostics: Vec<DecompilerDiagnostic>,
}

impl Arm64ControlFlowGraph {
    pub fn new(
        entry_block: BlockId,
        blocks: Vec<Arm64BasicBlock>,
        diagnostics: Vec<DecompilerDiagnostic>,
    ) -> Self {
        Self {
            entry_block,
            blocks,
            diagnostics,
        }
    }

    /// C# `FindBlock(ulong address)`.
    pub fn find_block(&self, address: u64) -> Option<&Arm64BasicBlock> {
        self.blocks
            .iter()
            .find(|block| block.start_address == address)
    }

    /// `blocks[Id]` lookup used by later layers.
    pub fn block(&self, id: BlockId) -> Option<&Arm64BasicBlock> {
        self.blocks.iter().find(|block| block.id == id)
    }
}

/// `sealed record ControlFlowGraphOptions`.
pub struct ControlFlowGraphOptions {
    pub treat_targets_outside_method_as_tail_calls: bool,
    pub treat_register_branches_as_tail_calls: bool,
    pub no_return_targets: HashSet<u64>,
    /// LSDA 异常调用点来源；为 `None` 时不产生任何异常边。
    pub exception_regions: Option<Arc<dyn IExceptionRegionProvider>>,
    /// 外联指令岛解析器；为 `None` 时跳出方法的分支一律按尾调用处理。
    pub outlined_thunks: Option<Arc<dyn IOutlinedThunkResolver>>,
    /// 不在方法表里的直线副本：调用点按机器码并进来（`ICallCloneResolver`）。
    pub call_clones: Option<Arc<dyn ICallCloneResolver>>,
    /// 紧凑跳转表解析器；为 `None` 时 `br` 保持"目标未解析"。
    pub jump_tables: Option<Arc<dyn IJumpTableResolver>>,
    /// 解出的跳转表登记处，供结构化层还原成 switch。
    pub jump_table_registry: Option<JumpTableRegistry>,
}

impl Default for ControlFlowGraphOptions {
    fn default() -> Self {
        Self {
            treat_targets_outside_method_as_tail_calls: true,
            treat_register_branches_as_tail_calls: false,
            no_return_targets: HashSet::new(),
            exception_regions: None,
            outlined_thunks: None,
            call_clones: None,
            jump_tables: None,
            jump_table_registry: None,
        }
    }
}

impl ControlFlowGraphOptions {
    pub fn new() -> Self {
        Self::default()
    }
}

/// `interface IOutlinedThunkResolver` (declared in `OutlinedThunkResolver.cs`,
/// which has not been ported yet).
///
/// `bool TryResolve(ulong, ulong, ulong, out ImmutableArray<DecodedInstruction>)`
/// becomes `Option<Vec<DecodedInstruction>>`.
pub trait IOutlinedThunkResolver: Send + Sync {
    fn try_resolve(
        &self,
        branch_target: u64,
        method_start: u64,
        method_end: u64,
    ) -> Option<Vec<DecodedInstruction>>;
}

/// `interface ICallCloneResolver` (declared in `CallCloneResolver.cs`, which has
/// not been ported yet).
///
/// `bool TryResolve(DecodedInstruction, int, out DecodedInstruction, out
/// ImmutableArray<DecodedInstruction>)` becomes
/// `Option<(DecodedInstruction, Vec<DecodedInstruction>)>`.
pub trait ICallCloneResolver: Send + Sync {
    fn try_resolve(
        &self,
        call: &DecodedInstruction,
        copy: i32,
    ) -> Option<(DecodedInstruction, Vec<DecodedInstruction>)>;
}
