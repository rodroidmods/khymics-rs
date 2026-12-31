//! Port of `Khymics.Decompiler/Disassembly/DecidedBranches.cs`.
//!
//! 特化把条件分支判定了之后（`InstructionSubstitution.KnownCondition`），另一条出路这一版里不走，只经它才到得了的块不执行。
//! 那些块留在图里是假的：块里的调用、访存照样被帧分析和类型推导算进去（一次不会发生的调用就能让一格帧「可能被读」），
//! 它们连回活块的边还给汇合点多造一路 φ。这里算出这些块，提升前连指令一起拿掉。
//!
//! 只拿「因为判定才到不了」的：把断掉的出路接回去从入口到得了、现在到不了。本来就到不了的块（没解出目标的间接跳转之后的代码）
//! 不是判定造成的，照旧留着；它们走得到的块也留着。

use std::collections::{HashMap, HashSet};

use khymics_core::ir::BlockId;

use super::arm64_control_flow_graph::{Arm64BasicBlock, Arm64ControlFlowGraph};
use super::arm64_lift_semantics::Arm64ControlFlowEdgeKind;

/// `DecidedBranches`.
pub struct DecidedBranches;

impl DecidedBranches {
    /// 判定了的分支带的事实：被断掉的那条出路去的地址（十进制）。
    pub const ATTRIBUTE: &'static str = "decided-away";

    /// 不再执行的块里全部指令的地址；没有判定过的分支、或没有块因此到不了时为空。
    pub fn dead(graph: &Arm64ControlFlowGraph) -> Option<HashSet<u64>> {
        let mut severed: HashMap<BlockId, Vec<u64>> = HashMap::new();
        let mut any_severed = false;
        for block in &graph.blocks {
            for instruction in &block.instructions {
                if let Some(facts) = instruction.facts.as_ref() {
                    if let Some(text) = facts.get(Self::ATTRIBUTE) {
                        if let Some(address) = parse_address(text) {
                            any_severed = true;
                            severed.entry(block.id).or_default().push(address);
                        }
                    }
                }
            }
        }

        if !any_severed {
            return None;
        }

        let mut blocks: HashMap<BlockId, &Arm64BasicBlock> = HashMap::new();
        for block in &graph.blocks {
            blocks.insert(block.id, block);
        }

        let mut containing: HashMap<u64, BlockId> = HashMap::new();
        for block in &graph.blocks {
            for instruction in &block.instructions {
                containing.entry(instruction.address).or_insert(block.id);
            }
        }

        let live = reach(&[graph.entry_block], false, &blocks, &severed, &containing);
        let before = reach(&[graph.entry_block], true, &blocks, &severed, &containing);
        if before.len() == live.len() {
            return None;
        }

        let kept_roots: Vec<BlockId> = graph
            .blocks
            .iter()
            .map(|block| block.id)
            .filter(|id| !before.contains(id))
            .collect();
        let kept = reach(&kept_roots, false, &blocks, &severed, &containing);

        let mut dead: Option<HashSet<u64>> = None;
        for block in &graph.blocks {
            if !before.contains(&block.id) || live.contains(&block.id) || kept.contains(&block.id) {
                continue;
            }

            let dead = dead.get_or_insert_with(HashSet::new);
            for instruction in &block.instructions {
                dead.insert(instruction.address);
            }
        }

        dead
    }
}

fn reach(
    roots: &[BlockId],
    restored: bool,
    blocks: &HashMap<BlockId, &Arm64BasicBlock>,
    severed: &HashMap<BlockId, Vec<u64>>,
    containing: &HashMap<u64, BlockId>,
) -> HashSet<BlockId> {
    let mut seen: HashSet<BlockId> = HashSet::new();
    let mut pending: Vec<BlockId> = Vec::new();
    for root in roots {
        if blocks.contains_key(root) && seen.insert(*root) {
            pending.push(*root);
        }
    }

    while let Some(id) = pending.pop() {
        let Some(block) = blocks.get(&id) else {
            continue;
        };

        for edge in &block.successors {
            if matches!(
                edge.kind,
                Arm64ControlFlowEdgeKind::Return
                    | Arm64ControlFlowEdgeKind::DirectCall
                    | Arm64ControlFlowEdgeKind::IndirectCall
                    | Arm64ControlFlowEdgeKind::TailCall
            ) {
                continue;
            }

            if let Some(target) = edge.target {
                if blocks.contains_key(&target) && seen.insert(target) {
                    pending.push(target);
                }
            }
        }

        if restored {
            if let Some(cut) = severed.get(&id) {
                for address in cut {
                    if let Some(target) = containing.get(address) {
                        if seen.insert(*target) {
                            pending.push(*target);
                        }
                    }
                }
            }
        }
    }

    seen
}

/// `ulong.TryParse(text, NumberStyles.None, InvariantCulture, out address)`:
/// only ASCII decimal digits, no sign, no whitespace, no overflow.
fn parse_address(text: &str) -> Option<u64> {
    if text.is_empty() {
        return None;
    }

    let mut value: u64 = 0;
    for byte in text.bytes() {
        if !byte.is_ascii_digit() {
            return None;
        }

        value = value.checked_mul(10)?;
        value = value.checked_add(u64::from(byte - b'0'))?;
    }

    Some(value)
}
