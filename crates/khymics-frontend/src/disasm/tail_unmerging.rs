//! Port of `Khymics.Decompiler/Disassembly/TailUnmerging.cs`.
//!
//! 把编译器合并掉的尾巴拆回各前驱（方案由 `Analysis.Origins.StaticJoinPlanner` 按机器事实给出）。
//!
//! clang 的尾合并（cross-jumping）把几条路径上逐条相同的后缀并成一份，各路不同的值变成汇合处的 φ。
//! 在指令级的控制流图上把那一段按前驱抄回去，是这个变换的逆：每份拷贝里的指令、先后、出口都和原来一样，只是各走各的，
//! 所以对任何输入都保持语义。拷贝里的指令占用新的地址（原地址 + 序号 × 2⁴⁸，和 `_inline` 副本并进调用方时的做法一样——
//! 那边用 2⁴⁴ 的步长），下游凡是按指令地址认身份的地方（证据、调用点、访存点）各份互不混淆；
//! 要对回镜像的地方（打印、查表）用 `OriginalAddress` 取原地址。
//! 只动图：块、边、跳转表登记。指令的操作数原样不动（控制流以边为准）。

use std::collections::{HashMap, HashSet};

use khymics_core::ir::BlockId;

use super::arm64_control_flow_graph::{Arm64BasicBlock, Arm64ControlFlowGraph};
use super::arm64_jump_table_resolver::{JumpTableRegistry, ResolvedJumpTable};
use super::arm64_lift_semantics::Arm64ControlFlowEdge;
use super::instruction_model::DecodedInstruction;

/// 一处拆分：汇合块 `join` 的前驱按 `groups` 分开，第 0 组留用原来的块，其余每组各得
/// `region`（`join` 和只经它才到得了的块）的一份拷贝。
#[derive(Clone, Debug)]
pub struct TailSplit {
    pub join: BlockId,
    pub region: Vec<BlockId>,
    pub groups: Vec<Vec<BlockId>>,
}

/// 一轮拆分方案：互不相干的几处拆分（区域两两不相交，谁的前驱也不在别人的区域里）。
#[derive(Clone, Debug)]
pub struct TailUnmergePlan {
    pub splits: Vec<TailSplit>,
}

/// `public static class TailUnmerging`.
pub struct TailUnmerging;

impl TailUnmerging {
    /// 拷贝的地址步长：原地址（含 `_inline` 副本的 2⁴⁴ 步长位）之上的第 48–62 位放拷贝序号。
    pub const ORDINAL_SHIFT: i32 = 48;

    /// 序号上限（不碰最高位：跳转表登记的合成键在 `0xFFFF…` 一段）。
    pub const MAXIMUM_ORDINAL: i32 = 0x7FFE;

    /// 拷贝出来的指令 / 块地址对回镜像里的原地址。不是拷贝的地址原样返回。
    pub fn original_address(address: u64) -> u64 {
        if address >> 63 == 0 {
            address & ((1u64 << Self::ORDINAL_SHIFT) - 1)
        } else {
            address
        }
    }

    /// 这个地址是不是拆尾拷贝出来的。
    pub fn is_copy(address: u64) -> bool {
        address >> 63 == 0 && address >> Self::ORDINAL_SHIFT != 0
    }

    pub fn apply(
        graph: Arm64ControlFlowGraph,
        plans: &[TailUnmergePlan],
        tables: Option<&JumpTableRegistry>,
    ) -> Arm64ControlFlowGraph {
        let mut graph = graph;
        for plan in plans {
            graph = Self::apply_plan(graph, plan, tables);
        }

        graph
    }

    pub fn apply_plan(
        graph: Arm64ControlFlowGraph,
        plan: &TailUnmergePlan,
        tables: Option<&JumpTableRegistry>,
    ) -> Arm64ControlFlowGraph {
        if plan.splits.is_empty() || graph.blocks.is_empty() {
            return graph;
        }

        let Arm64ControlFlowGraph {
            entry_block,
            blocks: graph_blocks,
            diagnostics,
        } = graph;

        let mut order: Vec<BlockId> = graph_blocks.iter().map(|block| block.id).collect();
        let next_block = graph_blocks
            .iter()
            .map(|block| block.id.0)
            .max()
            .unwrap_or(0)
            + 1;
        let mut next_ordinal = {
            let mut max_ordinal = 0i32;
            let mut found = false;
            for block in &graph_blocks {
                for address in block
                    .instructions
                    .iter()
                    .map(|instruction| instruction.address)
                    .chain(std::iter::once(block.start_address))
                {
                    if Self::is_copy(address) {
                        let ordinal = (address >> Self::ORDINAL_SHIFT) as i32;
                        if !found || ordinal > max_ordinal {
                            max_ordinal = ordinal;
                            found = true;
                        }
                    }
                }
            }

            max_ordinal + 1
        };

        let mut blocks: HashMap<BlockId, Arm64BasicBlock> = graph_blocks
            .into_iter()
            .map(|block| (block.id, block))
            .collect();
        let mut next_block = next_block;
        let mut touched: HashSet<BlockId> = HashSet::new();

        for split in &plan.splits {
            if !is_applicable(split, &blocks, &touched)
                || next_ordinal as i64 + (split.groups.len() as i64 - 1) * split.region.len() as i64
                    > Self::MAXIMUM_ORDINAL as i64
            {
                continue;
            }

            let region: HashSet<BlockId> = split.region.iter().copied().collect();
            touched.extend(region.iter().copied());
            for group in 1..split.groups.len() {
                // 这一组的拷贝：区域里每个块一个新块号、一个新地址序号。
                let mut copies: HashMap<BlockId, (BlockId, u64)> = HashMap::new();
                for original in &split.region {
                    let id = BlockId(next_block);
                    next_block += 1;
                    let shift = (next_ordinal as u64) << Self::ORDINAL_SHIFT;
                    next_ordinal += 1;
                    copies.insert(*original, (id, shift));
                }

                for original in &split.region {
                    let source = match blocks.get(original) {
                        Some(source) => source.clone(),
                        None => continue,
                    };
                    let (id, shift) = copies[original];
                    let instructions: Vec<DecodedInstruction> = source
                        .instructions
                        .iter()
                        .map(|instruction| DecodedInstruction {
                            address: shift_address(instruction.address, shift),
                            ..instruction.clone()
                        })
                        .collect();
                    let successors: Vec<Arm64ControlFlowEdge> = source
                        .successors
                        .iter()
                        .map(|edge| {
                            retarget(
                                &Arm64ControlFlowEdge {
                                    source: id,
                                    ..edge.clone()
                                },
                                &copies,
                                &blocks,
                            )
                        })
                        .collect();
                    let copy = Arm64BasicBlock {
                        id,
                        start_address: shift_address(source.start_address, shift),
                        instructions,
                        successors,
                    };
                    blocks.insert(id, copy.clone());
                    order.push(id);
                    copy_table(tables, &source, &copy, &copies);
                }

                // 这一组的前驱改指这一组的汇合块。
                let join = copies[&split.join];
                let mut join_only: HashMap<BlockId, (BlockId, u64)> = HashMap::new();
                join_only.insert(split.join, join);
                for predecessor in &split.groups[group] {
                    let source = match blocks.get(predecessor) {
                        Some(source) => source.clone(),
                        None => continue,
                    };
                    let successors: Vec<Arm64ControlFlowEdge> = source
                        .successors
                        .iter()
                        .map(|edge| retarget(edge, &join_only, &blocks))
                        .collect();
                    blocks.insert(
                        *predecessor,
                        Arm64BasicBlock {
                            successors,
                            ..source.clone()
                        },
                    );
                    if let Some(tables) = tables {
                        if let Some(last) = source.instructions.last() {
                            let mut remap: HashMap<i32, i32> = HashMap::new();
                            remap.insert(split.join.0, join.0.0);
                            tables.remap_cases(last.address, &remap);
                        }
                    }
                }
            }
        }

        let mut result: Vec<Arm64BasicBlock> = Vec::with_capacity(order.len());
        for id in &order {
            if let Some(block) = blocks.remove(id) {
                result.push(block);
            }
        }

        Arm64ControlFlowGraph {
            entry_block,
            blocks: result,
            diagnostics,
        }
    }
}

fn shift_address(address: u64, shift: u64) -> u64 {
    if address >> 63 == 0 {
        TailUnmerging::original_address(address) | shift
    } else {
        address
    }
}

fn retarget(
    edge: &Arm64ControlFlowEdge,
    copies: &HashMap<BlockId, (BlockId, u64)>,
    blocks: &HashMap<BlockId, Arm64BasicBlock>,
) -> Arm64ControlFlowEdge {
    match edge.target {
        Some(target) => match copies.get(&target) {
            Some(&(id, shift)) => {
                let native_target = match edge.native_target {
                    Some(_) => blocks
                        .get(&target)
                        .map(|block| shift_address(block.start_address, shift)),
                    None => None,
                };
                Arm64ControlFlowEdge {
                    target: Some(id),
                    native_target,
                    ..edge.clone()
                }
            }
            None => edge.clone(),
        },
        None => edge.clone(),
    }
}

/// 拷贝的块末尾是一条登记过跳转表的 `br`：给拷贝登记一张自己的表（键是拷贝的指令地址，目标里落在区域内的换成拷贝）。
fn copy_table(
    tables: Option<&JumpTableRegistry>,
    source: &Arm64BasicBlock,
    copy: &Arm64BasicBlock,
    copies: &HashMap<BlockId, (BlockId, u64)>,
) {
    let tables = match tables {
        Some(tables) => tables,
        None => return,
    };
    let source_last = match source.instructions.last() {
        Some(last) => last,
        None => return,
    };
    let table = match tables.try_get(source_last.address) {
        Some(table) => table,
        None => return,
    };
    let copy_last = match copy.instructions.last() {
        Some(last) => last,
        None => return,
    };

    let moved =
        |target: BlockId| -> BlockId { copies.get(&target).map(|&(id, _)| id).unwrap_or(target) };
    let cases: Vec<(i64, BlockId)> = table
        .cases
        .iter()
        .map(|&(case, target)| (case, moved(target)))
        .collect();
    tables.add(ResolvedJumpTable {
        branch_address: copy_last.address,
        table_address: table.table_address,
        cases,
        default: moved(table.default),
        sparse_label: table.sparse_label.clone(),
    });
}

/// 方案对得上这张图才用：块都在；每组的前驱都在区域之外、确实有边进汇合块；区域里除汇合块之外没有从外面进来的边
/// （方案是在同一张图建出的 SSA 上算的，这里再核一遍，对不上的那一处不拆）；和这一轮已经拆过的不相干。
fn is_applicable(
    split: &TailSplit,
    blocks: &HashMap<BlockId, Arm64BasicBlock>,
    touched: &HashSet<BlockId>,
) -> bool {
    if split.groups.len() < 2 || split.region.is_empty() || !split.region.contains(&split.join) {
        return false;
    }

    let distinct: HashSet<BlockId> = split.region.iter().copied().collect();
    if distinct.len() != split.region.len() {
        return false;
    }

    if split
        .region
        .iter()
        .any(|block| !blocks.contains_key(block) || touched.contains(block))
    {
        return false;
    }

    let region: HashSet<BlockId> = split.region.iter().copied().collect();
    let mut grouped: HashSet<BlockId> = HashSet::new();
    for predecessor in split.groups.iter().flatten().copied() {
        if region.contains(&predecessor)
            || touched.contains(&predecessor)
            || !grouped.insert(predecessor)
        {
            return false;
        }

        let source = match blocks.get(&predecessor) {
            Some(source) => source,
            None => return false,
        };
        if !source
            .successors
            .iter()
            .any(|edge| edge.target == Some(split.join))
        {
            return false;
        }
    }

    for block in blocks.values() {
        if region.contains(&block.id) {
            continue;
        }

        for edge in &block.successors {
            let target = match edge.target {
                Some(target) => target,
                None => continue,
            };
            if !region.contains(&target) {
                continue;
            }

            // 从外面进区域只能进汇合块，而且进来的前驱都得分了组。
            if target != split.join || !grouped.contains(&block.id) {
                return false;
            }
        }
    }

    true
}
