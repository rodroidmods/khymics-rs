//! Port of `Khymics.Decompiler/Analysis/MemorySsaRenamer.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{BlockId, MachineMethod, MemoryId, MemoryRegion, OperationId};

use super::control_flow_graph::ControlFlowGraph;
use super::dominance_analysis::DominanceInfo;
use super::memory_ssa_models::{
    ClassifiedMemoryOperation, MemoryAccess, MemoryAccessKind, MemoryPhi, MemoryPhiInput,
    MemorySsaDefinitionKind, MemorySsaResult, MemorySsaValue, MutableMemoryPhi,
};

const ALL_REGIONS: [MemoryRegion; 5] = [
    MemoryRegion::Stack,
    MemoryRegion::ObjectField,
    MemoryRegion::StaticField,
    MemoryRegion::Global,
    MemoryRegion::UnknownHeap,
];

pub(crate) struct MemorySsaRenamer<'a> {
    method: &'a MachineMethod,
    graph: ControlFlowGraph,
    dominance: DominanceInfo,
    operations: &'a IndexMap<BlockId, Arc<[ClassifiedMemoryOperation]>>,
    phis: IndexMap<BlockId, IndexMap<MemoryRegion, MutableMemoryPhi>>,
    accesses: IndexMap<BlockId, Vec<MemoryAccess>>,
    stacks: IndexMap<MemoryRegion, Vec<MemoryId>>,
    versions: IndexMap<MemoryRegion, i32>,
    values: khymics_core::FxIndexMap<MemoryId, MemorySsaValue>,
    visited: IndexSet<BlockId>,
    next_id: i32,
}

impl<'a> MemorySsaRenamer<'a> {
    pub(crate) fn new(
        method: &'a MachineMethod,
        graph: ControlFlowGraph,
        dominance: DominanceInfo,
        operations: &'a IndexMap<BlockId, Arc<[ClassifiedMemoryOperation]>>,
        phi_placement: &IndexMap<MemoryRegion, IndexSet<BlockId>>,
    ) -> Self {
        let mut phis: IndexMap<BlockId, IndexMap<MemoryRegion, MutableMemoryPhi>> = graph
            .blocks()
            .iter()
            .map(|block| (*block, IndexMap::new()))
            .collect();
        for (region, blocks) in phi_placement {
            for block in blocks {
                phis.get_mut(block)
                    .unwrap()
                    .insert(*region, MutableMemoryPhi::new(*region));
            }
        }
        Self {
            method,
            graph,
            dominance,
            operations,
            phis,
            accesses: IndexMap::new(),
            stacks: IndexMap::new(),
            versions: IndexMap::new(),
            values: khymics_core::FxIndexMap::default(),
            visited: IndexSet::new(),
            next_id: 0,
        }
    }

    pub(crate) fn run(mut self) -> MemorySsaResult {
        self.initialize_regions();
        if self.graph.reachable().contains(&self.graph.entry()) {
            let entry = self.graph.entry();
            self.visit(entry, true);
        }

        let unvisited: Vec<BlockId> = self
            .graph
            .blocks()
            .iter()
            .copied()
            .filter(|block| !self.visited.contains(block))
            .collect();
        for block in unvisited {
            self.visit(block, false);
        }

        self.complete_phi_inputs();
        let phis: IndexMap<BlockId, Arc<[MemoryPhi]>> = self
            .graph
            .blocks()
            .iter()
            .map(|block| (*block, Arc::from(self.materialize_phis(*block))))
            .collect();
        let accesses: IndexMap<BlockId, Arc<[MemoryAccess]>> = self
            .graph
            .blocks()
            .iter()
            .map(|block| {
                (
                    *block,
                    Arc::from(self.accesses.get(block).cloned().unwrap_or_default()),
                )
            })
            .collect();
        MemorySsaResult::new(std::mem::take(&mut self.values), phis, accesses)
    }

    fn initialize_regions(&mut self) {
        for region in ALL_REGIONS {
            let id = self.new_id();
            self.versions.insert(region, 0);
            self.stacks.insert(region, vec![id]);
            self.values.insert(
                id,
                MemorySsaValue {
                    id,
                    region,
                    version: 0,
                    definition_kind: MemorySsaDefinitionKind::Initial,
                    definition_block: self.graph.entry(),
                    definition_operation: None,
                },
            );
        }
    }

    fn visit(&mut self, block: BlockId, recurse: bool) {
        // 同 SsaRenameTraversal：支配树在超大方法上会退化成数千层深的链，按键递归会栈溢出
        // （StackOverflow 不可捕获）。手写栈等价遍历，先序进入 / 后序弹出。
        let mut work: Vec<(BlockId, Option<Vec<MemoryRegion>>)> = Vec::new();
        work.push((block, None));
        while let Some((current, exiting)) = work.pop() {
            if let Some(exiting) = exiting {
                for region in exiting.iter().rev() {
                    self.stacks.get_mut(region).unwrap().pop();
                }

                continue;
            }

            if !self.visited.insert(current) {
                continue;
            }

            let pushed = self.process_block(current);
            if recurse && let Some(children) = self.dominance.dominator_tree().get(&current) {
                let children = children.clone();
                work.push((current, Some(pushed)));
                for child in children.iter().rev() {
                    work.push((*child, None));
                }

                continue;
            }

            for region in pushed.iter().rev() {
                self.stacks.get_mut(region).unwrap().pop();
            }
        }
    }

    /// 处理单个块的内存访问与 φ 回填，返回本块压栈的内存区域。
    fn process_block(&mut self, block: BlockId) -> Vec<MemoryRegion> {
        let mut pushed: Vec<MemoryRegion> = Vec::new();
        let mut phi_regions: Vec<MemoryRegion> = self.phis[&block].keys().copied().collect();
        phi_regions.sort();
        for region in phi_regions {
            let output = self.define(region, block, None, MemorySsaDefinitionKind::Phi);
            self.phis
                .get_mut(&block)
                .unwrap()
                .get_mut(&region)
                .unwrap()
                .output = output;
            self.push(region, output, &mut pushed);
        }

        let mut block_accesses: Vec<MemoryAccess> = Vec::new();
        for classified in self.operations[&block].iter() {
            let mut regions: Vec<MemoryRegion> = classified
                .effect
                .reads
                .iter()
                .copied()
                .chain(classified.effect.writes.iter().copied())
                .collect::<IndexSet<_>>()
                .into_iter()
                .collect();
            regions.sort();
            for region in regions {
                let input = *self.stacks[&region].last().unwrap();
                let mut output: Option<MemoryId> = None;
                if classified.effect.writes.contains(&region) {
                    let kind = if classified.effect.is_clobber {
                        MemorySsaDefinitionKind::Clobber
                    } else {
                        MemorySsaDefinitionKind::Write
                    };
                    let defined = self.define(region, block, Some(classified.operation.id), kind);
                    output = Some(defined);
                    self.push(region, defined, &mut pushed);
                }

                let access_kind = match output {
                    None => MemoryAccessKind::Read,
                    Some(_) if classified.effect.is_clobber => MemoryAccessKind::Clobber,
                    Some(_) if classified.effect.reads.contains(&region) => {
                        MemoryAccessKind::ReadWrite
                    }
                    Some(_) => MemoryAccessKind::Write,
                };
                block_accesses.push(MemoryAccess {
                    block,
                    operation: classified.operation.id,
                    region,
                    kind: access_kind,
                    input,
                    output,
                });
            }
        }

        self.accesses.insert(block, block_accesses);
        for successor in self.graph.successors_of(block).to_vec() {
            let regions: Vec<MemoryRegion> = self.phis[&successor].keys().copied().collect();
            for region in regions {
                let top = *self.stacks[&region].last().unwrap();
                self.phis
                    .get_mut(&successor)
                    .unwrap()
                    .get_mut(&region)
                    .unwrap()
                    .inputs
                    .insert(block, top);
            }
        }

        pushed
    }

    fn define(
        &mut self,
        region: MemoryRegion,
        block: BlockId,
        operation: Option<OperationId>,
        kind: MemorySsaDefinitionKind,
    ) -> MemoryId {
        let version = self.versions[&region] + 1;
        self.versions.insert(region, version);
        let id = self.new_id();
        self.values.insert(
            id,
            MemorySsaValue {
                id,
                region,
                version,
                definition_kind: kind,
                definition_block: block,
                definition_operation: operation,
            },
        );
        id
    }

    fn push(&mut self, region: MemoryRegion, value: MemoryId, pushed: &mut Vec<MemoryRegion>) {
        self.stacks.get_mut(&region).unwrap().push(value);
        pushed.push(region);
    }

    fn complete_phi_inputs(&mut self) {
        for block in self.graph.blocks().to_vec() {
            let regions: Vec<MemoryRegion> = self.phis[&block].keys().copied().collect();
            for region in regions {
                for predecessor in self.graph.predecessors_of(block).to_vec() {
                    let phi = self.phis.get_mut(&block).unwrap().get_mut(&region).unwrap();
                    if !phi.inputs.contains_key(&predecessor) {
                        let initial = *self.stacks[&region].last().unwrap();
                        phi.inputs.insert(predecessor, initial);
                        self.method.diagnostics.warn(
                            "MSSA001",
                            Arc::from(format!(
                                "{} 的 {} memory phi 缺少 {}，填入初始内存。",
                                block,
                                region.as_str(),
                                predecessor
                            )),
                            None,
                        );
                    }
                }
            }
        }
    }

    fn materialize_phis(&self, block: BlockId) -> Vec<MemoryPhi> {
        let mut regions: Vec<MemoryRegion> = self.phis[&block].keys().copied().collect();
        regions.sort();
        regions
            .into_iter()
            .map(|region| {
                let phi = &self.phis[&block][&region];
                MemoryPhi {
                    block,
                    // 与字典键恒等（构造时以同一 region 建键存入，见 new()）；
                    // 取存储字段使 MutableMemoryPhi.region 真正参与结果构造。
                    region: phi.region,
                    output: phi.output,
                    inputs: Arc::from(
                        self.graph
                            .predecessors_of(block)
                            .iter()
                            .map(|predecessor| MemoryPhiInput {
                                predecessor: *predecessor,
                                value: phi.inputs[predecessor],
                            })
                            .collect::<Vec<_>>(),
                    ),
                }
            })
            .collect()
    }

    fn new_id(&mut self) -> MemoryId {
        let id = MemoryId(self.next_id);
        self.next_id += 1;
        id
    }
}
