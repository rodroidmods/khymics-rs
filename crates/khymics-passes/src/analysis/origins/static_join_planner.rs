//! Port of `Khymics.Decompiler/Analysis/Origins/StaticJoinPlanner.cs`.
//!
//! 找被编译器合并掉的尾巴：汇合块上有一颗 φ，各前驱交来的是 C# 里没有值形态的东西
//! （不同的静态常量，或来历不同的运行时结构指针）。这样的 φ 证明汇合块往下的代码
//! 在源码里是几份，是 clang 的尾合并把逐条相同的后缀并成了一份。

use std::collections::VecDeque;
use std::hash::Hash;
use std::sync::Arc;
use std::sync::OnceLock;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{BlockId, MachineOpcode, SsaOperation, SsaValueId};
use khymics_frontend::disasm::tail_unmerging::{TailSplit, TailUnmergePlan};

use super::super::control_flow_graph::ControlFlowGraph;
use super::super::dominance_analysis::DominanceInfo;
use super::call_slots::CallSlots;
use super::linear_form::{OriginRoot, OriginRootKind};
use super::origin_analysis::{AddressKind, OriginFacts};
use super::origin_types::{OriginTypes, RootType, RuntimeKind};

fn trace_enabled() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| {
        matches!(
            crate::cached_env!("IL2CPP_TRACE_UNMERGE"),
            Some("1" | "2")
        )
    })
}

fn trace_inputs_enabled() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("IL2CPP_TRACE_UNMERGE").ok().as_deref() == Some("2"))
}

fn whole_subtree() -> bool {
    static WHOLE: OnceLock<bool> = OnceLock::new();
    *WHOLE.get_or_init(|| crate::cached_env!("IL2CPP_UNMERGE_WHOLE") == Some("1"))
}

/// 一颗静态常量的身份。槽的地址按那一格认；常量本身认得出所指的按所指认。
#[derive(Clone, Debug)]
struct StaticIdentity {
    ty: RootType,
    cell: u64,
    is_slot_address: bool,
}

impl StaticIdentity {
    fn has_subject(ty: &RootType) -> bool {
        (ty.runtime == Some(RuntimeKind::Klass) && ty.subject.is_some())
            || (ty.runtime == Some(RuntimeKind::Method) && ty.method.is_some())
    }
}

impl PartialEq for StaticIdentity {
    fn eq(&self, other: &Self) -> bool {
        if self.is_slot_address || other.is_slot_address {
            self.is_slot_address == other.is_slot_address && self.cell == other.cell
        } else if Self::has_subject(&self.ty) && Self::has_subject(&other.ty) {
            self.ty.same_as(&other.ty)
        } else {
            self.cell != 0 && self.cell == other.cell
        }
    }
}

impl Eq for StaticIdentity {}

impl Hash for StaticIdentity {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        if self.is_slot_address {
            true.hash(state);
            self.cell.hash(state);
            return;
        }
        if Self::has_subject(&self.ty) {
            false.hash(state);
            (self.ty.runtime.map(|kind| kind as i32)).hash(state);
            self.ty
                .subject
                .as_ref()
                .map(|subject| format!("{}.{}", subject.namespace, subject.name))
                .hash(state);
            self.ty
                .method
                .as_ref()
                .map(|method| method.name.to_string())
                .hash(state);
            return;
        }
        false.hash(state);
        self.cell.hash(state);
    }
}

/// 一路交来的东西：一颗静态常量，或一条说得出来历的运行时结构指针。
#[derive(Clone, Debug)]
struct Origin {
    constant: Option<StaticIdentity>,
    pointer: Option<Arc<str>>,
}

impl PartialEq for Origin {
    fn eq(&self, other: &Self) -> bool {
        self.constant == other.constant && self.pointer == other.pointer
    }
}

impl Eq for Origin {}

pub struct StaticJoinPlanner;

impl StaticJoinPlanner {
    /// `instructionBudget` 这一轮最多新增多少条指令；`blockBudget` 最多新增多少个块。
    pub fn plan(
        facts: &OriginFacts,
        types: &OriginTypes,
        instruction_budget: i32,
        block_budget: i32,
    ) -> Option<TailUnmergePlan> {
        let method = facts.method();
        if !method.blocks.values().any(|block| {
            block.predecessors.len() > 1
                && block
                    .operations
                    .iter()
                    .any(|operation| operation.opcode == MachineOpcode::Phi)
        }) {
            return None;
        }

        let used = Self::real_uses(facts, types);

        let graph = ControlFlowGraph::from_ssa(method);
        let mut dominance: Option<DominanceInfo> = None;
        let mut liveness: Option<Liveness> = None;
        let mut origins: IndexMap<SsaValueId, Option<Origin>> = IndexMap::new();
        let mut busy: IndexSet<BlockId> = IndexSet::new();
        let mut splits: Vec<TailSplit> = Vec::new();
        let mut instruction_budget = instruction_budget;
        let mut block_budget = block_budget;
        for join in graph.reverse_post_order().to_vec() {
            let block = &method.blocks[&join];
            let predecessors: IndexSet<BlockId> =
                graph.predecessors_of(join).iter().copied().collect();
            if predecessors.len() < 2 {
                continue;
            }

            // 每颗「各路是不同的、没有值形态的东西」的 φ。
            let mut constants: Vec<IndexMap<BlockId, StaticIdentity>> = Vec::new();
            let mut triggers: Vec<SsaOperation> = Vec::new();
            let mut by_arm = false;
            for phi in block.operations.iter() {
                if phi.opcode != MachineOpcode::Phi || phi.outputs.len() != 1 {
                    continue;
                }

                if !used.contains(&phi.outputs[0]) {
                    if trace_inputs_enabled() {
                        let distinct_origins: IndexSet<String> = phi
                            .phi_inputs
                            .iter()
                            .filter_map(|input| {
                                origins
                                    .entry(input.value)
                                    .or_insert_with(|| Self::describe(facts, types, input.value))
                                    .as_ref()
                                    .map(|origin| origin_debug(origin))
                            })
                            .collect();
                        if distinct_origins.len() >= 2 {
                            eprintln!(
                                "[unmerge?] {} 汇合 {} φ {}：各路不同，但没有真用到它的地方（只在调用 / ret 的寄存器格里）",
                                method.method.name, join, phi.outputs[0]
                            );
                        }
                    }
                    continue;
                }

                let mut arms: IndexMap<BlockId, StaticIdentity> = IndexMap::new();
                let mut seen: Vec<Origin> = Vec::new();
                let mut all_constant = true;
                for input in phi.phi_inputs.iter() {
                    if input.value == phi.outputs[0] {
                        continue;
                    }

                    let origin = origins
                        .entry(input.value)
                        .or_insert_with(|| Self::describe(facts, types, input.value))
                        .clone();
                    let Some(known) = origin else {
                        all_constant = false;
                        continue;
                    };

                    if let Some(identity) = &known.constant {
                        arms.insert(input.predecessor, identity.clone());
                    } else {
                        all_constant = false;
                    }

                    if !seen.contains(&known) {
                        seen.push(known);
                    }
                }

                if trace_inputs_enabled()
                    && (!seen.is_empty()
                        || phi.phi_inputs.iter().any(|input| {
                            types
                                .type_of(super::linear_form::OriginRoot {
                                    kind: OriginRootKind::Phi,
                                    value: phi.outputs[0],
                                })
                                .reason
                                .is_some()
                                && facts.form_of(input.value).terms().len() > 1
                        }))
                {
                    let arms_text: Vec<String> = phi
                        .phi_inputs
                        .iter()
                        .map(|input| {
                            if input.value == phi.outputs[0] {
                                "自己".to_string()
                            } else {
                                match origins.get(&input.value).cloned().flatten() {
                                    Some(origin) => match &origin.constant {
                                        Some(constant) => format!(
                                            "{}:常量 {}{}",
                                            input.predecessor,
                                            constant.ty,
                                            if constant.cell != 0 {
                                                format!("@0x{:X}", constant.cell)
                                            } else {
                                                String::new()
                                            }
                                        ),
                                        None => format!(
                                            "{}:指针 {}",
                                            input.predecessor,
                                            origin.pointer.as_deref().unwrap_or("")
                                        ),
                                    },
                                    None => {
                                        let form = types.through(&facts.form_of(input.value));
                                        format!(
                                            "{}：？ {}〔{}〕",
                                            input.predecessor,
                                            facts.describe(&form, 4),
                                            form.terms()
                                                .keys()
                                                .map(|root| types.type_of(*root).to_string())
                                                .collect::<Vec<_>>()
                                                .join("，")
                                        )
                                    }
                                }
                            }
                        })
                        .collect();
                    eprintln!(
                        "[unmerge?] {} 汇合 {} φ {}：{}",
                        method.method.name,
                        join,
                        phi.outputs[0],
                        arms_text.join(" | ")
                    );
                }

                if seen.len() < 2 {
                    continue;
                }

                triggers.push(phi.clone());
                if all_constant {
                    constants.push(arms);
                } else {
                    by_arm = true;
                }
            }

            if triggers.is_empty() {
                continue;
            }

            let dominance = match &dominance {
                Some(dominance) => dominance,
                None => {
                    dominance = Some(
                        super::super::dominance_analysis::DominanceAnalysis::compute(graph.clone()),
                    );
                    dominance.as_ref().unwrap()
                }
            };
            let subtree = Self::subtree(join, dominance);
            let subtree_set: IndexSet<BlockId> = subtree.iter().copied().collect();
            // 汇合块支配的前驱（回边）每颗 φ 都得是它自己绕回来。
            let mut groups: Vec<(Vec<StaticIdentity>, BlockId, Vec<BlockId>)> = Vec::new();
            let mut valid = true;
            for predecessor in &predecessors {
                if subtree_set.contains(predecessor) {
                    valid &= triggers.iter().all(|phi| {
                        phi.phi_inputs
                            .iter()
                            .filter(|input| input.predecessor == *predecessor)
                            .all(|input| input.value == phi.outputs[0])
                    });
                    continue;
                }

                if constants.iter().any(|arms| !arms.contains_key(predecessor)) {
                    valid = false;
                    break;
                }

                let key: Vec<StaticIdentity> = constants
                    .iter()
                    .map(|arms| arms[predecessor].clone())
                    .collect();
                let arm = if by_arm {
                    Self::arm_of(*predecessor, join, dominance)
                } else {
                    BlockId(0)
                };
                let group_index = groups.iter().position(|(existing_key, existing_arm, _)| {
                    *existing_arm == arm && *existing_key == key
                });
                match group_index {
                    Some(index) => groups[index].2.push(*predecessor),
                    None => groups.push((key, arm, vec![*predecessor])),
                }
            }

            if !valid || groups.len() < 2 {
                continue;
            }

            let narrowed = if whole_subtree() {
                None
            } else {
                let liveness = liveness.get_or_insert_with(|| Liveness::new(facts, types, &graph));
                let seeds: Vec<SsaValueId> = triggers.iter().map(|phi| phi.outputs[0]).collect();
                liveness.region(join, &subtree_set, &seeds, dominance)
            };
            let mut region: Vec<BlockId> = match &narrowed {
                None => subtree.clone(),
                Some(region) => {
                    let mut sorted: Vec<BlockId> = region.iter().copied().collect();
                    sorted.sort_by_key(|id| id.0);
                    sorted
                }
            };
            region.sort_by_key(|id| id.0);
            let region_set: IndexSet<BlockId> = region.iter().copied().collect();
            let size: i64 = region
                .iter()
                .map(|id| {
                    method.blocks[id]
                        .operations
                        .iter()
                        .filter(|operation| operation.opcode != MachineOpcode::Phi)
                        .count() as i64
                })
                .sum();
            let instructions = (groups.len() as i64 - 1) * size;
            let blocks = (groups.len() as i64 - 1) * region.len() as i64;
            let deferred = region_set.iter().any(|block| busy.contains(block))
                || groups
                    .iter()
                    .any(|group| group.2.iter().any(|member| busy.contains(member)));
            if trace_enabled() {
                eprintln!(
                    "[unmerge] {} 汇合 {} φ={}{}{} 组={} 区域={} 块 / {} 条{}",
                    method.method.name,
                    join,
                    triggers.len(),
                    if by_arm { "（按臂）" } else { "" },
                    "",
                    groups.len(),
                    region.len(),
                    size,
                    if deferred {
                        " → 下一轮（与本轮别的拆分相干）".to_string()
                    } else if instructions > instruction_budget as i64
                        || blocks > block_budget as i64
                    {
                        " → 超预算，不拆".to_string()
                    } else {
                        " → 拆".to_string()
                    }
                );
            }

            if deferred || instructions > instruction_budget as i64 || blocks > block_budget as i64
            {
                continue;
            }

            instruction_budget -= instructions as i32;
            block_budget -= blocks as i32;
            busy.extend(region_set.iter().copied());
            // 前驱最多的那一组留用原来的块。
            groups.sort_by(|left, right| right.2.len().cmp(&left.2.len()));
            splits.push(TailSplit {
                join,
                region: region.clone(),
                groups: groups
                    .iter()
                    .map(|group| {
                        let mut members = group.2.clone();
                        members.sort_by_key(|id| id.0);
                        members
                    })
                    .collect(),
            });
        }

        if splits.is_empty() {
            None
        } else {
            Some(TailUnmergePlan { splits })
        }
    }

    /// 真被用到的值（不是只出现在调用 / ret 的寄存器格里的残值）。
    fn real_uses(facts: &OriginFacts, types: &OriginTypes) -> IndexSet<SsaValueId> {
        let mut real: IndexSet<SsaValueId> = IndexSet::new();
        let mut pending: Vec<SsaValueId> = Vec::new();
        fn mark(real: &mut IndexSet<SsaValueId>, pending: &mut Vec<SsaValueId>, value: SsaValueId) {
            if real.insert(value) {
                pending.push(value);
            }
        }

        for operation in facts
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            match operation.opcode {
                MachineOpcode::Phi | MachineOpcode::Nop | MachineOpcode::Branch => {}
                MachineOpcode::Call | MachineOpcode::TailCall => {
                    let target = CallSlots::target_input(operation);
                    let slots = CallSlots::registers(operation);
                    for index in 0..operation.inputs.len() {
                        if Some(index as i32) == target
                            || types.is_real_argument_with_slots(
                                operation,
                                index as i32,
                                slots.as_deref(),
                            )
                        {
                            mark(&mut real, &mut pending, operation.inputs[index]);
                        }
                    }
                }
                MachineOpcode::Return => {
                    if types.returns_value() {
                        for input in operation.inputs.iter() {
                            mark(&mut real, &mut pending, *input);
                        }
                    }
                }
                MachineOpcode::Load
                | MachineOpcode::Store
                | MachineOpcode::Compare
                | MachineOpcode::FloatCompare
                | MachineOpcode::ConditionalBranch
                | MachineOpcode::IndirectBranch
                | MachineOpcode::Opaque => {
                    for input in operation.inputs.iter() {
                        mark(&mut real, &mut pending, *input);
                    }
                }
                _ => {}
            }
        }

        while let Some(value) = pending.pop() {
            let Some((definition, _)) = facts.definition_of(value) else {
                continue;
            };
            match definition.opcode {
                MachineOpcode::Phi => {
                    for input in definition.phi_inputs.iter() {
                        mark(&mut real, &mut pending, input.value);
                    }
                }
                MachineOpcode::Load
                | MachineOpcode::Store
                | MachineOpcode::Call
                | MachineOpcode::TailCall => {}
                _ => {
                    for input in definition.inputs.iter() {
                        mark(&mut real, &mut pending, *input);
                    }
                }
            }
        }

        real
    }

    /// 前驱在汇合块的直接支配者往下的哪条臂上。
    fn arm_of(predecessor: BlockId, join: BlockId, dominance: &DominanceInfo) -> BlockId {
        let Some(top) = dominance.immediate_dominators().get(&join).copied() else {
            return predecessor;
        };

        let mut arm = predecessor;
        for _guard in 0..(1 << 20) {
            if arm == top {
                break;
            }
            let Some(up) = dominance.immediate_dominators().get(&arm).copied() else {
                break;
            };
            if up == arm {
                break;
            }

            if up == top {
                return arm;
            }

            arm = up;
        }

        arm
    }

    /// `join` 支配的全部块（含它自己），按块号排。
    fn subtree(join: BlockId, dominance: &DominanceInfo) -> Vec<BlockId> {
        let mut result: Vec<BlockId> = Vec::new();
        let mut pending: Vec<BlockId> = vec![join];
        while let Some(block) = pending.pop() {
            result.push(block);
            if let Some(children) = dominance.dominator_tree().get(&block) {
                for child in children.iter() {
                    if *child != block {
                        pending.push(*child);
                    }
                }
            }
        }

        result.sort_by_key(|id| id.0);
        result
    }

    /// 这颗值是不是一样没有值形态的东西，是哪一样。
    fn describe(facts: &OriginFacts, types: &OriginTypes, value: SsaValueId) -> Option<Origin> {
        if let Some(identity) = Self::identify(facts, types, value) {
            return Some(Origin {
                constant: Some(identity),
                pointer: None,
            });
        }

        types.runtime_pointer_key(value).map(|pointer| Origin {
            constant: None,
            pointer: Some(Arc::from(pointer.as_str())),
        })
    }

    fn identify(
        facts: &OriginFacts,
        types: &OriginTypes,
        value: SsaValueId,
    ) -> Option<StaticIdentity> {
        let form = facts.form_of(value);
        if form.is_constant() {
            // 直接算出来的镜像地址：是装着类 / 方法 / 字段的槽才算。
            let address = form.constant() as u64;
            return if address != 0 && Self::is_static(&types.cell_at(address)) {
                Some(StaticIdentity {
                    ty: RootType::default(),
                    cell: address,
                    is_slot_address: true,
                })
            } else {
                None
            };
        }

        let (root, offset) = form.try_single_root()?;
        if offset != 0 {
            return None;
        }

        let ty = types.type_of(root);
        if ty.runtime == Some(RuntimeKind::ImagePointer) {
            return if Self::is_static(&types.cell_at(ty.address)) {
                Some(StaticIdentity {
                    ty: RootType::default(),
                    cell: ty.address,
                    is_slot_address: true,
                })
            } else {
                None
            };
        }

        if !Self::is_static(&ty) {
            return None;
        }

        let cell = if root.kind == OriginRootKind::Memory
            && let Some(site) = facts.load_of(root.value)
        {
            let classified = facts.classify(&site.address);
            if classified.kind == AddressKind::Image {
                classified.offset as u64
            } else {
                0
            }
        } else {
            0
        };
        // 字段句柄的定性不带所指：只有读它的那一格认得出是哪一颗。
        if cell == 0 && !Self::has_subject(&ty) {
            return None;
        }
        Some(StaticIdentity {
            ty,
            cell,
            is_slot_address: false,
        })
    }

    fn is_static(ty: &RootType) -> bool {
        matches!(
            ty.runtime,
            Some(RuntimeKind::Klass | RuntimeKind::Method | RuntimeKind::Field)
        )
    }

    fn has_subject(ty: &RootType) -> bool {
        StaticIdentity::has_subject(ty)
    }
}

fn origin_debug(origin: &Origin) -> String {
    match &origin.constant {
        Some(constant) => format!("常量 {}@0x{:X}", constant.ty, constant.cell),
        None => format!("指针 {}", origin.pointer.as_deref().unwrap_or("")),
    }
}

/// 「这颗 φ 和由它算出来的东西还活着的块」。按方法建一次索引，各个汇合块共用。
struct Liveness<'a> {
    facts: &'a OriginFacts,
    types: &'a OriginTypes,
    graph: &'a ControlFlowGraph,
    uses: IndexMap<SsaValueId, Vec<(SsaOperation, BlockId, Option<BlockId>)>>,
    defined_in: IndexMap<SsaValueId, BlockId>,
    since: IndexMap<SsaValueId, BlockId>,
    effort: i64,
}

/// 随它而定的两种东西：运行时结构本身（2），和按它造出来 / 算出来的托管值（1）。
const PRODUCT: i64 = 1;
const STRUCTURE: i64 = 2;
/// 一处汇合最多走多少步：算不动就照抄支配的全部块。
const MAXIMUM_EFFORT: i64 = 2_000_000;

impl<'a> Liveness<'a> {
    fn new(facts: &'a OriginFacts, types: &'a OriginTypes, graph: &'a ControlFlowGraph) -> Self {
        let mut uses: IndexMap<SsaValueId, Vec<(SsaOperation, BlockId, Option<BlockId>)>> =
            IndexMap::new();
        let mut defined_in: IndexMap<SsaValueId, BlockId> = IndexMap::new();
        for (id, block) in facts.method().blocks.iter() {
            for operation in block.operations.iter() {
                for output in operation.outputs.iter() {
                    defined_in.entry(*output).or_insert(*id);
                }

                for input in operation.inputs.iter() {
                    uses.entry(*input)
                        .or_default()
                        .push((operation.clone(), *id, None));
                }

                for input in operation.phi_inputs.iter() {
                    uses.entry(input.value).or_default().push((
                        operation.clone(),
                        *id,
                        Some(input.predecessor),
                    ));
                }
            }
        }

        Self {
            facts,
            types,
            graph,
            uses,
            defined_in,
            since: IndexMap::new(),
            effort: 0,
        }
    }

    /// 汇合块 `join` 上这几颗 φ 的活跃区域（在它支配的块里）；说不清为空（照抄支配的全部块）。
    fn region(
        &mut self,
        join: BlockId,
        subtree: &IndexSet<BlockId>,
        seeds: &[SsaValueId],
        dominance: &DominanceInfo,
    ) -> Option<IndexSet<BlockId>> {
        self.effort = 0;
        self.since.clear();
        let mut region: IndexSet<BlockId> = IndexSet::from([join]);
        let mut tainted: IndexMap<SsaValueId, i64> = IndexMap::new();
        let mut pending: VecDeque<SsaValueId> = VecDeque::new();
        for seed in seeds {
            tainted.insert(*seed, STRUCTURE);
            pending.push_back(*seed);
        }

        while let Some(value) = pending.pop_front() {
            // 这一段之前就分配好、在这一段里才带上它的对象：从带上的那一块算起。
            let after: Option<IndexSet<BlockId>> =
                if let Some(born) = self.since.get(&value).copied() {
                    match self.walk(born, true, subtree, None) {
                        Some(walked) => Some(walked),
                        None => return None,
                    }
                } else {
                    None
                };
            let born = match self.since.get(&value).copied() {
                Some(born) => born,
                None => match self.defined_in.get(&value).copied() {
                    Some(born) if subtree.contains(&born) => born,
                    _ => return None,
                },
            };

            region.insert(born);
            let Some(uses) = self.uses.get(&value).cloned() else {
                continue;
            };

            let level = tainted[&value];
            for (operation, at, edge) in &uses {
                // φ 的使用发生在那条前驱的末尾。汇合块支配之外的 φ 是下游的另一处汇合，留给它自己那一轮。
                let reached = edge.unwrap_or(*at);
                if !subtree.contains(&reached)
                    || after
                        .as_ref()
                        .is_some_and(|after| !after.contains(&reached))
                    || !self.is_use(value, operation)
                {
                    continue;
                }

                if !self.span(born, reached, subtree, &mut region) {
                    return None;
                }

                if edge.is_some() && !subtree.contains(at) {
                    continue;
                }

                if !self.propagate(
                    value,
                    level,
                    operation,
                    *at,
                    subtree,
                    &mut region,
                    &mut tainted,
                    &mut pending,
                    dominance,
                ) {
                    return None;
                }
            }
        }

        // 汇合块支配的前驱（回边）都得在区域里：它们的 φ 是自己绕回来的，φ 在那里活着。
        if self
            .graph
            .predecessors_of(join)
            .iter()
            .all(|predecessor| !subtree.contains(predecessor) || region.contains(predecessor))
            && region.iter().all(|block| subtree.contains(block))
        {
            Some(region)
        } else {
            None
        }
    }

    /// 这条运算真用到了这颗值。
    fn is_use(&self, value: SsaValueId, operation: &SsaOperation) -> bool {
        match operation.opcode {
            MachineOpcode::Call | MachineOpcode::TailCall => {
                let target = CallSlots::target_input(operation);
                for index in 0..operation.inputs.len() {
                    if operation.inputs[index] == value
                        && (Some(index as i32) == target
                            || self.types.is_real_argument(operation, index as i32))
                    {
                        return true;
                    }
                }

                false
            }
            MachineOpcode::Return => self.types.returns_value(),
            _ => true,
        }
    }

    /// 这次使用把什么也带成了随它而定的；答不出返回假。
    #[allow(clippy::too_many_arguments)]
    fn propagate(
        &mut self,
        value: SsaValueId,
        level: i64,
        operation: &SsaOperation,
        at: BlockId,
        subtree: &IndexSet<BlockId>,
        region: &mut IndexSet<BlockId>,
        tainted: &mut IndexMap<SsaValueId, i64>,
        pending: &mut VecDeque<SsaValueId>,
        dominance: &DominanceInfo,
    ) -> bool {
        match operation.opcode {
            MachineOpcode::Store => {
                let Some(site) = self.facts.site_of_operation(operation) else {
                    return level != STRUCTURE;
                };

                if !site.values.contains(&value) {
                    // 只是地址的一部分（往运行时结构里写：类初始化标志之类），或写回的基址。
                    self.taint(tainted, pending, operation.outputs.iter().copied(), level);
                    return true;
                }

                let address = self.types.classify(&site.address);
                if address.kind == AddressKind::Frame {
                    // 存进帧格：读得到这次写的指令之前都算活着，读出来的还是它。
                    let Some(readers) = self.types.frame().readers_of(operation) else {
                        return level != STRUCTURE;
                    };

                    for reader in &readers {
                        let Some(read) = self.facts.block_of(reader) else {
                            return false;
                        };

                        if !subtree.contains(&read) {
                            continue;
                        }

                        if !self.reach(at, read, subtree, region) {
                            return false;
                        }

                        if reader.opcode == MachineOpcode::Load {
                            self.taint(tainted, pending, reader.outputs.iter().copied(), level);
                        }
                    }

                    return true;
                }

                // 存进新建的对象（正在构造）：那颗对象带着它。
                if address.kind == AddressKind::Rooted
                    && let Some(built) = self.fresh(address.base)
                {
                    self.carry(built, at, subtree, tainted, pending);
                    return true;
                }

                // 存到别处：托管值出了这一段只是数据；运行时结构指针说不清谁再读。
                level != STRUCTURE
            }
            MachineOpcode::Call | MachineOpcode::TailCall => {
                // 到这里的都是真交给被调方的（见 IsUse）。
                if level != STRUCTURE {
                    for index in 0..operation.inputs.len() {
                        if operation.inputs[index] == value
                            && self
                                .types
                                .result_depends_on_argument(operation, index as i32)
                        {
                            self.taint(
                                tainted,
                                pending,
                                operation.outputs.iter().copied(),
                                PRODUCT,
                            );
                            break;
                        }
                    }

                    return true;
                }

                // 结果随实参而定：按这个类造出来 / 转换出来的对象、查出来的表项；被调方原样交回的那颗还是它自己。
                let returned = self.types.returned_argument(operation) == Some(value);
                for output in operation.outputs.iter().copied() {
                    let kind = if returned
                        && self
                            .facts
                            .method()
                            .values
                            .get(&output)
                            .is_some_and(|described| described.variable.as_ref() == "x0")
                    {
                        level
                    } else {
                        PRODUCT
                    };
                    self.taint(tainted, pending, [output], kind);
                }

                // 一起交出去的新对象：正在构造，之后带着它。
                for input in operation.inputs.iter() {
                    if *input != value
                        && let Some((root, offset)) = self.facts.form_of(*input).try_single_root()
                        && offset == 0
                        && let Some(built) = self.fresh(root)
                    {
                        self.carry(built, at, subtree, tainted, pending);
                    }
                }

                true
            }
            MachineOpcode::ConditionalBranch | MachineOpcode::IndirectBranch => {
                // 控制依赖（只对运行时结构）。
                if level != STRUCTURE {
                    return true;
                }

                if trace_inputs_enabled() {
                    eprintln!(
                        "[unmerge?] {} 控制依赖：{} 末尾的分支（0x{:X}）随 {} 而定",
                        self.facts.method().method.name,
                        at,
                        OriginFacts::call_address(operation).unwrap_or(0),
                        value
                    );
                }

                self.dependent(at, subtree, region, dominance)
            }
            MachineOpcode::Return | MachineOpcode::Branch | MachineOpcode::Nop => true,
            _ => {
                // 算出来的值、经它读出来的东西、比较出来的标志、汇合（在汇合块支配之内）。
                self.taint(tainted, pending, operation.outputs.iter().copied(), level);
                true
            }
        }
    }

    fn carry(
        &mut self,
        built: SsaValueId,
        at: BlockId,
        subtree: &IndexSet<BlockId>,
        tainted: &mut IndexMap<SsaValueId, i64>,
        pending: &mut VecDeque<SsaValueId>,
    ) {
        if tainted.contains_key(&built) {
            return;
        }

        if !self
            .defined_in
            .get(&built)
            .is_some_and(|allocated| subtree.contains(allocated))
        {
            self.since.insert(built, at);
        }

        self.taint(tainted, pending, [built], PRODUCT);
    }

    fn taint(
        &self,
        tainted: &mut IndexMap<SsaValueId, i64>,
        pending: &mut VecDeque<SsaValueId>,
        values: impl IntoIterator<Item = SsaValueId>,
        kind: i64,
    ) {
        for item in values {
            if tainted.get(&item).copied().unwrap_or(0) < kind {
                tainted.insert(item, kind);
                pending.push_back(item);
            }
        }
    }

    /// 这颗根是一次分配（`il2cpp_codegen_object_new` / 数组分配）的结果时，给出那颗值。
    fn fresh(&self, root: OriginRoot) -> Option<SsaValueId> {
        if root.kind != OriginRootKind::Call {
            return None;
        }
        let (call, _) = self.facts.call_of(root.value)?;
        if self.types.is_allocation(&call) {
            Some(root.value)
        } else {
            None
        }
    }

    /// 值在 `born` 定义、在 `used` 用到：两者之间（倒着走到定义块为止）的块都活着。算不动返回假。
    fn span(
        &mut self,
        born: BlockId,
        used: BlockId,
        subtree: &IndexSet<BlockId>,
        region: &mut IndexSet<BlockId>,
    ) -> bool {
        let mut pending: Vec<BlockId> = vec![used];
        let mut seen: IndexSet<BlockId> = IndexSet::new();
        while let Some(block) = pending.pop() {
            if !subtree.contains(&block) || !seen.insert(block) {
                continue;
            }

            self.effort += 1;
            if self.effort > MAXIMUM_EFFORT {
                return false;
            }

            region.insert(block);
            if block == born {
                continue;
            }

            for predecessor in self.graph.predecessors_of(block) {
                pending.push(*predecessor);
            }
        }

        true
    }

    /// 从 `from` 到 `to` 的各条路上的块：能从前者走到、又走得到后者的。
    fn reach(
        &mut self,
        from: BlockId,
        to: BlockId,
        subtree: &IndexSet<BlockId>,
        region: &mut IndexSet<BlockId>,
    ) -> bool {
        let Some(forward) = self.walk(from, true, subtree, None) else {
            return false;
        };
        let Some(backward) = self.walk(to, false, subtree, None) else {
            return false;
        };

        region.insert(from);
        region.insert(to);
        for block in &forward {
            if backward.contains(block) {
                region.insert(*block);
            }
        }

        true
    }

    fn walk(
        &mut self,
        start: BlockId,
        forward: bool,
        subtree: &IndexSet<BlockId>,
        stop: Option<BlockId>,
    ) -> Option<IndexSet<BlockId>> {
        let mut seen: IndexSet<BlockId> = IndexSet::new();
        let mut pending: Vec<BlockId> = vec![start];
        while let Some(block) = pending.pop() {
            if Some(block) == stop || !subtree.contains(&block) || !seen.insert(block) {
                continue;
            }

            self.effort += 1;
            if self.effort > MAXIMUM_EFFORT {
                return None;
            }

            let next: Vec<BlockId> = if forward {
                self.graph.successors_of(block).to_vec()
            } else {
                self.graph.predecessors_of(block).to_vec()
            };
            pending.extend(next);
        }

        Some(seen)
    }

    /// 块 `branch` 末尾的分支随它而定：到两路重新汇合的那块（直接后支配者）之前的块都算。
    fn dependent(
        &mut self,
        branch: BlockId,
        subtree: &IndexSet<BlockId>,
        region: &mut IndexSet<BlockId>,
        dominance: &DominanceInfo,
    ) -> bool {
        let stop = dominance
            .immediate_post_dominators()
            .get(&branch)
            .copied()
            .flatten();
        for successor in self.graph.successors_of(branch).to_vec() {
            let Some(reached) = self.walk(successor, true, subtree, stop) else {
                return false;
            };

            region.extend(reached);
        }

        true
    }
}
